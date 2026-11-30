"""Shared data contracts, bounded disk split, metrics and experiment evidence."""
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import subprocess
import threading
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import psutil
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

CLASSES = ['World', 'Sports', 'Business', 'SciTech']
LABELS = np.arange(4)
TOKEN = re.compile(r"(?u)\b\w\w+\b")


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    variant: Literal[39] = 39
    seed: int = Field(39, ge=0, le=2**32-1)
    data_dir: Path = Path('data/raw')
    manifest: Path = Path('reports/LAB1/hash_manifest.json')
    chunk_size: int = Field(512, ge=4, le=8192)
    validation_fraction: float = Field(0.2, gt=0, lt=0.5)
    bootstrap_samples: int = Field(200, ge=20, le=2000)
    metric_tolerance: float = Field(0.005, gt=0, le=0.005)
    memory_tolerance_mib: float = Field(32, gt=0, le=128)


class MLSettings(Settings):
    features: int = Field(32768, ge=256, le=262144)
    alpha_candidates: list[float] = Field(min_length=2, max_length=8)
    epochs: int = Field(3, ge=1, le=30)
    pipeline: tuple[Literal['hashing'], Literal['tfidf'], Literal['linear_svm']] = (
        'hashing', 'tfidf', 'linear_svm')

    @model_validator(mode='after')
    def validate_alpha(self):
        if any(not 0 < a <= 1 for a in self.alpha_candidates):
            raise ValueError('alpha_candidates must be in (0, 1]')
        if len(set(self.alpha_candidates)) != len(self.alpha_candidates):
            raise ValueError('alpha_candidates must be distinct')
        return self


class DLSettings(Settings):
    vocab_size: int = Field(12000, ge=32, le=100000)
    max_length: int = Field(64, ge=8, le=512)
    embedding_dim: int = Field(32, ge=4, le=256)
    channels: int = Field(32, ge=4, le=256)
    kernel_size: int = Field(3, ge=1, le=15)
    epochs: int = Field(6, ge=2, le=100)
    patience: int = Field(2, ge=1)
    min_delta: float = Field(0.0001, ge=0, lt=1)
    learning_rate: float = Field(0.002, gt=0, le=0.1)
    threads: int = Field(4, ge=1, le=16)
    architecture: Literal['embedding_conv1d'] = 'embedding_conv1d'
    loading_modes: tuple[Literal['full'], Literal['chunks']] = ('full', 'chunks')

    @model_validator(mode='after')
    def validate_architecture(self):
        if self.kernel_size % 2 == 0 or self.kernel_size > self.max_length:
            raise ValueError('kernel_size must be odd and <= max_length')
        if self.patience >= self.epochs:
            raise ValueError('patience must be less than epochs')
        return self


def load_config(lab, path):
    cls = MLSettings if lab == 2 else DLSettings
    return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding='utf-8')))


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        if not {'text', 'label'}.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid columns: {path}')
        for row in reader:
            text, label = row['text'], int(row['label'])
            if not text.strip() or label not in LABELS:
                raise ValueError(f'Invalid text or label: {path}, line {reader.line_num}')
            yield text, label


def batches(source, size):
    batch = []
    for row in source:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_mode(path, mode):
    if mode == 'full':
        return list(rows(path))
    if mode == 'chunks':
        return rows(path)
    raise ValueError(mode)


def verify_raw(cfg, smoke=False):
    manifest = json.loads(cfg.manifest.read_text(encoding='utf-8'))
    entries = {Path(x['path']).name: x for x in manifest['files']}
    result = {}
    for name in ('train.csv', 'test.csv'):
        path = cfg.data_dir / name
        item = entries[name]
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError(f'SHA256/SIZE MISMATCH: {path}')
        counts = Counter(y for _, y in rows(path))
        expected = 30000 if name == 'train.csv' else 1900
        if not smoke and counts != Counter({i: expected for i in range(4)}):
            raise ValueError(f'Unexpected official AG News class counts: {counts}')
        if set(counts) != set(range(4)) or min(counts.values()) < 2:
            raise ValueError('Every class must be present')
        result[name] = {'sha256': item['sha256'], 'counts': dict(counts)}
    return result


def prepare(cfg, work, smoke=False):
    """Two-pass exact per-class split; shuffle on disk, never load corpus here."""
    work.mkdir(parents=True, exist_ok=True)
    verified = verify_raw(cfg, smoke)
    remaining = Counter({int(k): v for k, v in verified['train.csv']['counts'].items()})
    quota = {k: round(v * cfg.validation_fraction) for k, v in remaining.items()}
    if min(quota.values()) < 1:
        raise ValueError('Validation needs at least one example per class')
    rng = random.Random(cfg.seed)
    db_path = work / 'split.sqlite'
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    try:
        db.execute('PRAGMA cache_size=-4096')
        db.execute('PRAGMA temp_store=FILE')
        db.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, split INTEGER, ord REAL, text TEXT, label INTEGER)')
        def records():
            for i, (text, label) in enumerate(rows(cfg.data_dir / 'train.csv')):
                val = rng.random() < quota[label] / remaining[label]
                quota[label] -= int(val)
                remaining[label] -= 1
                yield i, int(val), rng.random(), text, label
        db.executemany('INSERT INTO docs VALUES (?,?,?,?,?)', records())
        db.commit()
        for split, name in [(0, 'train'), (1, 'val')]:
            with (work / f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(['text', 'label', 'row_id'])
                writer.writerows(db.execute('SELECT text,label,id FROM docs WHERE split=? ORDER BY ord,id', (split,)))
        assert all(v == 0 for v in quota.values())
    finally:
        db.close()
        db_path.unlink(missing_ok=True)
    counts = {name: dict(Counter(y for _, y in rows(work / f'{name}.csv'))) for name in ['train', 'val']}
    result = {'raw': verified, 'split_counts': counts, 'seed': cfg.seed, 'validation_fraction': cfg.validation_fraction,
              'split_sha256': {s: sha256(work / f'{s}.csv') for s in ['train', 'val']}}
    dump_json(work / 'split_manifest.json', result)
    return result


def metrics(y, scores):
    pred = scores.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    onehot = np.eye(4)[y]
    result = {'accuracy': accuracy_score(y, pred), 'macro_f1': f1.mean(), 'macro_precision': precision.mean(),
              'macro_recall': recall.mean(), 'macro_pr_auc_ap': average_precision_score(onehot, scores, average='macro'),
              'macro_roc_auc_ovr': roc_auc_score(onehot, scores, average='macro')}
    for i, name in enumerate(CLASSES):
        result.update({f'precision_{name}': precision[i], f'recall_{name}': recall[i], f'f1_{name}': f1[i],
                       f'ap_{name}': average_precision_score(onehot[:, i], scores[:, i]),
                       f'roc_auc_{name}': roc_auc_score(onehot[:, i], scores[:, i])})
    return {k: float(v) for k, v in result.items()}


def intervals(y, scores, cfg):
    """95% percentile bootstrap, stratified by true class, on frozen predictions."""
    point = metrics(y, scores)
    rng = np.random.default_rng(cfg.seed)
    by_class = [np.flatnonzero(y == i) for i in LABELS]
    samples = {k: [] for k in point}
    for _ in range(cfg.bootstrap_samples):
        idx = np.concatenate([rng.choice(x, len(x), replace=True) for x in by_class])
        for k, v in metrics(y[idx], scores[idx]).items():
            samples[k].append(v)
    return [{'metric': k, 'value': v, 'ci_low': float(np.quantile(samples[k], .025)),
             'ci_high': float(np.quantile(samples[k], .975))} for k, v in point.items()]


def write_csv(path, records):
    if not records:
        raise ValueError(f'No rows for {path}')
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class Measure:
    """RSS sampled in isolated worker process, not Python-only tracemalloc."""
    def __enter__(self):
        self.process = psutil.Process()
        self.start_rss = self.process.memory_info().rss
        self.peak = self.start_rss
        self.stop = threading.Event()
        self.start = time.perf_counter()
        def monitor():
            while not self.stop.is_set():
                self.peak = max(self.peak, self.process.memory_info().rss)
                self.stop.wait(0.01)
        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.seconds = time.perf_counter() - self.start

    def result(self):
        return {'seconds': self.seconds, 'peak_rss_mib': self.peak / 2**20,
                'baseline_rss_mib': self.start_rss / 2**20, 'delta_rss_mib': (self.peak-self.start_rss)/2**20}


def code_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'NO_GIT_COMMIT'


def code_hashes():
    return {str(p): sha256(p) for p in sorted(Path('lab23').glob('*.py'))}


@contextmanager
def experiment(lab, name, cfg, smoke=False, extra=None):
    if smoke:
        # Explicit fixture mode only: no AG News metrics and no fake MLflow IDs.
        yield None, 'SMOKE_NOT_LOGGED'
        return
    os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')
    import mlflow
    mlflow.set_tracking_uri(Path('mlruns').resolve().as_uri())
    mlflow.set_experiment(f'lab{lab}_ag_news_v39')
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v) for k, v in cfg.model_dump(mode='json').items()})
        mlflow.log_params(extra or {})
        mlflow.set_tag('code_commit', code_commit())
        yield mlflow, run.info.run_id


def log_run(logger, data, artifacts=()):
    if logger is not None:
        logger.log_metrics({k: float(v) for k, v in data.items() if isinstance(v, (float, int))})
        for path in artifacts:
            logger.log_artifact(str(path))


def stamp():
    return datetime.now(timezone.utc).isoformat()
