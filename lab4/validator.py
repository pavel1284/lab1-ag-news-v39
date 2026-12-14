"""Fixed-width text features, diagonal class statistics, train/validation-only fit."""
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from lab23.common import TOKEN, batches, rows


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    variant: Literal[39] = 39
    seed: int = Field(39, ge=0, le=2**32-1)
    data_dir: Path = Path('data/raw')
    manifest: Path = Path('reports/LAB1/hash_manifest.json')
    model_path: Path = Path('reports/LAB2/ml_model.joblib')
    chunk_size: int = Field(1024, ge=4, le=8192)
    validation_fraction: float = Field(0.2, gt=0, lt=0.5)
    feature_bins: int = Field(16, ge=4, le=64)
    rare_idf: float = Field(9.0, gt=1, le=20)
    std_floor: float = Field(0.02, gt=0, le=1)
    distance_tail: float = Field(0.02, gt=0, lt=0.5)
    margin_tail: float = Field(0.02, gt=0, lt=0.5)
    max_false_rejection: float = Field(0.05, gt=0, le=0.1)
    min_ood_recall: float = Field(0.9, ge=0.5, le=1)
    negative_per_kind: int = Field(250, ge=4, le=2000)
    stats_tolerance: float = Field(1e-8, gt=0, le=1e-6)
    memory_tolerance_mib: float = Field(32, gt=0, le=128)

    @model_validator(mode='after')
    def tails(self):
        if self.distance_tail + self.margin_tail >= self.max_false_rejection:
            raise ValueError('distance_tail + margin_tail must be below max_false_rejection')
        return self


def load_config(path):
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding='utf-8')))


def feature_names(cfg):
    return ['log_token_count', 'unique_ratio', 'mean_token_length', 'digit_ratio', 'letter_ratio',
            'rare_token_mass'] + [f'hash_frequency_{i}' for i in range(cfg.feature_bins)]


def features(texts, model, cfg):
    """Use working ML pipeline's fixed hashing/IDF; never fit on incoming examples."""
    vector = model.named_steps['hashing']
    tfidf = model.named_steps['tfidf']
    counts = vector.transform(texts).tocsr()
    idf = tfidf.idf_
    scores = model.named_steps['linear_svm'].decision_function(tfidf.transform(counts))
    largest = np.sort(scores, axis=1)[:, -2:]
    margin = largest[:, 1] - largest[:, 0]
    x = np.empty((len(texts), 6 + cfg.feature_bins), dtype=np.float64)
    for i, text in enumerate(texts):
        words = TOKEN.findall(text.lower())
        n = len(words)
        size = max(len(text), 1)
        a, b = counts.indptr[i:i+2]
        idx, weights = counts.indices[a:b], counts.data[a:b]
        total = max(float(weights.sum()), 1.)
        freq = np.bincount(idx % cfg.feature_bins, weights=weights, minlength=cfg.feature_bins) / total
        x[i, :6] = [np.log1p(n), len(set(words))/max(n, 1), sum(map(len, words))/max(n, 1),
                    sum(c.isdigit() for c in text)/size, sum(c.isalpha() for c in text)/size,
                    weights[idf[idx] >= cfg.rare_idf].sum()/total]
        x[i, 6:] = freq
    if not np.isfinite(x).all() or not np.isfinite(margin).all():
        raise ValueError('Non-finite features or model scores')
    return x, margin


def feature_batches(source, model, cfg):
    for batch in batches(source, cfg.chunk_size):
        texts, labels = zip(*batch)
        x, margins = features(list(texts), model, cfg)
        yield x, np.asarray(labels, dtype=int), margins


def fit_statistics(source, model, cfg, mode, volume=1):
    """Full retains all rows and features; chunks aggregate count, sum and sum of squares."""
    if mode not in ('full', 'chunks') or volume < 1:
        raise ValueError('Invalid loading mode or volume')
    size = len(feature_names(cfg))
    n = np.zeros(4, dtype=np.int64)
    sums, sq = np.zeros((4, size)), np.zeros((4, size))
    if mode == 'full':
        data = list(rows(source))
        all_batches = list(feature_batches(data, model, cfg))
        X = np.concatenate([item[0] for item in all_batches])
        Y = np.concatenate([item[1] for item in all_batches])
        groups = ((X[i:i+cfg.chunk_size], Y[i:i+cfg.chunk_size]) for i in range(0, len(Y), cfg.chunk_size))
    else:
        groups = ((x, y) for _ in range(volume) for x, y, _ in feature_batches(rows(source), model, cfg))
    if mode == 'full' and volume != 1:
        raise ValueError('Volume probe is for chunks only')
    for x, y in groups:
        for k in range(4):
            z = x[y == k]
            n[k] += len(z)
            sums[k] += z.sum(axis=0)
            sq[k] += np.square(z).sum(axis=0)
    if np.any(n == 0):
        raise ValueError('Every class must be present in train')
    mean = sums / n[:, None]
    variance = np.maximum(sq / n[:, None] - np.square(mean), 0.)
    std = np.maximum(np.sqrt(variance), cfg.std_floor)
    return {'counts': n, 'mean': mean, 'variance': variance, 'std': std}


def distances(x, stats):
    """Nearest class by maximum standardized feature deviation; diagonal covariance."""
    z = np.abs((x[:, None, :] - stats['mean'][None, :, :]) / stats['std'][None, :, :])
    return z.max(axis=2).min(axis=1)


def calibrate(path, stats, model, cfg):
    ds, ms = [], []
    for x, _, margin in feature_batches(rows(path), model, cfg):
        ds.append(distances(x, stats))
        ms.append(margin)
    d, m = np.concatenate(ds), np.concatenate(ms)
    return {**stats, 'distance_limit': np.asarray(max(float(np.quantile(d, 1-cfg.distance_tail)), 1e-9)),
            'margin_limit': np.asarray(float(np.quantile(m, cfg.margin_tail))),
            'margin_scale': np.asarray(max(float(m.std()), 1e-9))}


def assess(texts, params, model, cfg):
    """Return continuous rejection score, decision and both contributing signals."""
    x, margin = features(texts, model, cfg)
    d = distances(x, params)
    score = np.maximum(d/params['distance_limit'], 1+(params['margin_limit']-margin)/params['margin_scale'])
    return score, score > 1., d, margin


def save_params(path, params, cfg, model_sha):
    np.savez_compressed(path, **params, model_sha256=np.asarray(model_sha),
                        config=np.asarray(cfg.model_dump_json()), feature_names=np.asarray(feature_names(cfg)))


def load_params(path):
    with np.load(path, allow_pickle=False) as data:
        cfg = Settings.model_validate_json(str(data['config'].item()))
        names = data['feature_names'].tolist()
        if names != feature_names(cfg):
            raise ValueError('Feature contract mismatch')
        params = {name: data[name].copy() for name in ['counts', 'mean', 'variance', 'std', 'distance_limit',
                                                      'margin_limit', 'margin_scale']}
        model_sha = str(data['model_sha256'].item())
    if params['mean'].shape != (4, len(names)) or np.any(params['std'] <= 0):
        raise ValueError('Invalid validator parameter shapes or scales')
    if any(not np.isfinite(value).all() for value in params.values()):
        raise ValueError('Non-finite validator parameters')
    return params, cfg, model_sha


def negative_examples(path, cfg):
    """Predeclared deterministic corruptions of held-out texts; no tuning on these cases."""
    rng = np.random.default_rng(cfg.seed)
    reservoir = []
    n = cfg.negative_per_kind
    for i, (text, _) in enumerate(rows(path)):
        if i < n:
            reservoir.append((i, text))
        else:
            j = int(rng.integers(i+1))
            if j < n:
                reservoir[j] = (i, text)
    for i, text in sorted(reservoir):
        words = TOKEN.findall(text.lower())
        yield 'too_short', i, 'x'
        yield 'repeated_text', i, (text + ' ') * 16
        fake = [''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'), 12)) for _ in range(max(20, len(words)))]
        yield 'unknown_vocabulary', i, ' '.join(fake)
        yield 'numeric_noise', i, ' '.join(str(v) for v in rng.integers(10**8, 10**9, size=40))


def rejection_metrics(y, score, rejected):
    y = np.asarray(y, dtype=int)
    rejected = np.asarray(rejected, dtype=bool)
    return {'rejection_precision': float(precision_score(y, rejected, zero_division=0)),
            'rejection_recall': float(recall_score(y, rejected, zero_division=0)),
            'false_rejection_rate': float(rejected[y == 0].mean()),
            'roc_auc': float(roc_auc_score(y, score))}
