"""Local versioned inference service. Immutable loaded models and atomic pointer updates."""
import argparse
import copy
import json
import os
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from lab23.common import CLASSES, DLSettings, sha256, stamp
from lab4.validator import assess, load_params
from lab5.evidence import checked, read_json, write_json


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    host: Literal['127.0.0.1'] = '127.0.0.1'
    port: int = Field(8766, ge=1024, le=65535)
    monitor_port: int = Field(8767, ge=1024, le=65535)
    seed: int = Field(39, ge=0)
    requests_per_endpoint: int = Field(100, ge=100, le=10000)
    workers: int = Field(2, ge=1, le=32)
    max_batch: int = Field(64, ge=2, le=256)
    max_text_length: int = Field(100000, ge=100, le=200000)
    allow_faults: bool = False
    runtime: Path = Path('.cache/lab6/runtime')
    ml_path: Path = Path('reports/LAB2/ml_model.joblib')
    dl_path: Path = Path('reports/LAB3/dl_model.pt')
    validator_path: Path = Path('reports/LAB4/validator_params.npz')
    min_success: float = Field(.999, ge=.999, le=1.)


def load_config(path='configs/lab6.yaml'):
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding='utf-8')))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: StrictStr = Field(min_length=1, max_length=200000)

    @field_validator('text')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('text cannot be blank')
        return value


class PredictResponse(BaseModel):
    version: str
    accepted: bool
    label: str | None
    candidate: str
    rejection_score: float
    margin: float


class SwitchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    version: StrictStr


def metrics_for(path, mode='full'):
    import csv
    with Path(path).open(encoding='utf-8') as f:
        return {r['metric']: float(r['value']) for r in csv.DictReader(f) if r['mode'] == mode}


def initial_registry(cfg, verify=True):
    if verify:
        for path in [cfg.ml_path, cfg.dl_path, cfg.validator_path]:
            checked(path)
    entries = {}
    for name, kind, path, met in [('ml-v1', 'ml', cfg.ml_path, 'reports/LAB2/ml_metrics.csv'),
                                  ('dl-v2', 'dl', cfg.dl_path, 'reports/LAB3/dl_metrics.csv')]:
        entries[name] = {'version': name, 'kind': kind, 'path': str(path), 'sha256': sha256(path),
                         'metrics': metrics_for(met), 'status': 'trial' if kind == 'dl' else 'active'}
    return {'active': 'ml-v1', 'previous': None, 'versions': entries,
            'history': [{'time': stamp(), 'action': 'initial', 'to': 'ml-v1', 'reason': 'verified checkpoints'}]}


def load_entry(entry):
    path = Path(entry['path'])
    if sha256(path) != entry['sha256']:
        raise ValueError(f"SHA256 mismatch: {entry['version']}")
    if entry['kind'] == 'ml':
        return ('ml', joblib.load(path), None, None)
    import torch
    from lab23.dl import new_model
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    cfg = DLSettings.model_validate(checkpoint['config'])
    model = new_model(cfg, checkpoint['vocab'])
    model.load_state_dict(checkpoint['state_dict'])
    return ('dl', model.eval(), checkpoint['vocab'], cfg.max_length)


def infer(model, texts):
    kind, obj, vocab, length = model
    if kind == 'ml':
        return obj.decision_function(texts)
    import torch
    from lab23.dl import encode
    with torch.inference_mode():
        return obj(torch.stack([encode(t, vocab, length) for t in texts])).cpu().numpy()


def predict_group(model, validator, version, texts, crash=False):
    if crash:
        # Executed ONLY in a disposable local loky worker during a configured fault drill.
        os._exit(73)
    ml, params, cfg = validator
    scores, rejected, _, margin = assess(texts, params, ml, cfg)
    preds = infer(model, texts).argmax(axis=1)
    return [dict(version=version, accepted=not bool(r), label=None if r else CLASSES[int(y)],
                 candidate=CLASSES[int(y)], rejection_score=float(s), margin=float(m))
            for y, r, s, m in zip(preds, rejected, scores, margin)]


class State:
    def __init__(self, cfg, registry=None, validator=None, loaded=None):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.switch_lock = threading.Lock()
        self.cfg.runtime.mkdir(parents=True, exist_ok=True)
        self.path = cfg.runtime/'registry.json'
        self.reg = registry if registry is not None else (read_json(self.path) if self.path.exists() else initial_registry(cfg))
        self.loaded = loaded or {}
        if validator is None:
            params, val_cfg, model_hash = load_params(checked(cfg.validator_path))
            if sha256(checked(cfg.ml_path)) != model_hash:
                raise ValueError('Validator/ML hash mismatch')
            validator = (joblib.load(cfg.ml_path), params, val_cfg)
        self.validator = validator
        self.active_model = self.get_model(self.reg['active'])
        self.counts = Counter()
        self.latencies = deque(maxlen=20000)
        self.events = deque(maxlen=500)
        self.fail_next_worker = False
        self.persist()

    def persist(self):
        tmp = self.path.with_suffix('.tmp')
        write_json(tmp, self.reg)
        os.replace(tmp, self.path)

    def get_model(self, version):
        entry = self.reg['versions'][version]
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError(f'SHA256 mismatch: {version}')
        if version not in self.loaded:
            self.loaded[version] = load_entry(entry)
        return self.loaded[version]

    def warm(self, version):
        with self.switch_lock:
            return self.get_model(version)

    def switch(self, version, rollback=False):
        with self.switch_lock:
            with self.lock:
                old = self.reg['active']
                if rollback:
                    version = self.reg['previous']
                    if not version:
                        raise ValueError('No previous version')
                if version not in self.reg['versions']:
                    raise ValueError('Unknown version')
            try:
                model = self.get_model(version)
            except Exception as exc:
                with self.lock:
                    self.events.append({'time': stamp(), 'event': 'model_load_failed', 'detail': str(exc)})
                raise ValueError(str(exc)) from exc
            with self.lock:
                if version != old:
                    self.reg['versions'][old]['status'] = 'retired'
                    self.reg['versions'][version]['status'] = 'active'
                    self.reg['active'], self.reg['previous'] = version, old
                    self.reg['history'].append({'time': stamp(), 'action': 'rollback' if rollback else 'promote',
                                                'from': old, 'to': version, 'reason': 'hash verified'})
                    self.active_model = model
                    self.persist()
                return {'active': self.reg['active'], 'previous': self.reg['previous']}

    def snapshot(self):
        with self.lock:
            return self.reg['active'], self.active_model

    def record(self, results, elapsed):
        with self.lock:
            self.counts['requests'] += 1
            self.counts['texts'] += len(results)
            self.counts['rejected'] += sum(not r['accepted'] for r in results)
            self.latencies.append(elapsed*1000)

    def statistics(self):
        with self.lock:
            vals = list(self.latencies)
            return {'active': self.reg['active'], **{k: self.counts[k] for k in ['requests', 'texts', 'rejected']},
                    'p95_ms': float(np.percentile(vals, 95)) if vals else 0., 'events': list(self.events)}

    def batch(self, texts, workers, backend='threading'):
        version, model = self.snapshot()
        start = time.perf_counter()
        n = min(workers, len(texts), os.cpu_count() or 1)
        groups = [list(g) for g in np.array_split(np.asarray(texts, dtype=object), n)]
        with self.lock:
            fail = self.fail_next_worker and backend == 'loky' and n > 1
            if fail:
                self.fail_next_worker = False
        try:
            if n == 1:
                result = [predict_group(model, self.validator, version, groups[0])]
            else:
                result = joblib.Parallel(n_jobs=n, backend=backend)(
                    joblib.delayed(predict_group)(model, self.validator, version, group, fail and i == 0)
                    for i, group in enumerate(groups))
        except Exception as exc:
            if backend != 'loky':
                raise
            with self.lock:
                self.events.append({'time': stamp(), 'event': 'worker_failed', 'detail': repr(exc)})
            # Keep the HTTP request alive; retry the immutable snapshot locally.
            result = [predict_group(model, self.validator, version, texts)]
        flat = [row for group in result for row in group]
        self.record(flat, time.perf_counter()-start)
        return flat


def create_app(cfg, state=None):
    s = state or State(cfg)
    app = FastAPI(title='AG News v39')
    app.state.service = s

    @app.get('/health')
    def health():
        return {'status': 'ok', 'active': s.snapshot()[0]}

    @app.post('/predict', response_model=PredictResponse)
    def predict(req: PredictRequest):
        if len(req.text) > cfg.max_text_length:
            raise HTTPException(422, 'text too long')
        return s.batch([req.text], 1)[0]

    @app.get('/metrics')
    def metrics():
        return s.statistics()

    @app.get('/models')
    def models():
        with s.lock:
            return copy.deepcopy(s.reg)

    @app.post('/promote')
    def promote(req: SwitchRequest):
        try:
            return s.switch(req.version)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post('/rollback')
    def rollback():
        try:
            return s.switch(None, rollback=True)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    if cfg.allow_faults:
        @app.post('/fault/worker')
        def fault_worker():
            with s.lock:
                s.fail_next_worker = True
            return {'armed': True}

    return app


def main():
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/lab6.yaml')
    p.add_argument('--parallel', action='store_true')
    args = p.parse_args()
    cfg = load_config(args.config)
    app = create_app(cfg)
    if args.parallel:
        from lab7.parallel import add_batch
        add_batch(app, cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level='warning', access_log=False)


if __name__ == '__main__':
    main()
