from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from lab23.common import sha256
from lab6.service import Settings, State, create_app, PredictRequest


def fixture_state(tmp_path):
    p = tmp_path/'model'
    p.write_text('fixture')
    entry = {'path': str(p), 'sha256': sha256(p), 'kind': 'ml', 'metrics': {}}
    versions = {k: {**entry, 'version': k, 'status': 'active' if k == 'ml-v1' else 'trial'}
                for k in ('ml-v1', 'dl-v2')}
    reg = {'active': 'ml-v1', 'previous': None, 'versions': versions, 'history': []}
    cfg = Settings(runtime=tmp_path/'runtime')
    state = State(cfg, registry=reg, validator=(None, None, None), loaded={'ml-v1': 'a', 'dl-v2': 'b'})
    return cfg, state, p


def test_contract(tmp_path, monkeypatch):
    cfg, s, _ = fixture_state(tmp_path)
    result = dict(version='ml-v1', accepted=True, label='Sports', candidate='Sports', rejection_score=.2, margin=2.)
    monkeypatch.setattr(s, 'batch', lambda texts, workers: [result])
    with TestClient(create_app(cfg, s)) as c:
        assert c.get('/health').status_code == 200
        assert c.get('/models').json()['active'] == 'ml-v1'
        assert c.get('/metrics').status_code == 200
        assert c.post('/predict', json={'text': 'test news'}).json() == result
        for x in ({}, {'text': 1}, {'text': ' '}):
            assert c.post('/predict', json=x).status_code == 422
        assert c.post('/promote', json={'version': 'dl-v2'}).json()['active'] == 'dl-v2'
        assert c.post('/rollback').json()['active'] == 'ml-v1'


def test_hash(tmp_path):
    cfg, state, p = fixture_state(tmp_path)
    p.write_text('bad')
    with TestClient(create_app(cfg, state)) as c:
        assert c.post('/promote', json={'version': 'dl-v2'}).status_code == 409
        assert c.get('/health').json()['active'] == 'ml-v1'
        assert c.get('/metrics').json()['events'][0]['event'] == 'model_load_failed'


def test_invalid_config():
    with pytest.raises(ValidationError):
        Settings(workers=0)
    with pytest.raises(ValidationError):
        PredictRequest(text=3)
