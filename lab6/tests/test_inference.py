"""Tiny trained checkpoints; no AG News metrics are claimed."""
import joblib
from fastapi.testclient import TestClient

from lab23.common import DLSettings, prepare, sha256
from lab23 import dl
from lab4.run import smoke_fixture
from lab4.validator import load_config, fit_statistics, calibrate, save_params
from lab5.evidence import manifest
from lab6.service import Settings, State, create_app


def test_real_checkpoints(tmp_path):
    cfg = load_config(smoke_fixture(tmp_path))
    work = tmp_path/'work'
    prepare(cfg, work, smoke=True)
    ml = joblib.load(cfg.model_path)
    stats = fit_statistics(work/'train.csv', ml, cfg, 'chunks')
    params = calibrate(work/'val.csv', stats, ml, cfg)
    vp = tmp_path/'validator_params.npz'
    save_params(vp, params, cfg, sha256(cfg.model_path))
    dc = DLSettings(data_dir=cfg.data_dir, manifest=cfg.manifest, chunk_size=32, vocab_size=128,
                    embedding_dim=8, channels=8, max_length=32, epochs=2, patience=1, threads=1)
    cnn, vocab, _ = dl.train(dc, work, 'chunks')
    dp = tmp_path/'dl_model.pt'
    sample, _ = next(iter(dl.loader(dc, work/'val.csv', vocab, 'chunks')))
    dl.save_and_check(cnn, vocab, dc, dp, sample)
    manifest(tmp_path)
    sc = Settings(runtime=tmp_path/'service', ml_path=cfg.model_path, dl_path=dp, validator_path=vp)
    reg = {'active': 'ml-v1', 'previous': None, 'history': [], 'versions': {}}
    for key, kind, path in [('ml-v1', 'ml', cfg.model_path), ('dl-v2', 'dl', dp)]:
        reg['versions'][key] = dict(version=key, kind=kind, path=str(path), sha256=sha256(path),
                                    metrics={}, status='active' if kind == 'ml' else 'trial')
    state = State(sc, registry=reg)
    app = create_app(sc, state)
    with TestClient(app) as c:
        body = {'text': 'football football team championship news report football sports'}
        assert c.post('/predict', json=body).json()['version'] == 'ml-v1'
        assert c.post('/promote', json={'version': 'dl-v2'}).status_code == 200
        assert c.post('/predict', json=body).json()['version'] == 'dl-v2'
        assert len(state.batch([body['text']]*4, 2)) == 4
        assert c.post('/rollback').status_code == 200
        assert c.get('/health').json()['active'] == 'ml-v1'
