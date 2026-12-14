"""Offline unit/integration tests; synthetic fixture, not AG News results."""
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from lab23.common import prepare, sha256
from lab4.run import checked_model, read_json, smoke_fixture
from lab4.validator import (Settings, assess, calibrate, distances, features, fit_statistics, load_config,
                            load_params, negative_examples, rejection_metrics, save_params)


@pytest.fixture(scope='module')
def context(tmp_path_factory):
    root = tmp_path_factory.mktemp('lab4')
    cfg = load_config(smoke_fixture(root))
    model, digest = checked_model(cfg)
    work = root / 'work'
    prepare(cfg, work, smoke=True)
    return cfg, model, digest, work


@pytest.mark.parametrize('bad', [{'chunk_size': 0}, {'std_floor': 0}, {'distance_tail': 0.4}, {'variant': 25}])
def test_invalid_config(bad):
    with pytest.raises(ValidationError):
        Settings.model_validate(Settings().model_dump() | bad)


def test_features(context):
    cfg, model, _, _ = context
    x, m = features(['football championship match', '12345678 87654321', ''], model, cfg)
    assert x.shape == (3, 6+cfg.feature_bins)
    assert np.isfinite(x).all() and (m >= 0).all()
    assert x[1, 3] > x[0, 3]
    assert x[2, 0] == 0


def test_full_chunks_and_double_volume(context):
    cfg, model, _, work = context
    full = fit_statistics(work / 'train.csv', model, cfg, 'full')
    stream = fit_statistics(work / 'train.csv', model, cfg, 'chunks')
    double = fit_statistics(work / 'train.csv', model, cfg, 'chunks', volume=2)
    for key in full:
        np.testing.assert_array_equal(full[key], stream[key])
    np.testing.assert_array_equal(double['counts'], full['counts']*2)
    np.testing.assert_allclose(double['mean'], full['mean'], atol=1e-8, rtol=0)
    np.testing.assert_allclose(double['variance'], full['variance'], atol=1e-8, rtol=0)


def test_distance():
    stats = {'mean': np.array([[0., 0.], [1., 1.]]), 'std': np.ones((2, 2))}
    np.testing.assert_allclose(distances(np.array([[0., 0.], [1., 1.], [3., 1.]]), stats), [0, 0, 2])


def test_reload_and_assess(context, tmp_path):
    cfg, model, digest, work = context
    stats = fit_statistics(work / 'train.csv', model, cfg, 'chunks')
    params = calibrate(work / 'val.csv', stats, model, cfg)
    path = tmp_path / 'params.npz'
    save_params(path, params, cfg, digest)
    loaded, new_cfg, new_digest = load_params(path)
    assert cfg == new_cfg and digest == new_digest
    texts = ['world government election news', '12345678 '*40, 'x']
    a = assess(texts, params, model, cfg)
    b = assess(texts, loaded, model, new_cfg)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)
    assert b[1][1] and b[1][2]


def test_negative_fixture_repeat(context):
    cfg, _, _, _ = context
    a = list(negative_examples(cfg.data_dir / 'test.csv', cfg))
    b = list(negative_examples(cfg.data_dir / 'test.csv', cfg))
    assert a == b and len(a) == cfg.negative_per_kind*4
    assert len({x[0] for x in a}) == 4


def test_metrics():
    actual = rejection_metrics([0, 0, 1, 1], [0.1, 1.1, 2., 3.], [False, True, True, True])
    assert actual == {'rejection_precision': 2/3, 'rejection_recall': 1., 'false_rejection_rate': .5, 'roc_auc': 1.}


def test_hash_guard(context, tmp_path):
    cfg, _, _, _ = context
    path = tmp_path / 'ml_model.joblib'
    path.write_bytes(cfg.model_path.read_bytes())
    manifest = {path.name: {'sha256': sha256(path), 'bytes': path.stat().st_size}}
    (tmp_path / 'artifacts_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    path.write_bytes(path.read_bytes() + b'altered')
    altered = cfg.model_copy(update={'model_path': path})
    with pytest.raises(ValueError, match='MISMATCH'):
        checked_model(altered)
