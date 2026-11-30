"""Offline unit/integration tests. Fixture is deliberately not real AG News."""
import csv

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfTransformer

from lab23 import ml
from lab23 import dl
from lab23.common import DLSettings, MLSettings, intervals, load_config, prepare, rows, sha256, verify_raw
from lab23.run import smoke_fixture


@pytest.fixture
def dataset(tmp_path):
    cfg = load_config(2, smoke_fixture(2, tmp_path))
    work = tmp_path / 'work'
    manifest = prepare(cfg, work, smoke=True)
    return cfg, work, manifest


@pytest.mark.parametrize('bad', [{'chunk_size': 0}, {'alpha_candidates': [-1, 0.1]}, {'validation_fraction': 1}])
def test_ml_config_rejects(bad):
    with pytest.raises(ValidationError):
        MLSettings.model_validate({'alpha_candidates': [0.001, 0.01], **bad})


@pytest.mark.parametrize('bad', [{'kernel_size': 4}, {'epochs': 2, 'patience': 2}, {'chunk_size': 0}])
def test_dl_config_rejects(bad):
    with pytest.raises(ValidationError):
        DLSettings.model_validate(bad)


def test_split_is_deterministic_disjoint(dataset):
    cfg, work, split = dataset
    ids = []
    for name in ('train', 'val'):
        with (work / f'{name}.csv').open(encoding='utf-8') as f:
            ids.append({row['row_id'] for row in csv.DictReader(f)})
    assert ids[0].isdisjoint(ids[1])
    assert len(ids[0] | ids[1]) == 144
    assert prepare(cfg, work, smoke=True) == split


def test_raw_hash_negative(dataset):
    cfg, _, _ = dataset
    with (cfg.data_dir / 'train.csv').open('ab') as f:
        f.write(b'X')
    with pytest.raises(ValueError, match='MISMATCH'):
        verify_raw(cfg, smoke=True)


def test_tfidf_matches_sklearn(dataset):
    cfg, work, _ = dataset
    path = work / 'train.csv'
    vector = ml.vectorizer(cfg)
    x = vector.transform(text for text, _ in rows(path))
    actual = ml.fit_idf(vector, path, path, cfg.chunk_size)
    expected = TfidfTransformer().fit(x)
    np.testing.assert_allclose(actual.idf_, expected.idf_)


def test_leakage_detected(dataset):
    cfg, work, _ = dataset
    with pytest.raises(ValueError, match='LEAKAGE'):
        ml.fit_idf(ml.vectorizer(cfg), work / 'val.csv', work / 'train.csv', cfg.chunk_size)


def test_ml_modes_and_checkpoint(dataset):
    cfg, work, _ = dataset
    models = [ml.train(cfg, work, mode, 0.001) for mode in ('full', 'chunks')]
    y1, s1 = ml.predict(models[0], cfg.data_dir / 'test.csv', 'full', cfg.chunk_size)
    y2, s2 = ml.predict(models[1], cfg.data_dir / 'test.csv', 'chunks', cfg.chunk_size)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_allclose(s1, s2, atol=1e-10)
    path = work / 'model.joblib'
    ml.save_and_check(models[0], path, ['world news today'])
    assert len(sha256(path)) == 64
    for item in intervals(y1, s1, cfg):
        assert 0 <= item['ci_low'] <= item['ci_high'] <= 1.0000001


def test_dl_loaders_models_checkpoint(dataset):
    _, work, _ = dataset
    cfg = DLSettings(chunk_size=16, vocab_size=128, max_length=16, embedding_dim=8,
                     channels=8, epochs=2, patience=1, threads=1)
    models = [dl.train(cfg, work, mode) for mode in ('full', 'chunks')]
    for (model, vocab, history) in models:
        assert history
        assert len(vocab) <= cfg.vocab_size-2
        assert model(torch.zeros((2, cfg.max_length), dtype=torch.long)).shape == (2, 4)
    for a, b in zip(models[0][0].parameters(), models[1][0].parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    vocab = models[0][1]
    source = dl.loader(cfg, work / 'val.csv', vocab, 'chunks')
    assert isinstance(source.dataset, dl.StreamDataset)
    assert not hasattr(source.dataset, 'data')
    sample, _ = next(iter(source))
    dl.save_and_check(models[0][0], vocab, cfg, work / 'model.pt', sample)
