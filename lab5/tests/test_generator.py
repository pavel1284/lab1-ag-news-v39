import pandas as pd
import pytest
from pydantic import ValidationError

from lab5.generator import Settings, Generator, compare, feature_frame, load_config, psi, save, words


@pytest.fixture
def gen(tmp_path):
    path = tmp_path/'train.csv'
    pd.DataFrame([(f'theme {k} news match report science business today world number {i}', k)
                  for k in range(4) for i in range(30)], columns=['text', 'label']).to_csv(path, index=False)
    return Generator(path, 40)


def cfg(**kw):
    return Settings.model_validate({'volume': 200, **kw})


def test_repeat(gen, tmp_path):
    a, b = tmp_path/'a.csv', tmp_path/'b.csv'
    save(gen.generate(cfg()), a)
    save(gen.generate(cfg()), b)
    assert a.read_bytes() == b.read_bytes()
    save(gen.generate(cfg(seed=40)), b)
    assert a.read_bytes() != b.read_bytes()


def test_output_and_modes(gen):
    a, b = (gen.generate(cfg(mode=m)) for m in ['similar', 'random'])
    assert list(a) == ['text', 'label'] and len(a) == 200 and set(a.label) == set(range(4))
    fa, fb = feature_frame(a, gen.known), feature_frame(b, gen.known)
    assert fa.known_mass.mean() > fb.known_mass.mean()
    assert len(compare(fa, fb, 'random')) == 7
    assert len(compare(fa, fa, 'similar')) == 7
    assert psi([1, 1], [1, 1]) == 0


def test_length_and_vocab(gen):
    a = gen.generate(cfg())
    b = gen.generate(cfg(length_scale=3.))
    c = gen.generate(cfg(vocabulary_shift=1.))
    assert b.text.map(lambda s: len(words(s))).mean() > 2.9*a.text.map(lambda s: len(words(s))).mean()
    assert feature_frame(c, gen.known).noise_mass.min() == 1


def test_class_and_flip(gen):
    a = gen.generate(cfg(class_weights=(1, 0, 0, 0)))
    b = gen.generate(cfg(class_weights=(1, 0, 0, 0), label_flip=1))
    assert set(a.label) == {0} and 0 not in set(b.label)


@pytest.mark.parametrize('bad', [{'volume': 0}, {'mode': 'wrong'}, {'class_weights': (0, 0, 0, 0)},
                                {'vocabulary_shift': 2}, {'length_scale': 0}, {'label_flip': -1}])
def test_bad_config(bad):
    with pytest.raises(ValidationError):
        cfg(**bad)


def test_bad_source(tmp_path):
    path = tmp_path/'x.csv'
    pd.DataFrame([('text', 1)], columns=['text', 'label']).to_csv(path, index=False)
    with pytest.raises(ValueError):
        Generator(path)


def test_load():
    assert load_config().variant == 39
