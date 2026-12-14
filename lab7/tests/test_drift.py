import pandas as pd
import pytest
from pydantic import ValidationError
from lab7.drift import Settings, compare, evaluate_window, features, windows
from lab7.parallel import BatchRequest


def test_drift():
    ref = pd.DataFrame({'length': [10, 20, 30, 40]*200, 'word_length': [4, 5]*400,
                        'known_mass': [.7, .8]*400, 'prediction': [0, 1, 2, 3]*200})
    cfg = Settings()
    assert not evaluate_window(ref, ref, cfg)['alert']
    bad = ref.assign(length=ref.length*10, prediction=0, known_mass=0)
    assert evaluate_window(ref, bad, cfg)['alert']
    assert compare(ref, bad)['csi_prediction'] > cfg.threshold


def test_windows():
    assert [i for i, _ in windows([{'x': 1}]*12, 4, 2)] == [0, 2, 4, 6, 8]
    assert features('team team news', 'Sports', {'team'})['known_mass'] == 2/3


def test_bad_config():
    with pytest.raises(ValidationError):
        Settings(window=128, step=256)
    with pytest.raises(ValidationError):
        BatchRequest(items=[{'text': 'a'}], workers=0)
