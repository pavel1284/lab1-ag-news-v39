"""Window-based P3 drift detector. Reference and threshold frozen before the stream."""
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml
from pathlib import Path

from lab5.generator import psi, words
from lab23.common import CLASSES


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    seed: int = Field(39, ge=0)
    window: int = Field(512, ge=128, le=4096)
    step: int = Field(512, ge=128, le=4096)
    threshold: float = Field(.30, ge=.1, le=2.)
    max_detection_windows: int = Field(2, ge=1, le=5)
    max_false_alerts: int = Field(1, ge=0, le=1)
    workers: int = Field(4, ge=2, le=32)
    repeats: int = Field(3, ge=3, le=10)
    benchmark_requests: int = Field(20, ge=10, le=200)
    batch_size: int = Field(32, ge=4, le=64)
    service_config: Path = Path('configs/lab6.yaml')
    generator_config: Path = Path('configs/lab5.yaml')

    @model_validator(mode='after')
    def validate_step(self):
        if self.step > self.window:
            raise ValueError('step must be <= window')
        return self


def load_config(path='configs/lab7.yaml'):
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding='utf-8')))


def features(text, prediction, known):
    ws = words(text)
    n = max(1, len(ws))
    return {'length': len(ws), 'word_length': sum(map(len, ws))/n,
            'known_mass': sum(w in known for w in ws)/n,
            'prediction': int(CLASSES.index(prediction))}


def compare(reference, current):
    return {f'psi_{k}': psi(reference[k], current[k]) for k in ('length', 'word_length', 'known_mass')} | {
        'csi_prediction': psi(reference['prediction'], current['prediction'], [-.5, .5, 1.5, 2.5, 3.5])}


def evaluate_window(reference, current, cfg):
    scores = compare(reference, current)
    return {**scores, 'alert': any(x >= cfg.threshold for x in scores.values())}


def evidently_snapshot(reference, current):
    from evidently import Report, Dataset, DataDefinition
    from evidently.presets import DataDriftPreset
    definition = DataDefinition(numerical_columns=['length', 'word_length', 'known_mass'],
                                categorical_columns=['prediction'])
    def dataset(frame):
        data = frame.copy()
        data['prediction'] = data.prediction.astype(str)
        return Dataset.from_pandas(data, data_definition=definition)
    return Report([DataDriftPreset(method='psi')]).run(dataset(current), dataset(reference))


def windows(records, size, step):
    for i in range(0, len(records)-size+1, step):
        yield i, pd.DataFrame(records[i:i+size])
