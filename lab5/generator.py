"""Class-conditioned bootstrap + multinomial token replacement and controlled P3 drift."""
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import ks_2samp

TOKEN = re.compile(r'(?u)\b\w\w+\b')
CLASSES = range(4)


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    variant: Literal[39] = 39
    mode: Literal['similar', 'random'] = 'similar'
    seed: int = Field(39, ge=0, le=2**32-1)
    volume: int = Field(12000, ge=4, le=500000)
    length_scale: float = Field(1., ge=.1, le=20.)
    vocabulary_shift: float = Field(0., ge=0, le=1)
    label_flip: float = Field(0., ge=0, le=1)
    class_weights: tuple[float, float, float, float] = (.25, .25, .25, .25)
    token_replace: float = Field(.04, ge=.001, le=.5)
    max_vocab: int = Field(1500, ge=8, le=20000)
    source: Path = Path('.cache/labs23/lab2/work/train.csv')

    @model_validator(mode='after')
    def weights(self):
        if any(not np.isfinite(x) or x < 0 for x in self.class_weights) or sum(self.class_weights) <= 0:
            raise ValueError('class_weights must be finite, non-negative and nonzero')
        return self


def load_config(path='configs/lab5.yaml'):
    return Settings.model_validate(yaml.safe_load(Path(path).read_text(encoding='utf-8')))


def words(text):
    return TOKEN.findall(text.lower())


def noise(rng, n):
    alphabet = np.array(list('abcdefghijklmnopqrstuvwxyz'))
    return ['zz' + ''.join(rng.choice(alphabet, size=int(rng.integers(8, 15)))) for _ in range(n)]


class Generator:
    def __init__(self, source, max_vocab=1500):
        frame = pd.read_csv(source, usecols=['text', 'label'], keep_default_na=False)
        if set(frame.label) != set(CLASSES) or not frame.text.str.strip().all():
            raise ValueError('Expected nonempty AG News rows and four classes')
        self.groups, self.lex = [], []
        for k in CLASSES:
            texts = frame.loc[frame.label == k, 'text'].tolist()
            counts = Counter(w for text in texts for w in words(text))
            lex = counts.most_common(max_vocab)
            if not lex:
                raise ValueError('No valid tokens')
            vocab, freq = zip(*lex)
            probs = np.asarray(freq, dtype=float)
            self.groups.append(texts)
            self.lex.append((np.array(vocab), probs/probs.sum()))
        self.known = set(w for lex, _ in self.lex for w in lex)

    def generate(self, cfg):
        rng = np.random.default_rng(cfg.seed)
        probs = np.asarray(cfg.class_weights, float)
        labels = rng.choice(4, cfg.volume, p=probs/probs.sum())
        records = []
        for k in labels:
            if cfg.mode == 'random':
                text = ' '.join(noise(rng, int(rng.integers(5, 121))))
            else:
                texts = self.groups[k]
                base = texts[int(rng.integers(len(texts)))]
                hits = list(TOKEN.finditer(base))
                vocab, p = self.lex[k]
                n = len(hits)
                if n:
                    take = set(rng.choice(n, min(n, max(1, round(n*cfg.token_replace))), replace=False))
                    parts, pos = [], 0
                    for i, hit in enumerate(hits):
                        parts.append(base[pos:hit.start()])
                        parts.append(str(rng.choice(vocab, p=p)) if i in take else hit.group())
                        pos = hit.end()
                    parts.append(base[pos:])
                    text = ''.join(parts)
                else:
                    text = str(vocab[0])
            if cfg.length_scale != 1:
                ws = words(text) or ['news']
                n = max(1, round(len(ws)*cfg.length_scale))
                text = ' '.join((ws*((n+len(ws)-1)//len(ws)))[:n])
            if cfg.vocabulary_shift:
                ws = words(text) or ['news']
                n = max(1, round(len(ws)*cfg.vocabulary_shift))
                for i, w in zip(rng.choice(len(ws), n, replace=False), noise(rng, n)):
                    ws[i] = w
                text = ' '.join(ws)
            y = int(k)
            if rng.random() < cfg.label_flip:
                y = (y + int(rng.integers(1, 4))) % 4
            records.append((text, y))
        return pd.DataFrame(records, columns=['text', 'label'])


def save(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8', lineterminator='\n')


def text_features(text, known):
    ws = words(text)
    n = max(1, len(ws))
    return [len(ws), sum(map(len, ws))/n, len(set(ws))/n, sum(w in known for w in ws)/n,
            sum(w.startswith('zz') for w in ws)/n, sum(c.isdigit() for c in text)/max(len(text), 1)]


FEATURES = ['length', 'word_length', 'unique_ratio', 'known_mass', 'noise_mass', 'digit_ratio']


def feature_frame(frame, known):
    return pd.DataFrame([text_features(t, known) for t in frame.text], columns=FEATURES).assign(label=frame.label.values)


def psi(a, b, edges=None):
    a, b = np.asarray(a), np.asarray(b)
    if edges is None:
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11))[1:-1])
        # Constant references must still distinguish values outside the constant.
        if len(edges) == 1:
            edges = np.array([edges[0]-1e-10, edges[0]+1e-10])
        edges = np.r_[-np.inf, edges, np.inf]
    p = np.histogram(a, bins=edges)[0].astype(float) + .5
    q = np.histogram(b, bins=edges)[0].astype(float) + .5
    p, q = p/p.sum(), q/q.sum()
    return float(np.sum((p-q)*np.log(p/q)))


def compare(real, artificial, mode):
    records = []
    for name in FEATURES + ['label']:
        a, b = real[name], artificial[name]
        v = psi(a, b, [-.5, .5, 1.5, 2.5, 3.5] if name == 'label' else None)
        ks = float(ks_2samp(a, b).statistic)
        ok = (min(v, ks) <= .1) if mode == 'similar' else v >= .2
        records.append(dict(mode=mode, feature=name, real_mean=float(a.mean()), synthetic_mean=float(b.mean()),
                            psi=v, ks=ks, status='PASS' if ok else 'FAIL'))
    return records
