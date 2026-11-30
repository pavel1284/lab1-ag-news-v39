"""LAB2: fixed-dimensional hashing, training-only TF-IDF and linear SVM."""
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from lab23.common import LABELS, batches, read_mode, rows, metrics


def vectorizer(cfg):
    return HashingVectorizer(n_features=cfg.features, alternate_sign=False, norm=None, dtype=np.float64)


def fit_idf(vector, source_file, allowed_file, chunk_size):
    """Guard the data lineage before learning statistics (including negative test)."""
    if Path(allowed_file).resolve() != Path(source_file).resolve():
        raise ValueError('LEAKAGE: IDF must be fitted exclusively on the training split')
    df = np.zeros(vector.n_features, dtype=np.int64)
    count = 0
    for batch in batches(rows(source_file), chunk_size):
        matrix = vector.transform(text for text, _ in batch)
        df += np.bincount(matrix.indices, minlength=vector.n_features)
        count += len(batch)
    if not count:
        raise ValueError('Empty training split')
    tfidf = TfidfTransformer()
    tfidf.idf_ = np.log((1 + count) / (1 + df)) + 1
    return tfidf


def predict(model, path, mode, size):
    labels, scores = [], []
    for batch in batches(read_mode(path, mode), size):
        labels.extend(y for _, y in batch)
        scores.append(model.decision_function([text for text, _ in batch]))
    return np.asarray(labels), np.concatenate(scores)


def train(cfg, work, mode, alpha, epochs=None, repeat_volume=1):
    path = work / 'train.csv'
    source = read_mode(path, mode)
    vector = vectorizer(cfg)
    if mode == 'full':
        texts, labels = zip(*source)
        counts = vector.transform(texts)
        tfidf = fit_idf(vector, path, path, cfg.chunk_size)
        matrix = tfidf.transform(counts)
        y = np.asarray(labels)
    else:
        tfidf = fit_idf(vector, path, path, cfg.chunk_size)
    estimator = SGDClassifier(loss='hinge', alpha=alpha, random_state=cfg.seed, shuffle=False,
                              max_iter=1, tol=None, learning_rate='optimal')
    for _ in range(epochs or cfg.epochs):
        for _ in range(repeat_volume):
            if mode == 'full':
                for i in range(0, len(y), cfg.chunk_size):
                    estimator.partial_fit(matrix[i:i+cfg.chunk_size], y[i:i+cfg.chunk_size], classes=LABELS)
            else:
                for batch in batches(rows(path), cfg.chunk_size):
                    x = tfidf.transform(vector.transform([text for text, _ in batch]))
                    estimator.partial_fit(x, np.asarray([y for _, y in batch]), classes=LABELS)
    return Pipeline([('hashing', vector), ('tfidf', tfidf), ('linear_svm', estimator)])


def validate(model, cfg, work, mode):
    return metrics(*predict(model, work / 'val.csv', mode, cfg.chunk_size))


def save_and_check(model, path, sample):
    joblib.dump(model, path, compress=3)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(model.decision_function(sample), loaded.decision_function(sample))
