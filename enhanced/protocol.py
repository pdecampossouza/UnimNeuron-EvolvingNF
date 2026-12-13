"""Leakage-free fixed-coordinate protocol for controlled initial validation."""
import hashlib
import numpy as np


class PrefixMinMax:
    def __init__(self, prefix, clip=False):
        if isinstance(prefix, bool) or not isinstance(prefix, (int, np.integer)) or prefix < 1:
            raise ValueError('prefix must be a positive integer')
        self.prefix = int(prefix)
        self.clip = bool(clip)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < self.prefix:
            raise ValueError('Not enough calibration observations')
        calibration = X[:self.prefix]
        if not np.isfinite(calibration).all():
            raise ValueError('Nonfinite calibration data')
        self.minimum = calibration.min(axis=0)
        self.scale = calibration.max(axis=0) - self.minimum
        self.scale[self.scale == 0] = 1.
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        z = (X-self.minimum)/self.scale
        return np.clip(z, 0, 1) if self.clip else z


def controlled_stream(n=900, seed=42, scenario='recurring'):
    """Known labels from x0, then x1, then x0; same P(x), balanced expected priors."""
    if n < 6 or scenario not in ('stationary', 'abrupt', 'recurring'):
        raise ValueError('Invalid stream specification')
    X = np.random.default_rng(seed).random((n, 2))
    concept = np.zeros(n, dtype=np.int64)
    if scenario != 'stationary':
        concept[n//3:] = 1
    if scenario == 'recurring':
        concept[2*n//3:] = 0
    y = (X[np.arange(n), concept] >= 0.5).astype(np.int64)
    return X, y, concept


def stream_hash(X, y):
    X = np.ascontiguousarray(X, dtype='<f8')
    y = np.ascontiguousarray(y, dtype='<i8')
    h = hashlib.sha256()
    h.update(np.asarray(X.shape, dtype='<i8').tobytes())
    h.update(X.tobytes()); h.update(y.tobytes())
    return h.hexdigest()


def prequential(model, X, y, prefix=0):
    """The calibration prefix, if any, is learned but never scored."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not 0 <= prefix < len(y):
        raise ValueError('Invalid arrays or calibration prefix')
    pred = np.full(len(y), -1, dtype=int)
    counts = np.zeros(len(y), dtype=int)
    for t in range(len(y)):
        if t >= prefix:
            pred[t] = model.predict(X[t:t+1])[0]
        model.partial_fit(X[t:t+1], y[t:t+1])
        counts[t] = model.n_rules_
    return pred, counts
