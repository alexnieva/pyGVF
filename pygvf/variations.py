"""Tools for testing a follower: controlled variations and an early-recognition measure."""
import numpy as np


def transform(x, speed=1.0, scale=1.0):
    """Time-stretch a gesture by `speed` (>1 = faster, fewer frames; linear interpolation)
    and scale it about its first sample (GVF's origin when translate is on)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = int(round((n - 1) / speed)) + 1
    pos = np.linspace(0, n - 1, m)
    y = np.column_stack([np.interp(pos, np.arange(n), x[:, j]) for j in range(x.shape[1])])
    return y[0] + scale * (y - y[0])


def confident_from(probs, correct, level=0.8):
    """First frame, as a share of the gesture, from which class `correct` (an index into
    each probability vector) stays the likeliest and above `level` until the end.
    NaN if it never does."""
    sure = None
    for i, p in enumerate(probs):
        p = np.asarray(p)
        if p.argmax() == correct and p[correct] > level:
            sure = i if sure is None else sure
        else:
            sure = None
    return sure / len(probs) if sure is not None else np.nan
