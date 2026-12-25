"""Common validation and factor-to-coordinate assignment conventions."""
from numbers import Integral, Real

import numpy as np
from scipy.optimize import linear_sum_assignment


def array(x, name, ndim=None):
    a = np.asarray(x)
    if a.dtype.kind not in 'iuf' or a.size == 0:
        raise ValueError(f"{name} must be a nonempty real numeric array")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} axes, got shape {a.shape}")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return a


def integer(x, name, minimum=2):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(x)


def number(x, name, positive=False):
    if (isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x)
            or x < 0 or (positive and x == 0)):
        kind = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {kind}")
    return float(x)


def permutation(p, d):
    x = np.asarray(p)
    if (x.shape != (d,) or x.dtype.kind not in 'iu'
            or not np.array_equal(np.sort(x), np.arange(d))):
        raise ValueError(f"assignment must be a permutation of 0,...,{d-1}")
    return x.astype(int)


def solve(cost):
    rows, cols = linear_sum_assignment(cost)
    p = np.empty(len(rows), dtype=int)
    p[rows] = cols
    return p


def selected(matrix, p):
    return matrix[np.arange(len(p)), p]


def scales(scale, d):
    if scale is None:
        return np.ones(d)
    s = array(scale, 'scale', 1)
    if s.shape != (d,) or np.any(s <= 0):
        raise ValueError(f"scale needs {d} strictly positive entries")
    return s


def endpoints(z, z_prime):
    a = array(z, 'z', 2)
    b = array(z_prime, 'z_prime', 2)
    if a.shape != b.shape or a.shape[1] < 2:
        raise ValueError("endpoints must have the same shape (N, d), d >= 2")
    return a, b


def labels(changed, n, d):
    c = np.asarray(changed)
    if c.shape != (n,) or c.dtype.kind not in 'iu' or np.any((c < 0) | (c >= d)):
        raise ValueError(f"changed must contain {n} integer indices in [0, {d})")
    return c.astype(int)
