"""Exact finite uniform product-law diagnostics for Sections 3 and 8."""
from dataclasses import dataclass
from math import prod

import numpy as np

from ._utils import array, permutation, selected, solve
from .pairs import PairReport, _statistics


@dataclass(frozen=True)
class GridReport(PairReport):
    """Conditional, global and cross-object errors with independent optimizations."""
    C: np.ndarray
    G: np.ndarray
    H: np.ndarray
    assignment_C: np.ndarray
    assignment_G: np.ndarray
    I: float
    scale: np.ndarray

    @property
    def C_star(self):
        return float(selected(self.C, self.assignment_C).sum())

    @property
    def G_star(self):
        return float(selected(self.G, self.assignment_G).sum())

    @property
    def E_star(self):
        """Best error using one function per factor shared across all objects."""
        return self.G_star

    @property
    def gap(self):
        return self.G_star - self.C_star

    @property
    def gap_bounds(self):
        return (float(selected(self.H, self.assignment_G).sum()),
                float(selected(self.H, self.assignment_C).sum()))

    def at(self, assignment):
        """Return the decomposition and global limits for a fixed permutation."""
        p = permutation(assignment, len(self.A))
        c, g, h = (float(selected(m, p).sum()) for m in (self.C, self.G, self.H))
        lo, hi = self.bounds(p)
        return dict(C=c, G=g, H=h, B=self.B(p), global_lower=lo+h, global_upper=hi+h)

    @property
    def bound_ok(self):
        """Numerical check of the optimized inequalities, allowing for roundoff."""
        tol = 1e-10 * max(1., self.upper, self.G_star, self.I)
        a, b = self.gap_bounds
        return (self.lower - tol <= self.C_star <= self.upper + tol
                and a - tol <= self.gap <= b + tol
                and self.G_star <= self.upper + self.I + tol)

    def summary(self):
        return dict(**super().summary(), C_star=self.C_star, G_star=self.G_star,
                    gap=self.gap, gap_bounds=self.gap_bounds, I=self.I,
                    assignment_C=self.assignment_C.tolist(),
                    assignment_G=self.assignment_G.tolist(), bound_ok=self.bound_ok)


def grid(z, *, objects=False, standardize=False):
    """Analyze z with axes (n1,...,nd,d), optionally preceded by an object axis.

    Every cell and object is equally likely. With objects=True each state must
    occur for each object in the same order. Only use the d physical outputs.
    Pooled standardization divides by population SD floored at 1e-10, as in
    gridcheck. Without objects, C_star = G_star = E_star.
    """
    g = array(z, "z")
    if not objects:
        g = g[None, ...]
    d = g.shape[-1] if g.ndim >= 2 else 0
    if d < 2 or g.ndim != d + 2 or min(g.shape[1:-1]) < 2:
        raise ValueError("expected (n1,...,nd,d), d and levels >= 2, "
                         "with a leading object axis if objects=True")
    scale = np.ones(d)
    if standardize:
        flat = g.reshape(-1, d)
        scale = np.maximum(flat.std(0), 1e-10)
        g = (g - flat.mean(0)) / scale
    # Work on one level against the remaining levels, never a Cartesian
    # product of all grid points. Symmetry accounts for both pair orders.
    A, deficits, C, H = np.zeros((4, d, d))
    eps = np.zeros(d)
    for i, levels in enumerate(g.shape[1:-1]):
        q = np.moveaxis(g, 1+i, 1).reshape(len(g), levels, -1, d)
        means = q.mean(2)                    # E[Z | object, S_i]
        C[i] = q.var(2).mean((0, 1))
        H[i] = means.var(0).mean(0)
        for t in range(levels - 1):
            energy, cost, loss = _statistics(q[:, t+1:] - q[:, t:t+1])
            A[i] += energy
            deficits[i] += cost
            eps[i] += loss
        # Denominator includes the zero-change diagonal.
        weight = 2. / (levels**2 * len(g) * q.shape[2])
        A[i] *= weight
        deficits[i] *= weight
        eps[i] *= weight
    G = C + H
    alignment = float(g.var(axis=0).reshape(-1, d).mean(0).sum())
    return GridReport(A, eps, deficits, solve(deficits), None, C, G, H,
                      solve(C), solve(G), alignment, scale)


def grid_from_rows(factors, z, *, object_ids=None, standardize=False):
    """Reorder a complete, possibly shuffled table then call grid.

    factors and z have shape (N,d). Factors are discrete numeric levels. Object
    IDs may also be strings. Duplicates, missing combinations and NaNs fail.
    """
    s = array(factors, "factors", 2)
    z = array(z, "z", 2)
    if s.shape != z.shape or s.shape[1] < 2:
        raise ValueError("factors and z must both have shape (N,d), d >= 2")
    columns = list(s.T)
    if object_ids is not None:
        ids = np.asarray(object_ids)
        if ids.shape != (len(s),) or ids.dtype.kind not in "iufUS":
            raise ValueError("object_ids must be one numeric or string ID per row")
        if ids.dtype.kind == "f" and not np.isfinite(ids).all():
            raise ValueError("object_ids must be finite")
        columns.insert(0, ids)
    axes = [np.unique(col, return_inverse=True) for col in columns]
    shape = tuple(len(values) for values, _ in axes)
    if prod(shape) != len(s):
        raise ValueError("expected a complete product grid with one row per cell")
    idx = np.ravel_multi_index(tuple(index for _, index in axes), shape)
    if np.unique(idx).size != len(idx):
        raise ValueError("duplicate grid cells and missing combinations")
    values = z[np.argsort(idx)].reshape(*shape, s.shape[1])
    return grid(values, objects=object_ids is not None, standardize=standardize)
