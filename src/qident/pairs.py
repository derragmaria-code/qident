"""Sparse changes and shared assignments, Sections 2, 3 and 7."""
from dataclasses import dataclass

import numpy as np

from ._utils import (array, endpoints, integer, labels, number, permutation,
                     scales, selected, solve)


def q_squared(delta):
    """Squared distance to the nearest axis along the final dimension.

    Remove one maximum before summing, preserving small residuals and tied maxima.
    """
    x = array(delta, "delta")
    if x.ndim < 1 or x.shape[-1] < 2:
        raise ValueError("delta needs at least two coordinates")
    residual = np.abs(x)
    np.put_along_axis(residual, residual.argmax(-1, keepdims=True), 0., axis=-1)
    return np.square(residual).sum(-1)


def sparse_loss(z, z_prime, *, k=1, tau=1e-6):
    """Batch R_change from the supplement. Returns a scalar, without gradients."""
    a, b = endpoints(z, z_prime)
    k = integer(k, 'k', 1)
    if k >= a.shape[1]:
        raise ValueError("k must be smaller than the number of latent coordinates")
    v = np.concatenate((a, b)).var(0) + number(tau, 'tau')
    if (v == 0).any():
        raise ValueError("constant coordinate requires positive tau")
    return float(np.sort((b - a)**2 / v, axis=1)[:, :-k].mean())


@dataclass(frozen=True)
class PairReport:
    """All matrices have factor rows and latent columns. Bounds use Theorem 1."""
    A: np.ndarray
    epsilon_by_factor: np.ndarray
    deficits: np.ndarray
    assignment: np.ndarray
    counts: np.ndarray | None

    @property
    def epsilon(self):
        return float(self.epsilon_by_factor.mean())

    def B(self, assignment):
        """Inconsistency for one specified factor-to-coordinate permutation."""
        p = permutation(assignment, len(self.A))
        return float(selected(self.deficits, p).mean())

    @property
    def B_star(self):
        return self.B(self.assignment)

    def bounds(self, assignment=None):
        """Plug-in limits for pairs, exact finite-law limits for a complete grid."""
        d = len(self.A)
        b = self.B_star if assignment is None else self.B(assignment)
        upper = d * (self.epsilon + b) / 2
        return upper / (d - 1), upper

    @property
    def lower(self):
        return self.bounds()[0]

    @property
    def upper(self):
        return self.bounds()[1]

    def summary(self):
        return dict(epsilon=self.epsilon, B_star=self.B_star,
                    assignment=self.assignment.tolist(), lower=self.lower, upper=self.upper)


def _statistics(delta):
    """Reduce an arbitrary block of changes without subtracting large totals."""
    delta = delta.reshape(-1, delta.shape[-1])
    sq = np.square(delta)
    deficit = sq.max(axis=1, keepdims=True) - sq
    return sq.sum(0), deficit.sum(0), q_squared(delta).sum()


def pairs(z, z_prime, changed, *, scale=None, distinct_levels=None):
    """Estimate epsilon, A, B_star and limits from labeled one-factor pairs.

    Endpoints have shape (N,d). changed[n] is the resampled factor, even when
    its new value happens to be equal. Each factor gets equal total weight.
    Use distinct_levels only for uniform draws forced to differ (Section 7).
    """
    a, b = endpoints(z, z_prime)
    n, d = a.shape
    c = labels(changed, n, d)
    counts = np.bincount(c, minlength=d)
    if (counts == 0).any():
        raise ValueError(f"missing pairs for factors {np.flatnonzero(counts == 0).tolist()}")
    weights = 1. / counts
    if distinct_levels is not None:
        levels = np.asarray(distinct_levels)
        if levels.shape != (d,) or levels.dtype.kind not in 'iu' or (levels < 2).any():
            raise ValueError("distinct_levels needs one integer >= 2 per factor")
        weights *= 1. - 1. / levels
    delta = (b - a) / scales(scale, d)
    A = np.empty((d, d))
    deficits = np.empty_like(A)
    eps = np.empty(d)
    for i in range(d):
        A[i], deficits[i], eps[i] = _statistics(delta[c == i])
    deficits *= weights[:, None]
    # Subtracting A from a row constant turns maximization into minimization.
    return PairReport(A * weights[:, None], eps * weights, deficits,
                      solve(deficits), counts)


def alignment_energy(z, z_prime, *, scale=None):
    """Estimate I from matched states and two independent object draws."""
    a, b = endpoints(z, z_prime)
    return float(np.square((a - b) / scales(scale, a.shape[1])).sum(1).mean() / 2)
