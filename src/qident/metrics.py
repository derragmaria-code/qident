"""Evaluation metrics for held-out representations and differential responses."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from ._utils import (array, endpoints, labels, number, permutation, scales,
                     selected, solve)


@dataclass(frozen=True)
class RankReport:
    correlations: np.ndarray
    assignment: np.ndarray
    per_factor: np.ndarray
    mcc: float


def spearman(factors, z, *, assignment=None):
    """Absolute matched Spearman score, with average ranks for ties.

    Fit a permutation on calibration rows by default. Pass it explicitly on
    test rows. Constant latent columns score zero as in the supplement.
    """
    s, z = endpoints(factors, z)
    if len(s) < 2 or (np.ptp(s, axis=0) == 0).any():
        raise ValueError("each factor must vary for rank evaluation")

    def normalized_ranks(x):
        r = rankdata(x, axis=0, method="average")
        r -= r.mean(0)
        norms = np.linalg.norm(r, axis=0)
        return r / np.where(norms > 0, norms, 1.)

    rho = np.clip(normalized_ranks(s).T @ normalized_ranks(z), -1., 1.)
    p = solve(-np.abs(rho)) if assignment is None else permutation(assignment, s.shape[1])
    per_factor = np.abs(selected(rho, p))
    return RankReport(rho, p, per_factor, float(per_factor.mean()))


def change_accuracy(z, z_prime, changed, *, scale=None, assignment=None):
    """Fraction of largest absolute changes matching the known factor.

    Identity assignment by default. First index wins ties, as in argmax.
    """
    a, b = endpoints(z, z_prime)
    n, d = a.shape
    p = np.arange(d) if assignment is None else permutation(assignment, d)
    observed = (np.abs(b-a) / scales(scale, d)).argmax(1)
    return float(np.mean(observed == p[labels(changed, n, d)]))


def correlation_condition(z):
    """Condition number of the latent correlation matrix. Singular gives inf."""
    z = array(z, "z", 2)
    centered = z - z.mean(0)
    if (np.ptp(z, axis=0) == 0).any() or len(z) <= z.shape[1]:
        return float('inf')
    x = centered / centered.std(0)
    correlation = x.T @ x / len(x)
    if np.linalg.matrix_rank(correlation) < z.shape[1]:
        return float('inf')
    return float(np.linalg.cond(correlation))


@dataclass(frozen=True)
class JacobianReport:
    energy: np.ndarray
    assignment: np.ndarray
    physical_off_energy: float
    nuisance_energy: float
    leakage: float
    nuisance_leakage: float
    poincare_rhs: float
    differential_loss: float
    sigma_min: np.ndarray
    kappa: np.ndarray
    p05_sigma_min: float
    p95_kappa: float
    conditioning_loss: float | None


def _quantile_with_inf(values, q):
    # Linear interpolation with infinite endpoints can otherwise return NaN.
    values = np.sort(values)
    x = (len(values)-1) * q
    low, high = int(np.floor(x)), int(np.ceil(x))
    if np.isinf(values[high]):
        return float('inf')
    return float(values[low] + (x-low) * (values[high]-values[low]))


def jacobian(J, *, scale=None, assignment=None, margin=None):
    """Analyze sampled derivatives in shape (N, factors d, outputs d+k).

    J[n,i,j] = partial h_j / partial s_i. First d outputs are physical.
    Default assignment is identity. Use 'optimal' to minimize off-axis energy.
    Ratios use all outputs. Proposition 9 uses physical off-axis energy only.
    The sample-based RHS is an estimate, never a uniform certificate.
    """
    j = array(J, "J", 3)
    _, d, width = j.shape
    if d < 2 or width < d:
        raise ValueError("expected J of shape (N,d,d+k), d >= 2, k >= 0")
    j = j / scales(scale, width)
    energy = np.square(j).mean(0)
    phys = energy[:, :d].copy()
    if assignment is None:
        p = np.arange(d)
    elif isinstance(assignment, str) and assignment == 'optimal':
        p = solve(-phys)
    else:
        p = permutation(assignment, d)
    phys[np.arange(d), p] = 0.
    off = float(phys.sum())
    nuisance = float(energy[:, d:].sum())
    total = float(energy.sum())
    singular = np.linalg.svd(j[:, :, :d], compute_uv=False)
    largest, smallest = singular[:, 0], singular[:, -1]
    kappa = np.full(len(j), np.inf)
    regular = smallest > np.finfo(float).eps * d * largest
    np.divide(largest, smallest, out=kappa, where=regular)
    penalty = None
    if margin is not None:
        penalty = float(np.square(np.maximum(0., number(margin, "margin") - smallest)).mean())
    return JacobianReport(
        energy=energy, assignment=p, physical_off_energy=off, nuisance_energy=nuisance,
        leakage=(off + nuisance) / total if total else float("nan"),
        nuisance_leakage=nuisance / total if total else float("nan"),
        poincare_rhs=off / np.pi**2,
        differential_loss=(off+nuisance) / (6*d*(width-1)),
        sigma_min=smallest, kappa=kappa, p05_sigma_min=float(np.quantile(smallest, .05)),
        p95_kappa=_quantile_with_inf(kappa, .95), conditioning_loss=penalty)
