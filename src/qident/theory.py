"""Population formulas. None of these routines validates model assumptions."""
from dataclasses import dataclass
from math import exp, lgamma, log, pi, sqrt

from ._utils import integer, number


def log_threshold(d, m, L):
    """Natural log of epsilon_0 in Theorem 2, including the affine case."""
    d = integer(d, 'd')
    m = number(m, 'm', positive=True)
    L = number(L, 'L')
    if L == 0:
        return 2*log(m) - log(12*d)
    delta = m / sqrt(2)
    R = min(.5, d * delta / ((d+5) * L))
    T = min(.5, 6 * delta / ((d+5) * L))
    b = delta - L * (R + T/2)
    log_volume = d/2 * log(pi) - lgamma(d/2 + 1)
    return log_volume + d*log(R) + 3*log(T) + 2*log(b) - log(3*d) - d*log(2)


def threshold(d, m, L):
    """Sufficient threshold epsilon_0. For underflow use log_threshold."""
    log_e0 = log_threshold(d, m, L)
    if L == 0:
        return float(m) * float(m) / (12 * int(d))
    return exp(log_e0)


@dataclass(frozen=True)
class GeometricBounds:
    epsilon_0: float
    below_threshold: bool
    error_upper: float | None
    spearman_lower: float | None


def geometric_bounds(epsilon, *, d, m, L):
    """Evaluate Theorem 2 and Corollary 5 given valid *population* inputs.

    Requires independent uniform factors on the unit cube, C1 extension and
    certified uniform Jacobian bounds. epsilon may be a valid upper bound.
    No conclusions are returned at or above the strict threshold.
    """
    e = number(epsilon, "epsilon")
    e0 = threshold(d, m, L)
    m = float(m)
    ok = e == 0 or e < e0
    if not ok:
        return GeometricBounds(e0, False, None, None)
    return GeometricBounds(e0, True, int(d) * e / 2, 1 - 12 * (e / m) / m)


def hoeffding_upper(epsilon_hat, *, M, n, eta=0.05):
    """One-sided Section 7 bound for iid holdout draws and a fixed model.

    epsilon_hat is the ordinary sample mean of q_squared for a uniform random
    factor and independent resampling. M uniformly bounds the Jacobian norm.
    """
    e = number(epsilon_hat, "epsilon_hat")
    M = number(M, "M")
    n = integer(n, "n", 1)
    eta = number(eta, "eta", positive=True)
    if eta >= 1:
        raise ValueError("eta must be strictly between zero and one")
    return e + M**2 * sqrt(-log(eta) / (2*n))
