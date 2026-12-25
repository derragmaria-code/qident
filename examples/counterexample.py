"""Section 6. Monte Carlo approximation to the continuous example."""
import numpy as np
import qident as qi


def representation(s, n):
    """Evaluate h_n using the analytic population mean and variance."""
    x, y = s.T
    u = y**n + y/n**2
    mean = 1/(n+1) + 1/(2*n**2)
    var = (1/(2*n+1) - 1/(n+1)**2 + 1/(12*n**4)
           + 1/(n*(n+1)*(n+2)))
    return np.column_stack([np.sqrt(6)*(x+y-1), (u-mean)/np.sqrt(var)])


if __name__ == '__main__':
    # Monte Carlo rather than a full grid, so large n remains tractable.
    rng = np.random.default_rng(2026)
    n_pairs = 400_000
    s = rng.random((n_pairs, 2))
    changed = np.arange(n_pairs) % 2
    sp = s.copy()
    sp[np.arange(n_pairs), changed] = rng.random(n_pairs)
    print("   n   epsilon    B_star    sum       corr_cond")
    for n in (2, 16, 128, 1024):
        z = representation(s, n)
        r = qi.pairs(z, representation(sp, n), changed)
        print(f"{n:4}   {r.epsilon:.5f}   {r.B_star:.5f}   {r.upper:.5f}   "
              f"{qi.correlation_condition(z):.4f}")
    print("Population E_star is 0.5 for every n. The sum above uses sampled pairs.")
