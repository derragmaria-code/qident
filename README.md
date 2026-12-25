# qident

**Quantitative identifiability in neural representations**
Derrag Mariya · Python 3.10+ · NumPy and SciPy · v0.1.0

When one factor changes, a single latent coordinate may respond perfectly.
But what if two different factors always activate **the same coordinate**?

`qident` measures both the spread of each change and the cost of requiring
a consistent one-to-one assignment. It also measures whether a coordinate
keeps its meaning across objects.

[Install](#installation) · [Worked notebook](examples/Getting_started.ipynb) · [Diagnostic reference](docs/diagnostics.md) · [Citation](CITATION.cff) · [MIT License](LICENSE)

![As n grows, the estimated sparse-change loss approaches zero while the assignment cost approaches 0.5. The exact approximation error stays at 0.5.](docs/counterexample.png)

In this smooth, invertible example the coordinates are standardized. At
$n=1024$, the simulated sparse-change loss is only **0.00674**, yet the
optimal approximation error is **0.5**. [Reproduce the simulation](examples/counterexample.py).

## Installation

With Python 3.10 or later and Git installed, install directly from GitHub.

```sh
pip install git+https://github.com/derragmaria-code/qident.git
```

If you already cloned the repository, run this from its root instead.

```sh
python -m pip install .
```

## Run your first diagnostic

No dataset, trained model or GPU is needed.

```python
import numpy as np
import qident as qi

x, y = np.indices((2, 2))
z = np.stack([x + y, 0*x], axis=-1)
r = qi.grid(z)

print(r.epsilon, r.B_star, r.E_star)  # 0.0 0.25 0.25
```

Both factors change the first coordinate. Assigning distinct coordinates
forces one factor to use the second, which never changes. The table compares
this collision with a different failure where an object-specific offset
disappears from all within-object comparisons.

| Representation on a uniform binary grid | Sparse loss $\varepsilon$ | Assignment cost $B_*$ | Conditional error $C_*$ | Global error $G_*$ |
|---|---:|---:|---:|---:|
| Aligned $(x,y)$ | 0 | 0 | 0 | 0 |
| Collision $(x+y,0)$ | 0 | 0.25 | 0.25 | 0.25 |
| Object shift $(x+b,y)$ for equally likely $b=\pm1$ | 0 | 0 | 0 | 1 |

## Choose a diagnostic

| Data you have | Call | What you learn |
|---|---|---|
| Latent differences | `qi.q_squared(delta)` | Energy outside the dominant coordinate |
| One-factor pairs with known factor indices | `qi.pairs(z, zp, changed)` | Estimated assignment, inconsistency and error limits |
| Complete uniform factor grid | `qi.grid(z)` | Exact finite-grid approximation errors |
| Shuffled grid with object IDs | `qi.grid_from_rows(s, z, object_ids=ids)` | Conditional versus shared coordinate functions |
| Ordered factors and codes | `qi.spearman(s, z)` | Matched rank correlations |
| Sampled derivatives | `qi.jacobian(J)` | Physical and nuisance leakage, singular values and conditioning |
| Certified geometric bounds | `qi.geometric_bounds(epsilon, d=d, m=m, L=L)` | Whether the sufficient threshold applies |

## Mathematical interpretation

For independent factors and independent one-factor resampling, the population
error of the best coordinatewise approximation satisfies

$$
\frac{d}{2(d-1)}(\varepsilon+B_*) \le E_* \le \frac{d}{2}(\varepsilon+B_*).
$$

The bounds coincide in two dimensions. With objects held fixed and factors
conditionally independent, the target becomes $C_*$. Separate assignments
may minimize $B_*$, $C_*$ and $G_*$. The package solves each independently.

A complete grid gives exact results for its finite uniform law. Sampled
pairs give estimates. Sampled Jacobian quantiles cannot certify a uniform
geometric bound. A constant code can have zero approximation error, so
also check information preservation.

## Development and reproducibility

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python examples/counterexample.py
```

To rebuild the figure, install Matplotlib and run
`python examples/plot_counterexample.py`. The tests cover complete enumeration,
the paper's threshold table, separate optimal assignments, object shifts,
calibration and singular Jacobians. The GitHub Actions workflow builds a
wheel and runs the tests on Python 3.10, 3.12 and 3.13.

## Research context

Derrag Mariya (2026). *Quantitative Identifiability in Neural Representations:
Sparsity, Geometric Conditioning and Differential Operator Constraints.*
Research manuscript, 25 December 2026.

The result numbers below refer to the 25 December 2026 manuscript.
The [diagnostic reference](docs/diagnostics.md) explains the assumptions
and normalization for each calculation.

| Manuscript result | Python entry point | What it computes |
|---|---|---|
| Theorem 1 | `qi.pairs`, `qi.grid` | Two-sided error bounds from sparse changes and assignment cost |
| Theorem 2 and Corollary 5 | `qi.threshold`, `qi.geometric_bounds` | Sufficient threshold and population Spearman guarantee |
| Proposition 6 | [Counterexample](examples/counterexample.py) | Simulated sparse loss and assignment cost for the standardized example |
| Theorem 7 and Corollary 8 | `qi.grid`, `qi.alignment_energy` | Conditional and global errors on a grid, plus cross-object alignment energy |
| Proposition 9 | `qi.jacobian` | Estimated Poincaré bound from physical off-axis derivative energy |
