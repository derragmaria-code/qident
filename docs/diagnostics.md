# Diagnostic reference

[Quickstart](../README.md#run-your-first-diagnostic) · [Manuscript results and functions](../README.md#research-context)

## Choose the input you have

| Available data | Function | Output |
|---|---|---|
| Differences with no labels | `q_squared(delta)` | Squared distance to an axis for each row |
| Paired codes, no labels | `sparse_loss(z, zp)` | Batch-normalized training statistic |
| Paired codes and resampled factor | `pairs(z, zp, changed)` | Estimated energies, assignment, limits |
| All latent codes on a uniform product grid | `grid(z)` | Exact finite-law errors and bounds |
| Shuffled table of levels and codes | `grid_from_rows(s, z, object_ids=ids)` | Same calculation after checking completeness |
| Independent objects at identical physical states | `alignment_energy(z, zp)` | Estimated cross-object alignment energy I |
| Factor values and codes | `spearman(s, z)` | Signed correlation matrix and absolute matched MCC |
| Paired codes with known assignment | `change_accuracy(z, zp, changed)` | Fraction of correct dominant indices |
| Latent codes | `correlation_condition(z)` | Condition number of the latent correlation matrix |
| Sampled physical derivatives | `jacobian(J)` | Leakage, singular values, conditioning and differential loss |

All indices are zero-based. For d factors, matrices have factor rows and
latent columns. A permutation p maps factor i to output p[i]. Tied optimal
assignments can differ while attaining identical costs. Use only the d
physical outputs in square diagnostics. Inputs must be finite. Calculations
use float64. PyTorch users can pass `tensor.detach().cpu().numpy()`. These are
evaluation routines and do not propagate training gradients.

## 1 · Sampled interventions

```python
rng = np.random.default_rng(42)
s = rng.random((3000, 3))
i = rng.integers(3, size=len(s))
sp = s.copy()
sp[np.arange(len(s)), i] = rng.random(len(s))
def h(s):
    a, b, c = s.T
    return np.column_stack([b, -c, a + 0.2*b])

z, zp = h(s), h(sp)
p = qi.pairs(z, zp, i)
print(p.assignment)                 # [2 0 1]
print(p.A, p.epsilon_by_factor, p.counts)
print(p.summary())
print(p.B([0, 1, 2]), p.bounds([0, 1, 2]))
```

Each row is a resampling of **one** factor with other factors and object held
fixed. Each factor has equal total weight even for unequal counts. Every factor
must occur. A[i,j] is the mean squared change in output j for factor i.
epsilon averages the sum of squares left after removing one largest change.
B_star is the minimum mean loss of dominant energy when imposing a shared
bijection. It uses evaluation labels. The Hungarian assignment solves a
minimum cost problem equivalent to maximizing the selected energy.

For independent factors with independent resampling, Theorem 1 places the
population error between d(epsilon+B_star)/(2(d-1)) and d(epsilon+B_star)/2.
For d=2 they agree. With same-object pairs the target is conditional error.
Sample estimates of these endpoints are **not confidence intervals**.
If labels are missing, use `qi.q_squared(zp-z).mean()` for an ordinary sample
mean under uniformly chosen factors. B_star cannot generally be obtained
from unlabeled changes alone.

- For uniform discrete levels forced to change, supply e.g.
  `distinct_levels=[6, 10, 32, 32]`. This multiplies each factor's energies
  by 1−1/n_i. Omit it for unconditional resampling. It cannot undo split bias.
- Use a positive fixed calibration SD vector via `scale=...`. The same scale
  must be used for all endpoints and objects. Raw coordinates are the default.
- `sparse_loss(z, zp, k=1, tau=1e-6)` pools batch variances with ddof=0
  and averages the d−k smallest standardized squared changes. The paper's
  epsilon relation uses k=1 and fixed normalization. Batch variances fluctuate.

## 2 · Grids and objects

```python
s = np.indices((2, 3)).reshape(2, -1).T
z = np.column_stack([s[:, 1], -s[:, 0]])
r = qi.grid_from_rows(s, z, standardize=True)
print(r.E_star, r.bound_ok)
g = z.reshape(2, 3, 2)
objects = np.stack([g + [1, 0], g - [1, 0]])
r = qi.grid(objects, objects=True)
print(r.at(r.assignment_C))   # C, G, H and fixed-assignment global limits
print(r.gap, r.gap_bounds, r.I)
```

Supply shape (n1,...,nd,d) or (objects,n1,...,nd,d) with `objects=True`.
For the PDE experiment the latter is (10,4,4,4,4,4). For restricted dSprites
use (6,10,32,32,4) in factor order. Complete numeric level tables can be
shuffled. The table interface checks observed combinations, but cannot infer
whole levels absent from every row. Arbitrary continuous samples do not form
a grid. Cells, levels and objects are uniform and states align across objects.
All resampling draws, including unchanged values, enter the denominator.
The implementation streams level comparisons instead of forming all pairs
of states. Work grows with grid size times the sum of level counts times d.

`standardize=True` uses pooled population SDs floored at 1e-10 as in
the supplement. The default is raw units. `r.scale` records the divisor.
To match the supplement's gridcheck use both `objects=True` and
`standardize=True`. Its E_cond, E_global and shape_error_gap correspond to
`C_star`, `G_star` and `gap`.

- C[i,j] averages variance of output j given factor i and object.
  H[i,j] measures variation of that conditional mean across objects at fixed i.
  G=C+H. Errors sum over coordinates, without dividing by d.
- `assignment`, `assignment_C` and `assignment_G` optimize B, C and G
  separately. `E_star` denotes the shared one-function-per-factor error G_star.
  With one object C_star = G_star = E_star.
- `lower` and `upper` bound **C_star**. The optimized gap G_star−C_star
  lies between H evaluated at the global and conditional optimizers.
  G_star ≤ upper + I. `bound_ok` checks those arithmetic inequalities.
  Passing does not establish invertibility. Even a constant code has zero error.

## 3 · Held-out evaluation and Jacobians

```python
# Using the s, z, zp, i from section 1, split calibration and evaluation rows.
fit = qi.spearman(s[:1000], z[:1000])
test = qi.spearman(s[1000:], z[1000:], assignment=fit.assignment)
print(test.mcc, test.per_factor)
print(qi.change_accuracy(z[1000:], zp[1000:], i[1000:],
                         assignment=fit.assignment, scale=z[:1000].std(0)))
```

Use ordered factors for Spearman. Ties get average ranks. Constant latent
columns score zero and constant factors are rejected. A constant or numerically
singular correlation matrix yields infinite conditioning. Change accuracy
uses identity assignment by default and first-index tie breaking.

```python
# N=1, d=2, one nuisance output. J[n,i,j] = derivative of h_j w.r.t. s_i.
J = np.array([[[2., 0., 3.], [1., 2., 0.]]])
j = qi.jacobian(J, margin=0.2)
print(j.leakage, j.nuisance_leakage, j.poincare_rhs)
print(j.p05_sigma_min, j.p95_kappa, j.conditioning_loss)
```

Use (N,d,d+k) as in the supplement. Transpose conventional output-by-input
Jacobians with `J.swapaxes(-1, -2)`. To analyze the PDE response tensor,
pass raw J and `scale=sc` of length 12 or omit scale for pre-scaled J. For a
single assignment use identity (default) or pass a permutation. Use
`assignment="optimal"` to minimize mean physical off-axis energy.
The leakage ratio includes nuisance responses. Its nuisance contribution
uses the same total denominator. Zero total energy gives undefined ratios
(NaN). Numerically singular physical blocks give infinite kappa. The sampled
margin loss is the average squared positive part of margin minus sigma_min.
The differential loss averages all off-axis squared entries and divides by 6.

Proposition 9 uses **absolute physical** off-axis energy divided by pi², here
estimated as `poincare_rhs`. It requires independent uniform unit-cube factors,
independence from object and square-integrable derivatives. For a global
comparison add H for the *same assignment and normalized map*. Sample
quantiles do not certify a uniform positive minimum singular value.

## 4 · Population formulas

```python
print(qi.threshold(d=4, m=1, L=1))  # approximately 6.485e-7
print(qi.geometric_bounds(0.001, d=4, m=0.5, L=0))
print(qi.hoeffding_upper(0.001, M=1., n=10000, eta=0.05))
```

Theorem 2 needs independent continuous uniform factors on the unit cube, a
C¹ extension, and certified uniform bounds m on the least singular value
from below and L on the Lipschitz constant of the full map's Jacobian from
above. Supply population epsilon or a valid upper bound. The test is strict.
Above or at threshold, the error and rank conclusions are unavailable.
`log_threshold` avoids underflow in high dimensions. Hoeffding requires a
fixed model and normalization, iid holdout pairs under the exact law, the
ordinary sample mean and a certified upper bound M on the Jacobian operator
norm. Do not substitute an empirical quantile or the reweighted pairs estimate.

## Verification and scope

From the source root after installation, run
`python -m unittest discover -s tests -v`. The tests check the paper's
threshold table, finite enumeration, inequality endpoints, separate
permutations, object shifts, calibration, singular cases and the supplement's
grid formulas on synthetic tensors. This package evaluates supplied codes
and derivatives. It does not train networks or claim to reproduce the
reported trained checkpoints. The software is available under the
[MIT License](../LICENSE).
