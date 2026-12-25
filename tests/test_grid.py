"""Independent finite-law calculations and regression against gridcheck."""
from itertools import permutations
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import qident as qi


class TestGrid(unittest.TestCase):
    def test_identity_and_signs(self):
        a, b, c = np.indices((3, 4, 5))
        r = qi.grid(np.stack([-b, c**2, 2*a], axis=-1))
        assert_array_equal(r.assignment, [2, 0, 1])
        assert_allclose([r.epsilon, r.B_star, r.E_star], 0.)
        self.assertTrue(r.bound_ok)

    def test_collision(self):
        a, b = np.indices((2, 2))
        z = np.stack([a+b, 0*a], axis=-1)
        r = qi.grid(z)
        self.assertEqual(r.epsilon, 0.)
        assert_allclose([r.B_star, r.E_star, r.lower, r.upper], .25)

    def test_sharp_upper(self):
        s = np.indices((3, 4, 2)).astype(float)
        z = s.copy()
        z[0] += .2*s[1]
        r = qi.grid(np.moveaxis(z, 0, -1))
        self.assertAlmostEqual(r.E_star, .2**2 * s[1].var())
        self.assertAlmostEqual(r.E_star, 1.5*r.epsilon)
        self.assertAlmostEqual(r.B_star, 0.)

    def test_sharp_lower(self):
        a, b, c = 2*np.indices((2, 2, 2))-1
        r = qi.grid(np.stack([a*b*c, 0*b, 0*c], -1))
        self.assertAlmostEqual(r.E_star, 1.)
        self.assertAlmostEqual(r.lower, r.E_star)

    def test_object_shift(self):
        g = np.indices((3, 4)).transpose(1, 2, 0)
        z = np.stack([g+[1, 2], g-[1, 2]])
        r = qi.grid(z, objects=True)
        assert_allclose([r.C_star, r.epsilon, r.B_star], 0.)
        assert_allclose([r.G_star, r.gap, r.I, *r.gap_bounds], 5.)
        self.assertTrue(r.bound_ok)
        self.assertGreater(qi.grid(z, objects=True, standardize=True).gap, 0.)

    def test_exact_enumeration_unequal_levels(self):
        # Three different permutations are optimal for A, C and G here.
        rng = np.random.default_rng(0)
        g = rng.normal(size=(3, 2, 3, 2, 3))
        r = qi.grid(g, objects=True)
        z, zp, changes = [], [], []
        for cell in np.ndindex(g.shape[:-1]):
            for i, levels in enumerate(g.shape[1:-1]):
                for level in range(levels):
                    other = list(cell)
                    other[i+1] = level
                    z.append(g[cell])
                    zp.append(g[tuple(other)])
                    changes.append(i)
        p = qi.pairs(z, zp, changes)
        for key in ('A', 'deficits', 'epsilon_by_factor', 'B_star'):
            assert_allclose(getattr(p, key), getattr(r, key))
        perms = list(permutations(range(3)))
        self.assertEqual(len({tuple(r.assignment), tuple(r.assignment_C),
                              tuple(r.assignment_G)}), 3)
        for perm in perms:
            fixed = r.at(perm)
            global_error, conditional = 0., 0.
            for i, j in enumerate(perm):
                a = np.moveaxis(g[..., j], i+1, 0).reshape(g.shape[i+1], 3, -1)
                global_error += a.var((1, 2)).mean()
                conditional += a.var(2).mean()
            self.assertAlmostEqual(fixed['G'], global_error)
            self.assertAlmostEqual(fixed['C'], conditional)
            self.assertAlmostEqual(fixed['H'], global_error-conditional)
            self.assertLessEqual(fixed['global_lower'], global_error+1e-12)
            self.assertLessEqual(global_error, fixed['global_upper']+1e-12)
            off = r.A.copy()
            off[np.arange(3), perm] = 0.
            self.assertAlmostEqual(r.epsilon+r.B(perm), off.sum()/3)
        self.assertAlmostEqual(r.G_star, min(r.at(p)['G'] for p in perms))
        self.assertAlmostEqual(r.C_star, min(r.at(p)['C'] for p in perms))
        self.assertTrue(r.bound_ok)

    def test_pde_supplement_gridcheck(self):
        # Evaluate a 10-object, 4-factor synthetic tensor with the independent
        # variance and maximum formulas from the supplement's gridcheck.
        d = 4
        z = np.random.default_rng(42).normal(size=(10, 4, 4, 4, 4, d))
        r = qi.grid(z, objects=True, standardize=True)
        f = z.reshape(-1, d)
        g = (z-f.mean(0))/f.std(0)
        A, C, G = np.zeros((3, d, d))
        mx = np.zeros(d)
        pv = g.reshape(10, -1, d).var(1)
        for i in range(d):
            q = np.moveaxis(g, i+1, 1).reshape(10, 4, -1, d)
            A[i] = 2*q.var(1).mean((0, 1))
            u = q.mean(2)
            C[i] = (pv-u.var(1)).mean(0)
            G[i] = g.reshape(-1, d).var(0)-u.mean(0).var(0)
            mx[i] = np.mean([((q-q[:, t:t+1])**2).max(-1).mean() for t in range(4)])
        assert_allclose([r.A, r.C, r.G], [A, C, G], atol=1e-12)
        self.assertAlmostEqual(r.epsilon, (A.sum()-mx.sum())/d)
        best = max(A[np.arange(d), p].sum() for p in permutations(range(d)))
        self.assertAlmostEqual(r.B_star, (mx.sum()-best)/d)
        self.assertTrue(r.bound_ok)

    def test_rows_shuffled(self):
        g = np.random.default_rng(42).normal(size=(2, 2, 3, 2))
        rows = np.indices(g.shape[:-1]).reshape(3, -1).T[::-1]
        ids = np.where(rows[:, 0], 'cube', 'star')
        r = qi.grid_from_rows(rows[:, 1:], g.reshape(-1, 2)[::-1], object_ids=ids)
        ref = qi.grid(g, objects=True)
        assert_allclose(r.A, ref.A)
        assert_allclose(r.H, ref.H)

    def test_reject_incomplete_and_duplicate(self):
        s = np.array([[0, 0], [0, 1], [1, 0], [1, 0]])
        for x in [s, s[:-1]]:
            with self.assertRaises(ValueError):
                qi.grid_from_rows(x, x)
        with self.assertRaises(ValueError):
            qi.grid(np.zeros((3, 3, 4)))

    def test_random_grid_invariants(self):
        rng = np.random.default_rng(42)
        for d in range(2, 6):
            for _ in range(6):
                g = rng.normal(size=(3, *rng.integers(2, 5, size=d), d))
                r = qi.grid(g, objects=True)
                self.assertTrue(r.bound_ok)
                if d == 2:
                    self.assertAlmostEqual(r.C_star, r.epsilon+r.B_star)
