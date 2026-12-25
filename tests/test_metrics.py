import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import qident as qi


class TestPairs(unittest.TestCase):
    def test_q_ties_and_dynamic_range(self):
        x = np.array([[3., -3, 1], [1e14, 1., 2.]])
        before = x.copy()
        assert_allclose(qi.q_squared(x), [10., 5.])
        assert_array_equal(x, before)
        self.assertEqual(qi.q_squared([3, 4]), 9.)

    def test_unbalanced_factors(self):
        a = np.zeros((4, 2))
        r = qi.pairs(a, [[1, 1], [1, 1], [1, 1], [0, 2]], [0, 0, 0, 1])
        assert_array_equal(r.counts, [3, 1])
        self.assertEqual(r.epsilon, .5)
        self.assertEqual(r.B_star, 0.)
        self.assertEqual(r.B([1, 0]), 2.)

    def test_distinct_resampling(self):
        a = np.zeros((2, 2))
        r = qi.pairs(a, [[4, 1], [2, 3]], [0, 1], scale=[2., 1.],
                     distinct_levels=[2, 4])
        assert_allclose(r.A, [[2, .5], [.75, 6.75]])
        self.assertAlmostEqual(r.epsilon, .625)

    def test_alignment(self):
        self.assertEqual(qi.alignment_energy([[0, 0]], [[2, 3]]), 6.5)

    def test_training_loss(self):
        rng = np.random.default_rng(5)
        a, b = rng.normal(size=(2, 50, 3))
        var = np.concatenate([a, b]).var(0)
        dsq = (a-b)**2/(var+1e-6)
        self.assertAlmostEqual(qi.sparse_loss(a, b), (dsq.sum(1)-dsq.max(1)).mean()/2)
        self.assertAlmostEqual(qi.sparse_loss(a, b, k=2), dsq.min(1).mean())

    def test_invalid_pairs(self):
        z = np.ones((2, 2))
        for changes in [[0, 0], [0, -1], [0., 1.], [0, 2], [0]]:
            with self.assertRaises(ValueError):
                qi.pairs(z, z, changes)
        for extra in [dict(scale=[1, 0]), dict(distinct_levels=[1, 2])]:
            with self.assertRaises(ValueError):
                qi.pairs(z, z, [0, 1], **extra)
        with self.assertRaises(ValueError):
            qi.pairs(z, z, [0, 1]).B([0, 0])
        with self.assertRaises(ValueError):
            qi.q_squared([2, np.nan])


class TestEvaluation(unittest.TestCase):
    def test_spearman_ties_calibration(self):
        s = np.indices((3, 4)).reshape(2, -1).T
        z = np.stack([-s[:, 1], s[:, 0]**2], axis=1)
        fit = qi.spearman(s, z)
        assert_array_equal(fit.assignment, [1, 0])
        self.assertAlmostEqual(fit.mcc, 1.)
        assert_allclose(fit.correlations, [[0, 1], [-1, 0]], atol=1e-12)
        self.assertAlmostEqual(qi.spearman(s, s, assignment=fit.assignment).mcc, 0.)
        self.assertAlmostEqual(qi.spearman(s, z*0).mcc, 0.)

    def test_change_accuracy(self):
        acc = qi.change_accuracy(np.zeros((2, 2)), [[2, 1], [5, 1]], [0, 1],
                                 scale=[3, 1], assignment=[1, 0])
        self.assertEqual(acc, 1.)

    def test_correlation(self):
        s = np.indices((3, 4)).reshape(2, -1).T
        self.assertAlmostEqual(qi.correlation_condition(s), 1.)
        self.assertTrue(np.isinf(qi.correlation_condition(s*0)))
        self.assertTrue(np.isinf(qi.correlation_condition(s[:, [1, 1]])))

    def test_physical_and_nuisance(self):
        J = np.array([[[2, 0, 3], [1, 2, 0]]])
        r = qi.jacobian(J, margin=2.)
        self.assertAlmostEqual(r.leakage, 10/18)
        self.assertAlmostEqual(r.nuisance_leakage, 9/18)
        self.assertAlmostEqual(r.poincare_rhs, 1/np.pi**2)
        self.assertAlmostEqual(r.differential_loss, 10/24)
        self.assertAlmostEqual(r.conditioning_loss, (2-r.sigma_min[0])**2)
        self.assertAlmostEqual(r.p95_kappa, np.linalg.cond(J[0, :, :2]))

    def test_pde_shape(self):
        J = np.random.default_rng(1).normal(size=(768, 4, 12))
        scale = np.linspace(.1, 1., 12)
        r = qi.jacobian(J, scale=scale)
        off = ~np.eye(4, 12, dtype=bool)
        en = ((J/scale)**2).mean(0)
        self.assertAlmostEqual(r.leakage, en[off].sum()/en.sum())
        self.assertAlmostEqual(r.differential_loss, en[off].mean()/6)
        self.assertAlmostEqual(r.p95_kappa, np.quantile(np.linalg.cond((J/scale)[:, :, :4]), .95))

    def test_optimal_assignment(self):
        j = np.array([[[0, 4], [2, 0]]])
        r = qi.jacobian(j, assignment="optimal", scale=[2, 4])
        self.assertEqual(r.leakage, 0.)
        self.assertEqual(r.p05_sigma_min, 1.)
        assert_array_equal(r.assignment, [1, 0])

    def test_collapse(self):
        r = qi.jacobian(np.zeros((2, 2, 2)), margin=.1)
        self.assertTrue(np.isinf(r.p95_kappa))
        self.assertTrue(np.isnan(r.leakage))
        self.assertAlmostEqual(r.conditioning_loss, .01)
        self.assertEqual(r.p05_sigma_min, 0.)


class TestTheory(unittest.TestCase):
    def test_table_1(self):
        assert_allclose([qi.threshold(d, 1, 1) for d in (2, 3, 4, 8)],
                        [4.345e-5, 4.995e-6, 6.485e-7, 3.493e-10], rtol=1.1e-4)

    def test_strict_boundary(self):
        r = qi.geometric_bounds(1/36, d=3, m=1, L=0)
        self.assertFalse(r.below_threshold)
        self.assertIsNone(r.spearman_lower)
        r = qi.geometric_bounds(.001, d=4, m=.5, L=0)
        self.assertTrue(r.below_threshold)
        self.assertAlmostEqual(r.error_upper, .002)
        self.assertAlmostEqual(r.spearman_lower, .952)

    def test_high_dimension(self):
        self.assertEqual(qi.threshold(500, 1, 1), 0.)
        self.assertTrue(np.isfinite(qi.log_threshold(500, 1, 1)))

    def test_hoeffding(self):
        self.assertAlmostEqual(qi.hoeffding_upper(.1, M=2, n=100),
                               .1+4*np.sqrt(np.log(20)/200))
        with self.assertRaises(ValueError):
            qi.hoeffding_upper(.1, M=2, n=100, eta=1)

    def test_invalid_threshold(self):
        for args in ((1, 1, 0), (3, 0, 0), (3, 1, -1), (2, np.nan, 1)):
            with self.assertRaises(ValueError):
                qi.threshold(*args)
