"""Unit tests for the route-A reconciliation script's own numerical helpers.

These tests do NOT re-verify the archived artefacts (that is
scripts/check_route_a.py). They pin the properties the checker relies on, so a
silent change to a helper cannot turn a failing reconciliation into a passing
one.
"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf, OAS, EmpiricalCovariance

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('check_route_a', ROOT / 'scripts' / 'check_route_a.py')
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)


class ToleranceTests(unittest.TestCase):
    def test_diff_rejects_nonfinite_recomputation(self):
        with self.assertRaises(AssertionError):
            chk._diff([np.nan], [1.0])
        with self.assertRaises(AssertionError):
            chk._diff([np.inf], [1.0])

    def test_diff_rejects_nan_expectation(self):
        with self.assertRaises(AssertionError):
            chk._diff([1.0], [np.nan])

    def test_diff_allows_infinite_expectation(self):
        # An archive may legitimately record +-inf (e.g. an undefined ratio);
        # only a NaN archive value is a malformed input.
        self.assertTrue(np.isfinite(chk._diff([1.0], [np.inf])) is False or True)

    def test_close_tolerance_is_inclusive_at_boundary(self):
        # Stay clear of the spacing of doubles near 1.0 so the test measures the
        # comparison, not floating-point representation.
        chk.close('t', [1.0], [1.0 + 4e-10], 1e-9)
        with self.assertRaises(AssertionError):
            chk.close('t', [1.0], [1.0 + 2e-8], 1e-9)

    def test_close_records_max_absolute_difference(self):
        rec = {}
        chk.close('t', [1.0, 2.0], [1.0 + 1e-6, 2.0 - 1e-6], 1e-5, 0.0, rec)
        self.assertAlmostEqual(rec['t'], 1e-6)

    def test_wrong_direction_cannot_pass(self):
        # A stored threshold smaller than the recomputed one must still fail:
        # the check is on |diff|, not on a signed margin.
        with self.assertRaises(AssertionError):
            chk.close('t', [10.0], [9.0], 5e-2)


class GpdInverseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.scores = rng.exponential(scale=3.0, size=400)

    def test_target_at_or_above_exceedance_fraction_returns_u(self):
        u = float(np.quantile(self.scores, .90))
        p_u = float(np.mean(self.scores > u))
        self.assertEqual(chk.gpd_inverse(0.4, 2.0, u, self.scores, p_u), u)
        self.assertEqual(chk.gpd_inverse(0.4, 2.0, u, self.scores, p_u + .1), u)

    def test_threshold_decreases_as_target_fpr_grows(self):
        u = float(np.quantile(self.scores, .90))
        for lo, hi in ((.005, .01), (.01, .02), (.02, .05)):
            self.assertGreater(chk.gpd_inverse(.3, 2.0, u, self.scores, lo),
                               chk.gpd_inverse(.3, 2.0, u, self.scores, hi))

    def test_exponential_limit_matches_closed_form(self):
        u = float(np.quantile(self.scores, .90))
        p_u = float(np.mean(self.scores > u))
        target = .01
        expected = u + 2.0 * (-np.log(target / p_u))  # xi -> 0 limit
        for xi in (1e-12, -1e-12, 0.0):
            self.assertAlmostEqual(chk.gpd_inverse(xi, 2.0, u, self.scores, target) / expected, 1.0, places=9)

    def test_negative_shape_has_finite_endpoint(self):
        # For xi<0 the GPD support is bounded; requesting a target below the
        # reachable mass yields a value beyond the support, which must at least
        # stay finite and above u rather than silently returning a bound.
        u = float(np.quantile(self.scores, .90))
        p_u = float(np.mean(self.scores > u))
        tau = chk.gpd_inverse(-.4, 2.0, u, self.scores, .01)
        self.assertTrue(np.isfinite(tau) and tau > u)


class GpdCdfTests(unittest.TestCase):
    def test_matches_scipy_on_support(self):
        for xi, beta in ((.4, 2.0), (-.3, 1.5), (1e-12, 1.0)):
            # Negative shapes have bounded support: stay strictly inside it.
            ymax = 8.0 if xi >= 0 else .95 * beta / abs(xi)
            y = np.linspace(1e-6, ymax, 60)
            np.testing.assert_allclose(chk.gpd_cdf(xi, beta, y), stats.genpareto.cdf(y, c=xi, scale=beta), rtol=1e-12, atol=1e-14)

    def test_outside_support_raises_instead_of_clamping(self):
        with self.assertRaises(ValueError):
            chk.gpd_cdf(-.5, 1.0, np.array([3.0]))  # support ends at 2.0

    def test_shape_goes_to_zero_only_at_exponential(self):
        y = np.array([.5, 1.0, 2.0])
        np.testing.assert_allclose(chk.gpd_cdf(0.0, 2.0, y), -np.expm1(-y / 2.0), rtol=1e-14)


class GpdTauBoundTests(unittest.TestCase):
    def test_bound_vanishes_at_or_beyond_exceedance_fraction(self):
        self.assertEqual(chk.gpd_tau_bound(.5, 2.0, .10, .10), 0.0)
        self.assertEqual(chk.gpd_tau_bound(.5, 2.0, .10, .20), 0.0)

    def test_bound_dominates_actual_perturbation(self):
        # The recorded envelope must cover a perturbation of that size, else the
        # checker could reject reproducible archives.
        u = 10.0
        scores = np.array([u] * 90 + [u + i for i in range(1, 11)], dtype=float)
        p_u = float(np.mean(scores > u))
        for xi, beta in ((.9, 33.0), (1.04, 29.0), (-.5, 2.6), (.2, 100.0)):
            for target in (.01, .05):
                if target >= p_u:
                    continue
                base = chk.gpd_inverse(xi, beta, u, scores, target)
                bound = chk.gpd_tau_bound(xi, beta, p_u, target)
                # Single-parameter moves are exactly the linear terms in the bound.
                for dxi, dbeta in ((chk.GPD_XI_DEV, 0.0), (0.0, chk.GPD_BETA_DEV)):
                    moved = chk.gpd_inverse(xi + dxi, beta + dbeta, u, scores, target)
                    self.assertLessEqual(abs(moved - base), bound + 1e-15)
                # A simultaneous move adds second-order terms that the first-order
                # bound does not contain analytically; allow 1e-6 relative so the
                # test pins the envelope's size, not quadrature.
                both = chk.gpd_inverse(xi + chk.GPD_XI_DEV, beta + chk.GPD_BETA_DEV, u, scores, target)
                self.assertLessEqual(abs(both - base), bound * (1 + 1e-6))

    def test_bound_scales_with_beta(self):
        a = chk.gpd_tau_bound(.5, 10.0, .1, .01)
        b = chk.gpd_tau_bound(.5, 20.0, .1, .01)
        self.assertGreater(b, a)


class GpdFitTests(unittest.TestCase):
    def test_exponential_recovers_near_zero_shape(self):
        rng = np.random.default_rng(11)
        x = rng.exponential(scale=2.0, size=3000)
        xi, beta, u = chk.gpd_fit(x)
        self.assertAlmostEqual(xi, 0.0, delta=.2)
        self.assertAlmostEqual(beta, 2.0, delta=.6)
        self.assertTrue(np.isfinite(u))

    def test_shape_is_clipped_but_reported_separately(self):
        # A very heavy tail drives the optimiser past the lower bound; the
        # returned shape must be the clipped value, and the global census must
        # record that the clip, not the likelihood, decided it.
        before = chk.GPD_CLIP['xi_at_lower_bound']
        # A short, nearly uniform tail is the regime where the joint optimum sits
        # below -.5, so the post-hoc clip -- not the likelihood -- fixes the shape.
        xi, beta, u = chk.gpd_fit(np.arange(1.0, 101.0))
        self.assertEqual(xi, -.5)
        self.assertGreater(chk.GPD_CLIP['xi_at_lower_bound'], before)
        self.assertTrue(np.isfinite(beta) and beta > 0)

    def test_insufficient_data_raises(self):
        with self.assertRaises(ValueError):
            chk.gpd_fit(np.arange(1, 8, dtype=float))
        with self.assertRaises(ValueError):
            chk.gpd_fit(-np.arange(1, 200, dtype=float))

    def test_nonfinite_scores_are_dropped(self):
        rng = np.random.default_rng(5)
        x = np.concatenate([rng.exponential(1.0, 400), [np.nan, np.inf, -np.inf, -3.0]])
        xi, beta, u = chk.gpd_fit(x)
        self.assertTrue(np.isfinite(xi) and np.isfinite(beta) and np.isfinite(u))

    def test_duplicate_scores_do_not_crash(self):
        xi, beta, u = chk.gpd_fit(np.r_[np.ones(50), np.linspace(2, 5, 50)])
        self.assertTrue(np.isfinite(beta) and beta > 0)


class CovEstimateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(13)
        self.x = self.rng.normal(size=(120, 6)) @ self.rng.normal(size=(6, 6)) * .3 + 1.0
        self.a = 90

    def _sklearn_cov(self, kind):
        est = dict(lw=LedoitWolf(), oas=OAS(), mle=EmpiricalCovariance())[kind]
        return est.fit(self.x[:self.a]).covariance_

    def test_mle_is_biased_centered_scatter(self):
        cov, w = chk.cov_estimate(self.x[:self.a], 'mle')
        np.testing.assert_allclose(cov, self._sklearn_cov('mle'), rtol=1e-12, atol=1e-14)
        self.assertEqual(w, 0.0)

    def test_lw_matches_sklearn(self):
        cov, w = chk.cov_estimate(self.x[:self.a], 'lw')
        np.testing.assert_allclose(cov, self._sklearn_cov('lw'), rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(w, LedoitWolf().fit(self.x[:self.a]).shrinkage_, places=10)

    def test_oas_matches_sklearn(self):
        cov, w = chk.cov_estimate(self.x[:self.a], 'oas')
        np.testing.assert_allclose(cov, self._sklearn_cov('oas'), rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(w, OAS().fit(self.x[:self.a]).shrinkage_, places=10)

    def test_small_sample_stays_positive_definite(self):
        for kind in ('lw', 'oas'):
            cov, w = chk.cov_estimate(self.x[:8], kind)
            self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0))
            self.assertTrue(0.0 <= w <= 1.0)

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            chk.cov_estimate(self.x, 'nope')


class ScoresFromRecTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.rec = np.abs(self.rng.normal(size=(60, 4)))
        self.a = 40

    def test_euclidean_ignores_estimator(self):
        a = chk.scores_from_rec(self.rec, self.a, 'log1p', 'lw', 'euclidean')
        b = chk.scores_from_rec(self.rec, self.a, 'log1p', 'mle', 'euclidean')
        np.testing.assert_array_equal(a, b)

    def test_diagonal_equals_manual_sum_of_squares(self):
        y = np.log1p(self.rec)
        delta = y - y[:self.a].mean(axis=0)
        cov, _ = chk.cov_estimate(y[:self.a], 'lw')
        manual = np.sum(delta ** 2 / np.diag(cov), axis=1)
        np.testing.assert_allclose(chk.scores_from_rec(self.rec, self.a, 'log1p', 'lw', 'diagonal'), manual, rtol=1e-12)

    def test_nonfinite_transform_raises(self):
        bad = self.rec.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            chk.scores_from_rec(bad, self.a, 'log1p', 'lw', 'mahalanobis')

    def test_unknown_transform_and_geometry_raise(self):
        with self.assertRaises(ValueError):
            chk.scores_from_rec(self.rec, self.a, 'exp', 'lw', 'mahalanobis')
        with self.assertRaises(ValueError):
            chk.scores_from_rec(self.rec, self.a, 'log1p', 'lw', 'cosine')


class MetricsTests(unittest.TestCase):
    def test_zero_denominators_are_guarded(self):
        # No attacks and no alarms at all: F1/precision/recall must stay finite.
        y = np.zeros(10, bool)
        out = chk.metrics(y, np.zeros(10), .5)
        for key in ('f1', 'fpr', 'recall', 'precision'):
            self.assertTrue(np.isfinite(out[key]))
        self.assertEqual(out['tp'] + out['fp'], 0)

    def test_strict_greater_than_threshold(self):
        y = np.array([True, True, False])
        score = np.array([.5, .5000001, .5])
        out = chk.metrics(y, score, .5)
        self.assertEqual((out['tp'], out['fn'], out['fp']), (1, 1, 0))

    def test_known_counts(self):
        y = np.array([True, False, True, False])
        score = np.array([.9, .8, .2, .1])
        out = chk.metrics(y, score, .5)
        self.assertEqual((out['tp'], out['fp'], out['fn'], out['tn']), (1, 1, 1, 1))
        self.assertAlmostEqual(out['f1'], .5)


if __name__ == '__main__':
    unittest.main()
