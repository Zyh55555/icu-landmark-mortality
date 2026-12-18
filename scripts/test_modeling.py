"""Numerical checks against independent library implementations; no real test data."""
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from modeling import FixedPredictionMetrics, LandmarkPreprocessor, calibration_fit, rcs_basis


class ModelingTests(unittest.TestCase):
    def test_rcs_is_natural_cubic_spline_including_linear_tails(self):
        knots = np.array([1., 3., 7.])
        independent = CubicSpline(knots, rcs_basis(knots, knots), bc_type="natural")
        x = np.linspace(1, 7, 200)
        np.testing.assert_allclose(rcs_basis(x, knots), independent(x), atol=1e-12)
        for region in [np.arange(-10., 1.), np.arange(8., 100.)]:
            np.testing.assert_allclose(np.diff(rcs_basis(region, knots), n=2), 0, atol=1e-12)

    def test_bootstrap_metrics_handle_ties_and_zero_weight_groups(self):
        rng = np.random.default_rng(17)
        y = rng.binomial(1, .3, 600)
        p = np.round(expit(rng.normal(-1, 1, 600)), 2)
        metric = FixedPredictionMetrics(y, p)
        for _ in range(6):
            idx = rng.integers(len(y), size=len(y))
            weights = np.bincount(idx, minlength=len(y))
            got = metric.evaluate(weights)
            expected = [roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx]),
                        brier_score_loss(y[idx], p[idx])]
            np.testing.assert_allclose(got[:3], expected, atol=1e-12)
            np.testing.assert_allclose(got[3:], calibration_fit(y[idx], logit(p[idx])), atol=1e-9)

    def test_calibration_mles_match_independent_solvers(self):
        rng = np.random.default_rng(91)
        z = rng.normal(-1.4, 1.2, 4000)
        y = rng.binomial(1, expit(.3+.75*z))
        citl, slope = calibration_fit(y, z)
        intercept = brentq(lambda a: (expit(z+a)-y).sum(), -10, 10, xtol=1e-12)
        fit = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-11).fit(z[:, None], y)
        self.assertAlmostEqual(citl, intercept, places=9)
        self.assertAlmostEqual(slope, fit.coef_[0, 0], places=8)

    def test_validation_extremes_do_not_change_preprocessor(self):
        train = pd.DataFrame({"a": [1., 2., 3., 4., np.nan], "sex_male": [0, 1, 0, 1, 0]})
        transform = LandmarkPreprocessor(["a"], spline=True).fit(train)
        before = transform.knots_.copy()
        validation = pd.DataFrame({"a": [1e8, np.nan], "sex_male": [1, 0]})
        out = transform.transform(validation)
        np.testing.assert_array_equal(transform.knots_, before)
        self.assertEqual(out[1, 0], 2.5)
        self.assertTrue(np.isfinite(out).all())


if __name__ == "__main__":
    warnings.simplefilter("error", RuntimeWarning)
    unittest.main()
