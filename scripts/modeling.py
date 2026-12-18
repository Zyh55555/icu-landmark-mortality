"""Reusable transformations and metrics for the fixed BIS560 experiment."""
import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_NAMES = ("linear_logistic", "spline_logistic", "xgboost")
METRICS = ("auroc", "auprc_average_precision", "brier", "calibration_in_the_large", "calibration_slope")


def rcs_basis(x, knots):
    """One nonlinear term for a three-knot restricted cubic spline.

    Truncated-power basis, normalized by squared outer-knot distance.
    Evaluate the upper linear tail directly to avoid cancellation at extremes.
    """
    k1, k2, k3 = np.asarray(knots, dtype=float)
    if not k1 < k2 < k3:
        raise ValueError(f"Three distinct ordered knots required: {knots}")
    z = np.minimum(np.asarray(x, dtype=float), k3)
    ratio = (k3 - k1) / (k3 - k2)
    h = (np.maximum(z - k1, 0)**3 - ratio * np.maximum(z - k2, 0)**3) / (k3 - k1)**2
    slope = 3 * ((k3-k1)**2 - ratio * (k3-k2)**2) / (k3-k1)**2
    return h + slope * np.maximum(np.asarray(x) - k3, 0)


class LandmarkPreprocessor(TransformerMixin, BaseEstimator):
    """Fit medians and optional spline knots only on supplied training rows."""
    def __init__(self, numeric, binary="sex_male", spline=False, knot_quantiles=(.1, .5, .9)):
        self.numeric = numeric
        self.binary = binary
        self.spline = spline
        self.knot_quantiles = knot_quantiles

    def fit(self, X, y=None):
        a = X[list(self.numeric)].to_numpy(dtype=float)
        self.medians_ = np.nanmedian(a, axis=0)
        if not np.isfinite(self.medians_).all():
            raise ValueError("An entirely missing training predictor cannot be imputed")
        self.knots_ = np.nanquantile(a, self.knot_quantiles, axis=0).T if self.spline else None
        if self.spline and not (np.diff(self.knots_, axis=1) > 0).all():
            raise ValueError("Duplicate training knots: require review before evaluation")
        self.feature_names_ = []
        for name in self.numeric:
            self.feature_names_.append(name)
            if self.spline:
                self.feature_names_.append(name + "__rcs")
        self.feature_names_.append(self.binary)
        return self

    def transform(self, X):
        a = X[list(self.numeric)].to_numpy(dtype=float)
        a = np.where(np.isnan(a), self.medians_, a)
        cols = []
        for j in range(len(self.numeric)):
            cols.append(a[:, j])
            if self.spline:
                cols.append(rcs_basis(a[:, j], self.knots_[j]))
        cols.append(X[self.binary].to_numpy(dtype=float))
        result = np.column_stack(cols)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite transformed predictors")
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)


def calibration_fit(y, z, weights=None):
    """Offset-intercept and free-intercept/slope Bernoulli MLEs via Newton steps.

    Frequency weights represent an ordinary resample exactly. These are diagnostic
    fits only; the predictions used by every performance metric stay unchanged.
    """
    y, z = np.asarray(y, float), np.asarray(z, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    intercept = 0.0
    for _ in range(60):
        p = expit(z + intercept)
        g = np.sum(w * (p-y))
        h = np.sum(w*p*(1-p))
        if h < 1e-15:
            raise ArithmeticError("Degenerate calibration intercept")
        step = np.clip(g/h, -5, 5)
        intercept -= step
        if abs(g) < 1e-11:
            break
    else:
        raise ArithmeticError("Calibration intercept did not converge")
    theta = np.array([intercept, 1.0])
    for _ in range(60):
        eta = theta[0] + theta[1]*z
        p = expit(eta)
        r = w * (p-y)
        g = np.array([np.sum(r), np.sum(r*z)])
        v = w*p*(1-p)
        h = np.array([[np.sum(v), np.sum(v*z)], [np.sum(v*z), np.sum(v*z*z)]])
        if np.max(np.abs(g)) < 1e-10:
            break
        step = np.linalg.solve(h, g)
        current = np.sum(w * (np.logaddexp(0, eta) - y*eta))
        rate = 1.0
        for _ in range(30):
            candidate = theta-rate*step
            e = candidate[0]+candidate[1]*z
            loss = np.sum(w*(np.logaddexp(0, e)-y*e))
            if loss <= current + 1e-14:
                theta = candidate
                break
            rate *= .5
        else:
            raise ArithmeticError("Calibration line search failed")
    else:
        raise ArithmeticError("Calibration slope did not converge")
    return float(intercept), float(theta[1])


class FixedPredictionMetrics:
    """Cache tied score groups for exact, frequency-weighted bootstrap metrics."""
    def __init__(self, y, p):
        self.y = np.asarray(y, float)
        self.p = np.asarray(p, float)
        if not ((self.p > 0) & (self.p < 1)).all():
            raise ValueError("Finite open-interval probabilities required")
        self.z = logit(self.p)
        self.order = np.argsort(-self.p, kind="stable")
        s = self.p[self.order]
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1])+1]
        self.err = (self.p-self.y)**2

    def evaluate(self, weights=None):
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, float)
        pos = np.add.reduceat((w*self.y)[self.order], self.starts)
        neg = np.add.reduceat((w*(1-self.y))[self.order], self.starts)
        cp, cn = np.cumsum(pos), np.cumsum(neg)
        positives, negatives = cp[-1], cn[-1]
        if min(positives, negatives) <= 0:
            raise ArithmeticError("Resample contains only one outcome class")
        auc = np.sum(neg*(cp-.5*pos)) / (positives*negatives)
        precision = np.divide(cp, cp+cn, out=np.zeros_like(cp), where=(cp+cn)>0)
        ap = np.sum(pos*precision) / positives
        brier = np.sum(w*self.err) / w.sum()
        citl, slope = calibration_fit(self.y, self.z, w)
        return np.array([auc, ap, brier, citl, slope])
