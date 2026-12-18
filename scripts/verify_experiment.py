#!/usr/bin/env python3
"""Verify saved experiment results using independent library calculations."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from modeling import METRICS, MODEL_NAMES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/experiment"
MODELS = ROOT / "models/experiment"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_metrics(y, p):
    p = np.asarray(p, dtype=float)
    z = logit(p)
    citl = brentq(lambda a: (expit(z+a)-y).sum(), -20, 20, xtol=1e-12)
    fit = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-11, max_iter=100).fit(z[:, None], y)
    return np.array([roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p),
                     citl, fit.coef_[0, 0]])


def main():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    manifest = json.loads((RESULTS / "experiment_manifest.json").read_text())
    for path, digest in manifest["outputs"].items():
        assert sha(ROOT / path) == digest, path
    for name, digest in manifest["scripts"].items():
        assert sha(ROOT / "scripts" / name) == digest, name
    for key, path in [("analysis_sha256", "derived/analysis_features_24h.csv.gz"),
                      ("split_sha256", "derived/patient_split.csv"), ("config_sha256", "analysis_config.json")]:
        assert sha(ROOT / path) == manifest["inputs"][key]
    features = config["numeric_predictors"] + [config["binary_predictor"]]
    raw = pd.read_csv(ROOT / "derived/analysis_features_24h.csv.gz")
    split = pd.read_csv(ROOT / "derived/patient_split.csv")
    joined = raw.merge(split, on=["subject_id", "stay_id"], validate="one_to_one")
    dev = joined.loc[joined.split.eq("development")].reset_index(drop=True)
    test = joined.loc[joined.split.eq("test")].reset_index(drop=True)
    p = pd.read_csv(RESULTS / "test_predictions.csv.gz", dtype={"xgboost": np.float32})
    assert p.subject_id.is_unique and set(p.subject_id).isdisjoint(dev.subject_id)
    np.testing.assert_array_equal(p.subject_id, test.subject_id)
    np.testing.assert_array_equal(p[config["target"]], test[config["target"]])
    y = p[config["target"]].to_numpy()
    performance = pd.read_csv(RESULTS / "test_performance.csv")
    bootstrap = np.load(RESULTS / "bootstrap_draws.npz")
    assert str(bootstrap["predictions_sha256"]) == sha(RESULTS / "test_predictions.csv.gz")
    draws = bootstrap["draws"]
    assert draws.shape == (2000, 3, 5) and np.isfinite(draws).all()
    np.testing.assert_array_equal(bootstrap["models"], MODEL_NAMES)
    np.testing.assert_array_equal(bootstrap["metrics"], METRICS)
    for m, name in enumerate(MODEL_NAMES):
        model = joblib.load(MODELS / f"{name}.joblib")
        prep = model["preprocess"]
        np.testing.assert_allclose(prep.medians_, np.nanmedian(dev[config["numeric_predictors"]], axis=0), atol=1e-12)
        if name == "spline_logistic":
            np.testing.assert_allclose(prep.knots_, np.nanquantile(dev[config["numeric_predictors"]], [.1, .5, .9], axis=0).T)
        if name != "xgboost":
            np.testing.assert_allclose(model["scale"].mean_, prep.transform(dev[features]).mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(model.predict_proba(test[features])[:, 1], p[name], rtol=1e-12, atol=1e-14)
        data = performance.loc[performance.model.eq(name)].set_index("metric").loc[list(METRICS)]
        np.testing.assert_allclose(data.estimate, independent_metrics(y, p[name].to_numpy()), rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(data[["ci_lower", "ci_upper"]].to_numpy().T,
                                   np.quantile(draws[:, m], [.025, .975], axis=0), atol=1e-12)
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    for b in range(5):
        idx = rng.integers(len(y), size=len(y))
        for m, name in enumerate(MODEL_NAMES):
            np.testing.assert_allclose(draws[b, m], independent_metrics(y[idx], p[name].to_numpy()[idx]),
                                       rtol=1e-8, atol=1e-8)
    differences = pd.read_csv(RESULTS / "paired_model_differences.csv")
    for a, b in [(2, 1), (1, 0), (2, 0)]:
        data = differences.loc[differences.comparison.eq(f"{MODEL_NAMES[a]} minus {MODEL_NAMES[b]}")]
        data = data.set_index("metric").loc[list(METRICS)]
        np.testing.assert_allclose(data[["ci_lower", "ci_upper"]].to_numpy().T,
                                   np.quantile(draws[:, a]-draws[:, b], [.025, .975], axis=0), atol=1e-12)
    cv = pd.read_csv(RESULTS / "development_cv_results.csv")
    assert len(cv) == 40 and cv.groupby("candidate").fold.nunique().eq(5).all()
    assert cv.log_loss.gt(0).all()
    best = cv.groupby("candidate").log_loss.mean().idxmin()
    selected = json.loads((RESULTS / "selected_xgboost_parameters.json").read_text())["parameters"]
    assert json.loads(cv.loc[cv.candidate.eq(best), "parameters"].iloc[0]) == selected
    convergence = pd.read_csv(RESULTS / "regression_convergence.csv")
    assert convergence.max_abs_mean_likelihood_score.lt(1e-7).all()
    bins = pd.read_csv(RESULTS / "calibration_bins.csv")
    assert bins.groupby("model").n.sum().eq(len(y)).all()
    assert bins.groupby("model").deaths.sum().eq(y.sum()).all()
    shap = np.load(RESULTS / "development_shap.npz")
    np.testing.assert_array_equal(shap["subject_id"], dev.subject_id)
    shap_expected = np.abs(shap["contributions"][:, :-1]).mean(axis=0)
    shap_saved = pd.read_csv(RESULTS / "shap_importance.csv").set_index("feature").loc[features]
    np.testing.assert_allclose(shap_expected, shap_saved.mean_absolute_shap_log_odds, rtol=1e-7)
    print("PASS: frozen data, split, model, script and result fingerprints.")
    print("PASS: development-only imputation, scaling and spline knots; saved-model predictions reproduced.")
    print("PASS: all five metrics match independent sklearn/scipy calculations for all three models.")
    print("PASS: bootstrap resampling verified, including pairing and every reported percentile interval.")
    print("PASS: 40-fit parameter selection, regression convergence, calibration bins and SHAP aggregation.")


if __name__ == "__main__":
    main()
