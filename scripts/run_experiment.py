#!/usr/bin/env python3
"""Run the frozen development search and held-out experiment, with checkpoints."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "derived/.matplotlib"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib
import json
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from modeling import FixedPredictionMetrics, LandmarkPreprocessor, METRICS, MODEL_NAMES

RESULTS = ROOT / "results/experiment"
MODELS = ROOT / "models/experiment"
LABELS = {"linear_logistic": "Linear logistic", "spline_logistic": "Spline logistic", "xgboost": "XGBoost"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_xgb(parameters, seed):
    return xgb.XGBClassifier(**parameters, objective="binary:logistic", eval_metric="logloss",
                             tree_method="hist", n_jobs=4, random_state=seed, scale_pos_weight=1)


def load_inputs():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    previous = json.loads((ROOT / "results/analysis_manifest.json").read_text())
    fingerprint = {"analysis_sha256": sha(ROOT / "derived/analysis_features_24h.csv.gz"),
                   "split_sha256": sha(ROOT / "derived/patient_split.csv"),
                   "config_sha256": sha(ROOT / "analysis_config.json")}
    assert all(previous[k] == v for k, v in fingerprint.items()), "Frozen input fingerprint changed"
    frame = pd.read_csv(ROOT / "derived/analysis_features_24h.csv.gz")
    splits = pd.read_csv(ROOT / "derived/patient_split.csv")
    frame = frame.merge(splits, on=["subject_id", "stay_id"], validate="one_to_one")
    assert len(frame) == previous["n_patients"] and frame.subject_id.is_unique
    assert set(frame.split) == {"development", "test"}
    dev = frame.loc[frame.split.eq("development")].reset_index(drop=True)
    test = frame.loc[frame.split.eq("test")].reset_index(drop=True)
    assert set(dev.subject_id).isdisjoint(test.subject_id)
    assert test.cv_fold.isna().all()
    return config, dev, test, fingerprint


def train_models(config, dev, fingerprint):
    checkpoint = MODELS / "models_ready.json"
    if checkpoint.exists():
        meta = json.loads(checkpoint.read_text())
        assert meta["inputs"] == fingerprint, "Saved models use different inputs"
        assert meta["modeling_sha256"] == sha(ROOT / "scripts/modeling.py"), "Transformation implementation changed"
        for name in MODEL_NAMES:
            assert sha(MODELS / f"{name}.joblib") == meta["model_hashes"][name]
        print("Loading the three previously fixed models; no selection repeated.", flush=True)
        return {name: joblib.load(MODELS / f"{name}.joblib") for name in MODEL_NAMES}, meta
    assert not (RESULTS / "test_predictions.csv.gz").exists(), "Test predictions exist without model checkpoint"
    features = config["numeric_predictors"] + [config["binary_predictor"]]
    X, y = dev[features], dev[config["target"]].to_numpy()
    grid = list(ParameterGrid(config["xgboost_search"]))
    cv_rows = []
    started = time.perf_counter()
    for number, parameters in enumerate(grid, 1):
        for fold in range(1, config["development_cv"]["n_splits"]+1):
            train = dev.cv_fold.ne(fold).to_numpy()
            valid = ~train
            prep = LandmarkPreprocessor(config["numeric_predictors"], config["binary_predictor"])
            Xt = prep.fit_transform(X.loc[train])
            Xv = prep.transform(X.loc[valid])
            model = make_xgb(parameters, config["random_seed"] + fold)
            t = time.perf_counter()
            model.fit(Xt, y[train])
            loss = log_loss(y[valid], model.predict_proba(Xv)[:, 1], labels=[0, 1])
            cv_rows.append({"candidate": number, "fold": fold, "n_train": int(train.sum()),
                            "n_validation": int(valid.sum()), "log_loss": loss,
                            "seconds": time.perf_counter()-t, "parameters": json.dumps(parameters, sort_keys=True)})
            print(f"CV {number}/8 fold {fold}/5: log loss {loss:.6f}", flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RESULTS / "development_cv_results.csv", index=False)
    summary = cv.groupby(["candidate", "parameters"]).log_loss.agg(mean_log_loss="mean", sd_log_loss="std").reset_index()
    summary = summary.sort_values(["mean_log_loss", "candidate"])
    summary.to_csv(RESULTS / "development_cv_summary.csv", index=False)
    best = json.loads(summary.iloc[0].parameters)
    save_json(RESULTS / "selected_xgboost_parameters.json", {"parameters": best,
        "mean_cv_log_loss": float(summary.iloc[0].mean_log_loss), "selection": config["xgboost_selection"]})
    print(f"Selected parameters, before any test predictions: {best}", flush=True)
    models, convergence, knots, coefficients = {}, [], [], []
    for name in MODEL_NAMES:
        spline = name == "spline_logistic"
        prep = LandmarkPreprocessor(config["numeric_predictors"], config["binary_predictor"],
                                    spline=spline, knot_quantiles=tuple(config["spline_knot_quantiles"]))
        if name == "xgboost":
            model = Pipeline([("preprocess", prep), ("model", make_xgb(best, config["random_seed"]))])
        else:
            model = Pipeline([("preprocess", prep), ("scale", StandardScaler()),
                ("model", LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=100, tol=1e-9))])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(X, y)
        models[name] = model
        joblib.dump(model, MODELS / f"{name}.joblib")
        for j, feature in enumerate(config["numeric_predictors"]):
            row = {"model": name, "feature": feature, "training_median": float(prep.medians_[j])}
            if spline:
                row.update(dict(zip(["knot_10pct", "knot_50pct", "knot_90pct"], prep.knots_[j].tolist())))
            knots.append(row)
        if name != "xgboost":
            design = model[:-1].transform(X)
            prob = model.predict_proba(X)[:, 1]
            gradient = np.r_[np.mean(prob-y), design.T @ (prob-y) / len(y)]
            max_score = float(np.max(np.abs(gradient)))
            assert max_score < 1e-7, f"Likelihood score not converged: {name} {max_score}"
            convergence.append({"model": name, "iterations": int(model[-1].n_iter_[0]),
                                "max_abs_mean_likelihood_score": max_score,
                                "n_predictor_terms": design.shape[1], "regularization": "none (C=inf)"})
            names = ["intercept"] + list(prep.get_feature_names_out())
            values = np.r_[model[-1].intercept_, model[-1].coef_[0]]
            coefficients.extend({"model": name, "term": k, "coefficient": float(v),
                                 "scale": "standardized design basis, except intercept"} for k, v in zip(names, values))
        else:
            model[-1].save_model(MODELS / "xgboost.ubj")
        print(f"Final development fit complete: {name}", flush=True)
    pd.DataFrame(knots).to_csv(RESULTS / "training_preprocessing.csv", index=False)
    pd.DataFrame(convergence).to_csv(RESULTS / "regression_convergence.csv", index=False)
    pd.DataFrame(coefficients).to_csv(RESULTS / "regression_coefficients.csv", index=False)
    meta = {"inputs": fingerprint, "modeling_sha256": sha(ROOT / "scripts/modeling.py"),
            "training_script_sha256": sha(Path(__file__)), "selected_xgboost_parameters": best,
            "model_hashes": {k: sha(MODELS / f"{k}.joblib") for k in MODEL_NAMES},
            "development_n": len(dev), "development_deaths": int(y.sum()),
            "training_seconds": time.perf_counter()-started,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__,
                         "xgboost": xgb.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}}
    save_json(checkpoint, meta)
    return models, meta


def evaluate(config, test, models):
    path = RESULTS / "test_predictions.csv.gz"
    features = config["numeric_predictors"] + [config["binary_predictor"]]
    predictions = test[["subject_id", "stay_id", config["target"]]].copy()
    for name, model in models.items():
        predictions[name] = model.predict_proba(test[features])[:, 1]
    if path.exists():
        # XGBoost emits float32; read its shortest decimal CSV representation
        # at the same precision to recover the exact original probabilities.
        saved = pd.read_csv(path, dtype={"xgboost": np.float32})
        pd.testing.assert_frame_equal(saved[predictions.columns[:3]], predictions.iloc[:, :3])
        np.testing.assert_allclose(saved[list(MODEL_NAMES)], predictions[list(MODEL_NAMES)], rtol=1e-12, atol=1e-14)
    else:
        predictions.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    y = predictions[config["target"]].to_numpy()
    engines = [FixedPredictionMetrics(y, predictions[name]) for name in MODEL_NAMES]
    point = np.stack([engine.evaluate() for engine in engines])
    bootstrap_path = RESULTS / "bootstrap_draws.npz"
    if bootstrap_path.exists():
        saved = np.load(bootstrap_path)
        assert str(saved["predictions_sha256"]) == sha(path)
        draws = saved["draws"]
        assert draws.shape == (config["bootstrap"]["n_resamples"], len(MODEL_NAMES), len(METRICS))
        print("Using existing paired bootstrap draws for the unchanged fitted predictions.", flush=True)
    else:
        rng = np.random.default_rng(config["bootstrap"]["seed"])
        draws = np.empty((config["bootstrap"]["n_resamples"], len(MODEL_NAMES), len(METRICS)))
        for b in range(len(draws)):
            idx = rng.integers(len(y), size=len(y))
            weights = np.bincount(idx, minlength=len(y))
            for m, engine in enumerate(engines):
                draws[b, m] = engine.evaluate(weights)
            if (b+1) % 100 == 0:
                print(f"Paired patient bootstrap: {b+1}/{len(draws)}", flush=True)
        np.savez_compressed(bootstrap_path, draws=draws, models=np.array(MODEL_NAMES),
                            metrics=np.array(METRICS), predictions_sha256=sha(path))
    assert np.isfinite(draws).all()
    limits = np.quantile(draws, [.025, .975], axis=0)
    rows = [{"model": name, "metric": metric, "estimate": point[m, j],
             "ci_lower": limits[0, m, j], "ci_upper": limits[1, m, j],
             "n_test": len(y), "n_deaths": int(y.sum()), "bootstrap_resamples": len(draws)}
            for m, name in enumerate(MODEL_NAMES) for j, metric in enumerate(METRICS)]
    performance = pd.DataFrame(rows)
    performance.to_csv(RESULTS / "test_performance.csv", index=False)
    differences = []
    for a, b, role in [(2, 1, "primary"), (1, 0, "secondary"), (2, 0, "descriptive")]:
        delta = draws[:, a] - draws[:, b]
        ci = np.quantile(delta, [.025, .975], axis=0)
        for j, metric in enumerate(METRICS):
            differences.append({"comparison": f"{MODEL_NAMES[a]} minus {MODEL_NAMES[b]}",
                "comparison_role": role, "metric": metric, "difference": point[a, j]-point[b, j],
                "ci_lower": ci[0, j], "ci_upper": ci[1, j]})
    difference = pd.DataFrame(differences)
    difference.to_csv(RESULTS / "paired_model_differences.csv", index=False)
    return predictions, performance, difference


def table_one(config, dev, test):
    rows = []
    for split, frame in [("development", dev), ("test", test)]:
        for feature in config["numeric_predictors"]:
            v = frame[feature]
            rows.append({"split": split, "variable": feature, "n": len(v),
                         "n_observed": int(v.notna().sum()), "n_missing": int(v.isna().sum()),
                         "percent_missing": 100*v.isna().mean(), "median": v.median(),
                         "q1": v.quantile(.25), "q3": v.quantile(.75), "n_positive": np.nan,
                         "percent_positive": np.nan})
        for feature in [config["binary_predictor"], config["target"]]:
            v = frame[feature]
            rows.append({"split": split, "variable": feature, "n": len(v), "n_observed": len(v),
                         "n_missing": 0, "percent_missing": 0, "median": np.nan, "q1": np.nan,
                         "q3": np.nan, "n_positive": int(v.sum()), "percent_positive": 100*v.mean()})
    pd.DataFrame(rows).to_csv(RESULTS / "cohort_characteristics.csv", index=False)


def write_report(config, meta, test, performance, differences):
    lines = ["BIS560 固定方案实验结果", "", "分析流程与数据",
        f"开发集 {meta['development_n']:,} 人，死亡 {meta['development_deaths']:,} 例。",
        f"测试集 {len(test):,} 人，死亡 {int(test[config['target']].sum()):,} 例。",
        "两个回归模型使用无惩罚最大似然估计，分别为 14 和 27 个预测项（另有截距）。",
        "所有模型使用相同的 13 个连续变量和 1 个记录 sex 变量，使用训练数据中位数填补。",
        "样条结点取开发集每个连续变量非缺失观测的 10%、50%、90% 分位数。",
        "两个回归模型均无交互；标准化参数仅在开发集拟合。",
        "XGBoost 的每个交叉验证训练折单独拟合填补值，用固定五折平均验证 log loss 选参数。",
        "未使用测试集选择参数或 early stopping；未做类别重采样、类别加权或测试集重校准。",
        "选定的 XGBoost 参数：" + json.dumps(meta['selected_xgboost_parameters'], ensure_ascii=False),
        "", "测试集结果（95% percentile bootstrap CI）"]
    for name in MODEL_NAMES:
        lines.append(LABELS[name])
        for row in performance.loc[performance.model.eq(name)].itertuples():
            lines.append(f"  {row.metric}: {row.estimate:.5f} ({row.ci_lower:.5f}, {row.ci_upper:.5f})")
    lines += ["", "预定假设检验"]
    for role, description in [("primary", "XGBoost 相对样条 logistic 的 AUROC"),
                              ("secondary", "样条 logistic 相对线性 logistic 的 AUROC")]:
        row = differences.loc[differences.comparison_role.eq(role) & differences.metric.eq("auroc")].iloc[0]
        conclusion = ("差值的 95% CI 全部高于 0，支持预定方向的假设。" if row.ci_lower > 0 else
                      "差值的 95% CI 全部低于 0，不支持预定方向的假设。" if row.ci_upper < 0 else
                      "差值的 95% CI 包含 0，证据不足以确认预定方向的差异。")
        lines.append(f"{description}差值 {row.difference:.5f} ({row.ci_lower:.5f}, {row.ci_upper:.5f})。{conclusion}")
    lines += ["", "解释边界和统计定义",
        "AUROC 与 average precision 越高越好，Brier score 越低越好。AUPRC 用 stepwise average precision，",
        "不是用梯形积分。测试集死亡比例是随机排序的参考 AP。",
        "Calibration-in-the-large 是以预测 logit 为 offset、斜率固定为 1 的截距，理想值为 0。",
        "校准斜率来自允许截距自由估计的 logistic 诊断模型，理想值为 1。",
        "这些校准诊断不会修改原始预测；与测试集重新校准不同。",
        "所有 CI 来自同一批 2,000 次患者级普通 bootstrap，每次三个模型共享相同抽样患者。",
        "CI 条件于已拟合模型，不包含开发集重抽样或重新训练的不确定性。",
        "主要比较为 XGBoost 对样条，次要比较为样条对线性；其余比较为描述性，未做多重比较校正。",
        "校准曲线按每个模型自身预测概率的十分位分箱；分箱图是描述性汇总。",
        "回归关联图显示相对开发集中位数的模型 log-odds 差值及近似 95% Wald CI。",
        "XGBoost SHAP 图使用开发集的原生 TreeSHAP 贡献，单位为 log-odds，不是因果效应。",
        "本研究是单中心随机内部验证；更好指标不能证明更好的临床决策或患者结局。",
        "原始时间戳的 6 例死亡时间缺失、288 例同日死亡/出院时间不一致和 1 例 ICU 离开恰等于",
        "landmark 的处理沿用数据准备报告，未因模型结果修改队列或结局。",
        "", "结果文件",
        "test_performance.csv：各模型指标及 95% CI。",
        "paired_model_differences.csv：配对性能差值及 95% CI。",
        "development_cv_results.csv / development_cv_summary.csv：40 次 CV 拟合及选择依据。",
        "training_preprocessing.csv：训练中位数及样条结点。",
        "regression_convergence.csv：回归收敛与似然 score。",
        "cohort_characteristics.csv：开发集和测试集的描述统计。",
        "figures/：PNG 和 SVG 图，用于论文整理。",
        "test_predictions.csv.gz / bootstrap_draws.npz：本地预测与完整 bootstrap 数值。",
        "../../models/experiment/：固定拟合模型、XGBoost 原生模型及模型指纹。",
        "", "复现命令", "python3 scripts/test_modeling.py", "python3 scripts/run_experiment.py",
        "已有模型 checkpoint 时加载相同模型，已有 bootstrap 时复用相同抽样结果。",
        "", "实现定义参考",
        "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
        "https://cloud.r-project.org/web/packages/Hmisc/refman/Hmisc.html",
        "https://xgboost.readthedocs.io/en/stable/python/python_api.html"]
    (RESULTS / "experiment_report.txt").write_text("\n".join(lines) + "\n")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    config, dev, test, fingerprint = load_inputs()
    with threadpool_limits(limits=4):
        models, meta = train_models(config, dev, fingerprint)
        predictions, performance, differences = evaluate(config, test, models)
        table_one(config, dev, test)
        from experiment_figures import create_figures
        create_figures(ROOT, config, dev, test, models, predictions, performance)
    write_report(config, meta, test, performance, differences)
    manifest = {"inputs": fingerprint, "models_ready_sha256": sha(MODELS / "models_ready.json"),
        "scripts": {p.name: sha(p) for p in [Path(__file__), ROOT / "scripts/modeling.py", ROOT / "scripts/experiment_figures.py"]},
        "outputs": {str(p.relative_to(ROOT)): sha(p) for p in sorted(RESULTS.rglob("*"))
                    if p.is_file() and p.name not in {"experiment_manifest.json", "run.log", "verification.log"}},
        "test_n": len(test), "bootstrap_resamples": config["bootstrap"]["n_resamples"]}
    save_json(RESULTS / "experiment_manifest.json", manifest)
    print(performance.to_string(index=False), flush=True)
    print(differences.loc[differences.metric.eq("auroc")].to_string(index=False), flush=True)
    print("Experiment complete. Models, predictions, bootstrap, tables and figures saved.", flush=True)


if __name__ == "__main__":
    main()
