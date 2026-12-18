"""Standalone scientific figures for the fixed experiment (PNG and SVG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import precision_recall_curve, roc_curve

from modeling import MODEL_NAMES

COLORS = {"linear_logistic": "#2864A5", "spline_logistic": "#128575", "xgboost": "#C86827"}
NAMES = {"linear_logistic": "Linear logistic", "spline_logistic": "Spline logistic", "xgboost": "XGBoost"}
FEATURES = {"age_at_icu": "Age (deidentified years)", "heart_rate": "Heart rate (bpm)",
    "systolic_bp": "Systolic BP (mmHg)", "respiratory_rate": "Respiratory rate (/min)",
    "temperature": "Temperature (°C)", "spo2": "SpO₂ (%)", "creatinine": "Creatinine (mg/dL)",
    "bun": "BUN (mg/dL)", "wbc": "White blood cells (K/µL)", "hemoglobin": "Hemoglobin (g/dL)",
    "sodium": "Sodium (mEq/L)", "potassium": "Potassium (mEq/L)", "glucose": "Glucose (mg/dL)",
    "sex_male": "Recorded sex (male)"}


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def create_figures(root, config, dev, test, models, predictions, performance):
    result = root / "results/experiment"
    folder = result / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 10,
        "legend.fontsize": 9, "svg.fonttype": "none"})
    y = predictions[config["target"]].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    for name in MODEL_NAMES:
        p = predictions[name].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        points = performance.loc[performance.model.eq(name)].set_index("metric").estimate
        axes[0].plot(fpr, tpr, color=COLORS[name], lw=1.8, label=f"{NAMES[name]}: {points['auroc']:.3f}")
        axes[1].plot(recall, precision, color=COLORS[name], lw=1.8,
                     label=f"{NAMES[name]}: {points['auprc_average_precision']:.3f}")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    axes[1].axhline(y.mean(), ls="--", color="#999999", lw=1, label=f"Prevalence: {y.mean():.3f}")
    axes[0].set(title="A  Receiver operating characteristic", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="B  Precision–recall", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="lower right" if ax is axes[0] else "upper right", frameon=False)
        ax.grid(alpha=.15)
    fig.suptitle(f"Held-out test set: {len(y):,} patients, {int(y.sum()):,} deaths", fontsize=13)
    save(fig, folder, "discrimination")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    calibration_rows = []
    for name in MODEL_NAMES:
        p = predictions[name].to_numpy()
        bins = pd.qcut(p, q=10, labels=False, duplicates="drop")
        grouped = pd.DataFrame({"bin": bins, "prediction": p, "outcome": y}).groupby("bin").agg(
            mean_prediction=("prediction", "mean"), observed_risk=("outcome", "mean"),
            n=("outcome", "size"), deaths=("outcome", "sum")).reset_index()
        grouped["model"] = name
        calibration_rows.append(grouped)
        axes[0].plot(grouped.mean_prediction, grouped.observed_risk, marker="o", ms=4, lw=1.5,
                     color=COLORS[name], label=NAMES[name])
        axes[1].hist(p, bins=np.linspace(0, 1, 41), weights=np.full(len(p), 100/len(p)),
                     histtype="step", linewidth=1.5, color=COLORS[name], label=NAMES[name])
    pd.concat(calibration_rows).to_csv(result / "calibration_bins.csv", index=False)
    axes[0].plot([0, 1], [0, 1], "--", color="#777777", lw=1, label="Ideal calibration")
    axes[0].set(title="A  Calibration by predicted-risk decile", xlabel="Mean predicted mortality risk",
                ylabel="Observed mortality proportion", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="B  Predicted-risk distribution", xlabel="Predicted mortality risk",
                ylabel="Patients in each bin (%)", xlim=(0, 1))
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=.15)
    fig.suptitle("Original test predictions; no recalibration", fontsize=13)
    save(fig, folder, "calibration")

    metric_names = ["auroc", "auprc_average_precision", "brier", "calibration_in_the_large", "calibration_slope"]
    table = []
    for name in MODEL_NAMES:
        data = performance.loc[performance.model.eq(name)].set_index("metric")
        table.append([NAMES[name]] + [f"{data.loc[m, 'estimate']:.3f}\n"
            f"({data.loc[m, 'ci_lower']:.3f}, {data.loc[m, 'ci_upper']:.3f})" for m in metric_names])
    fig, ax = plt.subplots(figsize=(12, 3.0))
    ax.axis("off")
    tab = ax.table(cellText=table, colLabels=["Model", "AUROC ↑", "Average precision ↑", "Brier score ↓",
        "Calibration-in-the-large\nIdeal: 0", "Calibration slope\nIdeal: 1"], cellLoc="center",
        loc="center", colWidths=[.18, .15, .17, .15, .19, .16])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9.5)
    tab.scale(1, 3.0)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("#DFE4E8")
        if row == 0:
            cell.set_facecolor("#EBF0F5")
            cell.set_text_props(weight="bold")
        elif col == 0:
            cell.set_text_props(color=COLORS[MODEL_NAMES[row-1]], weight="bold")
    ax.set_title("Test performance with 95% paired patient bootstrap intervals", pad=12, fontsize=13)
    fig.text(.5, .01, "2,000 ordinary resamples; intervals conditional on the fixed fitted models", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .05, 1, 1])
    save(fig, folder, "performance_table")

    numeric = config["numeric_predictors"]
    features = numeric + [config["binary_predictor"]]
    reference = pd.DataFrame([dev[features].median()])
    fig, axes = plt.subplots(4, 4, figsize=(12.5, 10.5))
    covariance = {}
    for name in MODEL_NAMES[:2]:
        design = models[name][:-1].transform(dev[features])
        a = np.column_stack([np.ones(len(dev)), design])
        prob = models[name].predict_proba(dev[features])[:, 1]
        covariance[name] = np.linalg.inv(a.T @ (a * (prob*(1-prob))[:, None]))
    association_rows = []
    for j, feature in enumerate(numeric):
        ax = axes.flat[j]
        grid = np.linspace(dev[feature].quantile(.01), dev[feature].quantile(.99), 120)
        varied = pd.concat([reference]*len(grid), ignore_index=True)
        varied[feature] = grid
        for name in MODEL_NAMES[:2]:
            pipeline = models[name]
            difference = pipeline[:-1].transform(varied) - pipeline[:-1].transform(reference)
            d = np.column_stack([np.zeros(len(grid)), difference])
            estimate = difference @ pipeline[-1].coef_[0]
            se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", d, covariance[name], d)))
            ax.plot(grid, estimate, color=COLORS[name], lw=1.5, label=NAMES[name])
            ax.fill_between(grid, estimate-1.96*se, estimate+1.96*se, color=COLORS[name], alpha=.12)
            association_rows.extend({"model": name, "feature": feature, "value": v,
                "log_odds_contrast": e, "ci_lower": e-1.96*s, "ci_upper": e+1.96*s,
                "reference_value": float(reference[feature].iloc[0])} for v, e, s in zip(grid, estimate, se))
        ax.axhline(0, color="#999999", lw=.8, ls="--")
        ax.set_xlabel(FEATURES[feature], fontsize=9)
        ax.set_ylabel("Log-odds difference", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.13)
    for ax in list(axes.flat)[len(numeric):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.74, .09))
    fig.suptitle("Regression associations relative to each predictor's development median", y=.995, fontsize=13)
    fig.text(.5, .015, "Lines span development 1st–99th percentiles. Shading: approximate 95% Wald intervals. Model associations are not causal effects.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .97], h_pad=1.7, w_pad=1.0)
    save(fig, folder, "regression_associations")
    pd.DataFrame(association_rows).to_csv(result / "regression_associations.csv", index=False)

    print("Computing native TreeSHAP contributions on the development set...", flush=True)
    prep = models["xgboost"]["preprocess"]
    X = prep.transform(dev[features])
    dmatrix = xgb.DMatrix(X)
    booster = models["xgboost"][-1].get_booster()
    contributions = booster.predict(dmatrix, pred_contribs=True, approx_contribs=False)
    margin = booster.predict(dmatrix, output_margin=True)
    np.testing.assert_allclose(contributions.sum(axis=1), margin, rtol=1e-5, atol=2e-5)
    magnitude = np.mean(np.abs(contributions[:, :-1]), axis=0)
    shap_summary = pd.DataFrame({"feature": features, "mean_absolute_shap_log_odds": magnitude})
    shap_summary.sort_values("mean_absolute_shap_log_odds", ascending=False).to_csv(result / "shap_importance.csv", index=False)
    np.savez_compressed(result / "development_shap.npz", subject_id=dev.subject_id.to_numpy(),
                        contributions=contributions, features=np.array(features))
    order = np.argsort(magnitude)
    rng = np.random.default_rng(config["random_seed"])
    sample = rng.choice(len(dev), size=min(3000, len(dev)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.3), gridspec_kw={"width_ratios": [1, 1.2]}, layout="constrained")
    names = [FEATURES[features[j]].split(" (")[0] for j in order]
    axes[0].barh(np.arange(len(order)), magnitude[order], color="#C86827", height=.65)
    axes[0].set(yticks=np.arange(len(order)), yticklabels=names, xlabel="Mean |SHAP| (log-odds)",
                title="A  Global feature contribution")
    for rank, j in enumerate(order):
        low, high = np.quantile(X[:, j], [.05, .95])
        color = np.clip((X[sample, j]-low) / (high-low if high > low else 1), 0, 1)
        axes[1].scatter(contributions[sample, j], rank+rng.uniform(-.23, .23, len(sample)),
                        c=color, cmap="coolwarm", norm=Normalize(0, 1), s=3, alpha=.35,
                        linewidths=0, rasterized=True)
    axes[1].set(yticks=np.arange(len(order)), yticklabels=names, xlabel="SHAP contribution to log-odds",
                title="B  Individual feature contributions")
    axes[1].axvline(0, color="#888888", lw=.8)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm"), ax=axes[1], shrink=.55, pad=.02)
    colorbar.set_ticks([0, 1], labels=["Low", "High"])
    colorbar.set_label("Feature value", fontsize=9)
    fig.suptitle(f"XGBoost TreeSHAP: development set only ({len(dev):,} patients; {len(sample):,} dots per feature)", fontsize=12)
    save(fig, folder, "xgboost_shap")
    print("Five figure sets saved as PNG and SVG.", flush=True)
