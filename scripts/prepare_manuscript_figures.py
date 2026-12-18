#!/usr/bin/env python3
"""Prepare manuscript displays from frozen predictions and aggregate outputs.

This script never loads fitted models, refits analyses, computes new confidence
intervals, or rewrites experimental results. Only manuscript figure assets change.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "derived/.matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

MODEL_NAMES = ["linear_logistic", "spline_logistic", "xgboost"]
COLORS = {"linear_logistic": "#2864A5", "spline_logistic": "#128575", "xgboost": "#C86827"}
NAMES = {"linear_logistic": "Linear logistic", "spline_logistic": "Spline logistic", "xgboost": "XGBoost"}
LINESTYLES = {"linear_logistic": "-", "spline_logistic": "--", "xgboost": "-."}
FEATURES = {"age_at_icu": "Age (deidentified years)", "heart_rate": "Heart rate (bpm)",
    "systolic_bp": "Systolic BP (mmHg)", "respiratory_rate": "Respiratory rate (/min)",
    "temperature": "Temperature (°C)", "spo2": "SpO₂ (%)", "creatinine": "Creatinine (mg/dL)",
    "bun": "BUN (mg/dL)", "wbc": "White blood cells (K/µL)", "hemoglobin": "Hemoglobin (g/dL)",
    "sodium": "Sodium (mEq/L)", "potassium": "Potassium (mEq/L)", "glucose": "Glucose (mg/dL)"}


def save(fig, name):
    folder = ROOT / "output/pdf/figures"
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "svg"]:
        fig.savefig(folder / f"{name}.{suffix}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def discrimination(config, predictions, performance, differences):
    y = predictions[config["target"]].to_numpy()
    fig = plt.figure(figsize=(10.5, 7.0))
    # The lower panel spans both upper panels, with room for full contrast labels.
    roc_ax = fig.add_axes([.075, .48, .40, .43])
    pr_ax = fig.add_axes([.575, .48, .40, .43])
    diff_ax = fig.add_axes([.42, .115, .53, .20])
    for name in MODEL_NAMES:
        p = predictions[name].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        points = performance.loc[performance.model.eq(name)].set_index("metric").estimate
        roc_ax.plot(fpr, tpr, color=COLORS[name], lw=1.8, ls=LINESTYLES[name],
                    label=f"{NAMES[name]}: {points['auroc']:.3f}")
        pr_ax.plot(recall, precision, color=COLORS[name], lw=1.8, ls=LINESTYLES[name],
                   label=f"{NAMES[name]}: {points['auprc_average_precision']:.3f}")
    roc_ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    pr_ax.axhline(y.mean(), ls="--", color="#999999", lw=1, label=f"Prevalence: {y.mean():.3f}")
    roc_ax.set(title="a)  Receiver operating characteristic", xlabel="False positive rate", ylabel="True positive rate")
    pr_ax.set(title="b)  Precision–recall", xlabel="Recall", ylabel="Precision")
    for ax in [roc_ax, pr_ax]:
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="lower right" if ax is roc_ax else "upper right", frameon=False, fontsize=11.3)
        ax.grid(alpha=.15)
    rows = differences.loc[differences.metric.eq("auroc")].set_index("comparison_role")
    descriptions = ["Primary: XGBoost − spline logistic", "Secondary: spline − linear logistic"]
    for i, role in enumerate(["primary", "secondary"]):
        row = rows.loc[role]
        y_position = 1 - i
        color = COLORS["xgboost"] if role == "primary" else COLORS["spline_logistic"]
        diff_ax.errorbar(row.difference, y_position,
            xerr=[[row.difference-row.ci_lower], [row.ci_upper-row.difference]],
            fmt="o", markersize=6, color=color, capsize=4, elinewidth=2)
        diff_ax.text(.060, y_position+.24, f"{row.difference:.3f} ({row.ci_lower:.3f}, {row.ci_upper:.3f})",
                     va="center", ha="right", fontsize=11.5)
    diff_ax.axvline(0, ls="--", color="#888888", lw=1)
    diff_ax.set(yticks=[1, 0], yticklabels=descriptions, xlim=(-.002, .062), ylim=(-.55, 1.55),
                xlabel="Difference in AUROC (95% paired bootstrap interval)")
    diff_ax.set_xticks([0, .02, .04, .06])
    diff_ax.tick_params(axis="y", length=0, labelsize=12, pad=12)
    diff_ax.grid(axis="x", alpha=.15)
    fig.text(.075, .375, "c)  Paired differences on the same test patients", fontsize=15)
    fig.suptitle(f"Held-out test set: {len(y):,} patients, {int(y.sum()):,} deaths", y=.985, fontsize=15)
    save(fig, "discrimination")


def calibration(predictions, bins):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout="constrained")
    for name in MODEL_NAMES:
        grouped = bins.loc[bins.model.eq(name)].sort_values("bin")
        axes[0].plot(grouped.mean_prediction, grouped.observed_risk, marker="o", ms=4, lw=1.5,
                     ls=LINESTYLES[name], color=COLORS[name], label=NAMES[name])
        p = predictions[name].to_numpy()
        axes[1].hist(p, bins=np.linspace(0, 1, 41), weights=np.full(len(p), 100/len(p)),
                     histtype="step", linewidth=1.5, linestyle=LINESTYLES[name],
                     color=COLORS[name], label=NAMES[name])
    axes[0].plot([0, .5], [0, .5], "--", color="#777777", lw=1, label="Ideal calibration")
    axes[0].set(title="a)  Calibration (0–0.5 zoom)", xlabel="Mean predicted mortality risk",
                ylabel="Observed mortality proportion", xlim=(0, .5), ylim=(0, .5))
    axes[0].set_aspect("equal", adjustable="box")
    axes[1].set(title="b)  Predicted-risk distribution", xlabel="Predicted mortality risk",
                ylabel="Patients in each bin (%)", xlim=(0, 1))
    for ax in axes:
        ax.legend(frameon=False, fontsize=11.3)
        ax.grid(alpha=.15)
    fig.suptitle("Original test predictions; no recalibration", fontsize=15)
    save(fig, "calibration")


def associations(config, curves):
    numeric = config["numeric_predictors"]
    fig, axes = plt.subplots(4, 4, figsize=(12.5, 11))
    for j, feature in enumerate(numeric):
        ax = axes.flat[j]
        for name in MODEL_NAMES[:2]:
            data = curves.loc[curves.feature.eq(feature) & curves.model.eq(name)].sort_values("value")
            ax.plot(data.value, data.log_odds_contrast, color=COLORS[name], lw=1.8,
                    ls=LINESTYLES[name], label=NAMES[name])
            ax.fill_between(data.value, data.ci_lower, data.ci_upper, color=COLORS[name], alpha=.12)
        ax.axhline(0, color="#999999", lw=.8, ls=":")
        ax.set_title(f"{chr(97+j)})", loc="left", pad=2, fontsize=14)
        ax.set_xlabel(FEATURES[feature], fontsize=14)
        ax.set_ylabel("Log-odds difference", fontsize=13)
        ax.tick_params(labelsize=13)
        ax.grid(alpha=.13)
    for ax in list(axes.flat)[len(numeric):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(.74, .095), fontsize=15)
    fig.suptitle("Regression associations relative to each predictor's development median", y=.995, fontsize=15)
    fig.text(.5, .015,
        "Lines: development 1st–99th percentiles. Shading: 95% Wald intervals. Vertical scales differ. Associations are not causal effects.",
        ha="center", fontsize=10)
    fig.tight_layout(rect=[0, .035, 1, .97], h_pad=1.3, w_pad=1.0)
    save(fig, "regression_associations")


def main():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    result = ROOT / "results/experiment"
    predictions = pd.read_csv(result / "test_predictions.csv.gz", dtype={"xgboost": np.float32})
    performance = pd.read_csv(result / "test_performance.csv")
    differences = pd.read_csv(result / "paired_model_differences.csv")
    bins = pd.read_csv(result / "calibration_bins.csv")
    curves = pd.read_csv(result / "regression_associations.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
        "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    discrimination(config, predictions, performance, differences)
    calibration(predictions, bins)
    associations(config, curves)
    print("Prepared three manuscript figure sets from frozen outputs; experimental artifacts and SHAP assets unchanged.")


if __name__ == "__main__":
    main()
