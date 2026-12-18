"""Re-evaluate the two AUROC contrasts on test patients with unambiguous timestamps."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from modeling import MODEL_NAMES


ROOT = Path(__file__).resolve().parents[1]
FLAGS = [
    "death_missing_timestamp",
    "death_after_recorded_discharge",
    "icu_outtime_equals_landmark",
]


def main():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    experiment = ROOT / "results/experiment"
    predictions = pd.read_csv(experiment / "test_predictions.csv.gz")
    flags = pd.read_csv(ROOT / "derived/cohort_timestamp_flags.csv.gz",
                        dtype={name: "boolean" for name in FLAGS})
    test = predictions.merge(flags, on=["subject_id", "stay_id"], how="left",
                             validate="one_to_one")
    if not test.subject_id.is_unique or test[FLAGS].isna().any().any():
        raise ValueError("Expected one prediction and three known flags per test patient")
    retained = test.loc[~test[FLAGS].any(axis=1)]
    outcome = retained[config["target"]].to_numpy()
    scores = retained[list(MODEL_NAMES)].to_numpy()
    columns = {model: i for i, model in enumerate(MODEL_NAMES)}

    def contrasts(indices):
        auc = {name: roc_auc_score(outcome[indices], scores[indices, col])
               for name, col in columns.items()}
        return [auc["xgboost"] - auc["spline_logistic"],
                auc["spline_logistic"] - auc["linear_logistic"]]

    point = contrasts(np.arange(len(outcome)))
    bootstrap = config["bootstrap"]
    rng = np.random.default_rng(bootstrap["seed"])
    draws = [contrasts(rng.integers(len(outcome), size=len(outcome)))
             for _ in range(bootstrap["n_resamples"])]
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    result = pd.DataFrame({
        "comparison": ["xgboost minus spline_logistic", "spline_logistic minus linear_logistic"],
        "test_excluded": len(test) - len(retained),
        "test_retained": len(retained),
        "retained_deaths": int(outcome.sum()),
        "auroc_difference": point,
        "ci_lower": lower,
        "ci_upper": upper,
    })
    result.to_csv(experiment / "timestamp_sensitivity.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
