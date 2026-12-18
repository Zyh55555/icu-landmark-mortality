# In-hospital mortality prediction at a 24-hour ICU landmark

Reproducibility code for Yiheng Zhong’s BIS 560 final paper, *Nonlinear regression and gradient boosting for hospital mortality prediction after 24 ICU hours*.

The study uses MIMIC-IV v3.1 to compare linear logistic regression, restricted cubic spline logistic regression, and XGBoost using the same 14 predictors. The prediction is made 24 hours after admission to the first ICU stay for eligible adult patients. The outcome is death during the remainder of that hospitalization. Measurements must satisfy both the chart-time window and the storage-time cutoff.

The held-out test set contained 10,313 patients. AUROC was 0.749 for linear logistic regression, 0.790 for spline logistic regression, and 0.829 for XGBoost. The paired difference between XGBoost and spline regression was 0.0387 (95% bootstrap CI 0.0317–0.0457). The study is an internal validation at one center.

## Setup

Use Python 3.12 and install the dependencies from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Request individual access to [MIMIC-IV v3.1 on PhysioNet](https://physionet.org/content/mimiciv/3.1/) and accept its data use agreement. Obtain these compressed CSV files through your approved account and arrange them locally as follows.

```text
data/mimiciv/3.1/
├── hosp/
│   ├── admissions.csv.gz
│   ├── labevents.csv.gz
│   └── patients.csv.gz
└── icu/
    ├── chartevents.csv.gz
    └── icustays.csv.gz
```

Allow local disk space for the source files, extracted records, and DuckDB temporary files. The preliminary extraction configures an 8 GB DuckDB memory limit.

## Reproduce the analysis

Run these commands from the repository root in order. The modeling unit tests can also be run on their own without MIMIC-IV.

```sh
python scripts/test_modeling.py
python scripts/build_cohort.py
python scripts/audit_candidate_features.py
python scripts/prepare_analysis.py
python scripts/verify_analysis.py
python scripts/run_experiment.py
python scripts/verify_experiment.py
python scripts/check_timestamp_sensitivity.py
python scripts/prepare_manuscript_figures.py
```

| Stage | What it produces |
| --- | --- |
| Cohort and candidate feature audit | The eligible ICU cohort and preliminary measurement summaries |
| Analysis preparation and verification | Time-filtered predictors, the fixed development/test split and development folds, and a run-specific configuration and manifest |
| Experiment and verification | Fitted models, held-out metrics, paired bootstrap intervals, and model interpretation figures |
| Post hoc timestamp sensitivity analysis | Paired AUROC differences and intervals for the frozen models after excluding test patients with ambiguous death or ICU departure times, in `results/experiment/timestamp_sensitivity.csv` |
| Manuscript figures | Presentation versions of the discrimination, calibration, and regression association figures under `output/pdf/figures/` |

Inspect `results/experiment/test_performance.csv` and `results/experiment/paired_model_differences.csv` for the main results. The SHAP figure is produced by the main experiment under `results/experiment/figures/`.

[`analysis_config.original.json`](analysis_config.original.json) documents the settings used in the paper. Preparation regenerates `analysis_config.json` using the new run’s cohort fingerprint. Gzip metadata can change the fingerprint even when the underlying cohort rows match. Reproduce in a clean working copy and use the configuration and split generated in that run.

## Data and generated files

The repository contains the scripts, dependency list, and original analysis settings. MIMIC-IV source records, extracted cohorts, patient-level predictions and explanations, and fitted-model files stay in your local credentialed environment. The generated directories are excluded from version control.
