#!/usr/bin/env python3
"""Extract and audit compact 0--24 hour candidate features from MIMIC-IV."""

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "vendor"))

import duckdb  # noqa: E402


DATA_ROOT = PROJECT_ROOT / "data" / "mimiciv" / "3.1"
COHORT_PATH = PROJECT_ROOT / "derived" / "cohort_24h_landmark.csv.gz"
FEATURE_PATH = PROJECT_ROOT / "derived" / "candidate_features_24h.csv.gz"
AUDIT_PATH = PROJECT_ROOT / "results" / "candidate_feature_audit.csv"
ITEM_PATH = PROJECT_ROOT / "results" / "candidate_item_counts.csv"


VITAL_ITEM_IDS = {
    220045: "heart_rate",
    220179: "systolic_bp",
    220050: "systolic_bp",
    225309: "systolic_bp",
    220210: "respiratory_rate",
    224690: "respiratory_rate",
    223761: "temperature",
    223762: "temperature",
    220277: "spo2",
}

LAB_ITEM_IDS = {
    50912: "creatinine",
    52546: "creatinine",
    51006: "bun",
    52647: "bun",
    51301: "wbc",
    51222: "hemoglobin",
    50983: "sodium",
    52623: "sodium",
    50971: "potassium",
    52610: "potassium",
    50931: "glucose",
    52569: "glucose",
}


def sql_list(values) -> str:
    return ", ".join(str(value) for value in values)


def main() -> None:
    connection = duckdb.connect()
    connection.execute("SET enable_progress_bar = true")
    connection.execute("SET threads = 4")
    connection.execute("SET memory_limit = '8GB'")

    cohort = pd.read_csv(
        COHORT_PATH,
        usecols=[
            "subject_id",
            "hadm_id",
            "stay_id",
            "gender",
            "age_at_icu",
            "intime",
            "landmark_time",
            "post_landmark_hospital_mortality",
        ],
        parse_dates=["intime", "landmark_time"],
    )
    connection.register("cohort_df", cohort)
    connection.execute("CREATE TEMP TABLE cohort AS SELECT * FROM cohort_df")

    chart_path = str(DATA_ROOT / "icu" / "chartevents.csv.gz")
    lab_path = str(DATA_ROOT / "hosp" / "labevents.csv.gz")

    vital_ids = sql_list(VITAL_ITEM_IDS)
    lab_ids = sql_list(LAB_ITEM_IDS)

    print("Scanning chartevents for selected vital-sign item IDs...", flush=True)
    vital_long = connection.execute(
        f"""
        SELECT
            c.stay_id,
            ce.itemid,
            CASE
                WHEN ce.itemid = 220045 AND ce.valuenum > 0 AND ce.valuenum < 300
                    THEN ce.valuenum
                WHEN ce.itemid IN (220179, 220050, 225309)
                    AND ce.valuenum > 0 AND ce.valuenum < 400 THEN ce.valuenum
                WHEN ce.itemid IN (220210, 224690)
                    AND ce.valuenum > 0 AND ce.valuenum < 70 THEN ce.valuenum
                WHEN ce.itemid = 223761
                    AND ce.valuenum > 70 AND ce.valuenum < 120
                    THEN (ce.valuenum - 32) / 1.8
                WHEN ce.itemid = 223762
                    AND ce.valuenum > 10 AND ce.valuenum < 50 THEN ce.valuenum
                WHEN ce.itemid = 220277
                    AND ce.valuenum > 0 AND ce.valuenum <= 100 THEN ce.valuenum
            END AS clean_value
        FROM read_csv_auto('{chart_path}', header=true) AS ce
        INNER JOIN cohort AS c ON ce.stay_id = c.stay_id
        WHERE ce.itemid IN ({vital_ids})
          AND ce.charttime >= c.intime
          AND ce.charttime <= c.landmark_time
          AND (ce.warning IS NULL OR ce.warning = 0)
        """
    ).fetch_df()

    print("Scanning labevents for selected laboratory item IDs...", flush=True)
    lab_long = connection.execute(
        f"""
        SELECT
            c.stay_id,
            le.itemid,
            CASE WHEN le.valuenum > 0 THEN le.valuenum END AS clean_value
        FROM read_csv_auto('{lab_path}', header=true) AS le
        INNER JOIN cohort AS c ON le.hadm_id = c.hadm_id
        WHERE le.itemid IN ({lab_ids})
          AND le.charttime >= c.intime
          AND le.charttime <= c.landmark_time
        """
    ).fetch_df()

    vital_long["feature"] = vital_long["itemid"].map(VITAL_ITEM_IDS)
    lab_long["feature"] = lab_long["itemid"].map(LAB_ITEM_IDS)
    long = pd.concat([vital_long, lab_long], ignore_index=True)
    long = long.dropna(subset=["clean_value"])

    item_counts = (
        long.groupby(["feature", "itemid"])
        .agg(n_measurements=("clean_value", "size"), n_stays=("stay_id", "nunique"))
        .reset_index()
        .sort_values(["feature", "itemid"])
    )
    item_counts.to_csv(ITEM_PATH, index=False)

    summarized = (
        long.groupby(["stay_id", "feature"], observed=True)["clean_value"]
        .median()
        .unstack("feature")
        .reset_index()
    )
    features = cohort.merge(summarized, on="stay_id", how="left", validate="one_to_one")
    features.to_csv(FEATURE_PATH, index=False, compression="gzip")

    candidate_columns = ["age_at_icu", "gender"] + sorted(set(VITAL_ITEM_IDS.values()) | set(LAB_ITEM_IDS.values()))
    audit_rows = []
    for feature in candidate_columns:
        observed = features[feature].notna()
        numeric = pd.to_numeric(features.loc[observed, feature], errors="coerce")
        row = {
            "feature": feature,
            "n_observed": int(observed.sum()),
            "percent_observed": 100 * observed.mean(),
            "percent_missing": 100 * (1 - observed.mean()),
            "median": numeric.median() if numeric.notna().any() else None,
            "q1": numeric.quantile(0.25) if numeric.notna().any() else None,
            "q3": numeric.quantile(0.75) if numeric.notna().any() else None,
            "min": numeric.min() if numeric.notna().any() else None,
            "max": numeric.max() if numeric.notna().any() else None,
        }
        audit_rows.append(row)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(AUDIT_PATH, index=False)

    print("\nCandidate feature audit")
    print(
        audit[["feature", "n_observed", "percent_observed", "percent_missing", "median", "q1", "q3"]]
        .round(2)
        .to_string(index=False)
    )
    print("\nItem-level counts")
    print(item_counts.to_string(index=False))


if __name__ == "__main__":
    main()
