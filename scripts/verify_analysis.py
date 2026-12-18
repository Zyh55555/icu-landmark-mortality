#!/usr/bin/env python3
"""Independently reconstruct final medians with SQL and verify saved artifacts."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import duckdb  # noqa: E402


def main():
    config = json.loads((ROOT / "analysis_config.json").read_text())
    manifest = json.loads((ROOT / "results/analysis_manifest.json").read_text())
    paths = {"analysis_sha256": "derived/analysis_features_24h.csv.gz",
             "split_sha256": "derived/patient_split.csv", "config_sha256": "analysis_config.json",
             "script_sha256": "scripts/prepare_analysis.py",
             "item_mapping_script_sha256": "scripts/audit_candidate_features.py"}
    for key, path in paths.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == manifest[key], path
    final = pd.read_csv(ROOT / paths["analysis_sha256"])
    split = pd.read_csv(ROOT / paths["split_sha256"])
    cohort = pd.read_csv(ROOT / "derived/cohort_24h_landmark.csv.gz",
                         parse_dates=["intime", "landmark_time"])
    assert len(final) == manifest["n_patients"]
    assert int(final[config["target"]].sum()) == manifest["n_deaths"]
    assert final.subject_id.is_unique and split.subject_id.is_unique
    merged = final.merge(split, on=["subject_id", "stay_id"], validate="one_to_one")
    assert len(merged) == len(final) == len(split)
    assert len(merged.loc[merged.split.eq("test")]) == int(np.ceil(len(final) * .2))
    assert set(merged.split) == {"development", "test"}
    assert merged.loc[merged.split.eq("test"), "cv_fold"].isna().all()
    assert set(merged.loc[merged.split.eq("development"), "cv_fold"]) == {1, 2, 3, 4, 5}

    con = duckdb.connect()
    con.register("cohort", cohort)
    # Independent SQL expressions, rather than reusing the pandas transformation.
    records = con.execute(f"""
        WITH events AS (
          SELECT * FROM read_parquet('{ROOT}/derived/availability_cache/chartevents.parquet')
          UNION ALL
          SELECT * FROM read_parquet('{ROOT}/derived/availability_cache/labevents.parquet')
        ), mapped AS (
          SELECT *, CASE
             WHEN itemid=220045 THEN 'heart_rate'
             WHEN itemid IN (220050,220179,225309) THEN 'systolic_bp'
             WHEN itemid IN (220210,224690) THEN 'respiratory_rate'
             WHEN itemid IN (223761,223762) THEN 'temperature'
             WHEN itemid=220277 THEN 'spo2'
             WHEN itemid IN (50912,52546) THEN 'creatinine'
             WHEN itemid IN (51006,52647) THEN 'bun'
             WHEN itemid=51301 THEN 'wbc'
             WHEN itemid=51222 THEN 'hemoglobin'
             WHEN itemid IN (50983,52623) THEN 'sodium'
             WHEN itemid IN (50971,52610) THEN 'potassium'
             WHEN itemid IN (50931,52569) THEN 'glucose' END AS feature,
             CASE WHEN itemid=223761 THEN (valuenum-32)/1.8 ELSE valuenum END AS cleaned
          FROM events WHERE ids_match AND isfinite(valuenum) AND valuenum>0
            AND (warning IS NULL OR warning=0)
            AND storetime IS NOT NULL AND storetime <= landmark_time
            AND CASE
              WHEN itemid=220045 THEN valuenum<300
              WHEN itemid IN (220050,220179,225309) THEN valuenum<400
              WHEN itemid IN (220210,224690) THEN valuenum<70
              WHEN itemid=223761 THEN valuenum>70 AND valuenum<120
              WHEN itemid=223762 THEN valuenum>10 AND valuenum<50
              WHEN itemid=220277 THEN valuenum<=100
              ELSE TRUE END
        )
        SELECT stay_id, feature, median(cleaned) AS expected
        FROM mapped GROUP BY stay_id, feature
    """).fetch_df()
    expected = records.pivot(index="stay_id", columns="feature", values="expected")
    for feature in config["numeric_predictors"]:
        if feature == "age_at_icu":
            values = cohort.set_index("stay_id").loc[final.stay_id, feature].to_numpy()
        else:
            values = expected.reindex(final.stay_id)[feature].to_numpy()
        np.testing.assert_allclose(final[feature].to_numpy(), values, rtol=1e-12, atol=1e-12, equal_nan=True)
    aligned = cohort.set_index("stay_id").loc[final.stay_id]
    np.testing.assert_array_equal(final.sex_male, aligned.gender.eq("M").astype(int))
    np.testing.assert_array_equal(final[config["target"]], aligned[config["target"]])
    # Every cached event must be inside its own ICU observation window.
    for source in ["chartevents", "labevents"]:
        n = con.execute(f"""SELECT count(*) FROM read_parquet(
           '{ROOT}/derived/availability_cache/{source}.parquet') e
           JOIN cohort c USING(stay_id)
           WHERE e.charttime<c.intime OR e.charttime>c.landmark_time
        """).fetchone()[0]
        assert n == 0
    audit = pd.read_csv(ROOT / "results/availability_audit.csv")
    assert (audit.valid_value_rows == audit.retained_rows + audit.valid_missing_storetime
            + audit.valid_storetime_after_landmark).all()
    print("PASS: independent SQL reproduces every clinical feature median.")
    print("PASS: artifact hashes, labels, patient split, CV folds, and event windows.")
    print("PASS: all availability exclusion counts reconcile.")


if __name__ == "__main__":
    main()
