#!/usr/bin/env python3
"""Build the preliminary MIMIC-IV cohort for the BIS 560 final paper."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "mimiciv" / "3.1"
DERIVED_ROOT = PROJECT_ROOT / "derived"
RESULTS_ROOT = PROJECT_ROOT / "results"


def count_step(rows: list[dict], step: str, frame: pd.DataFrame) -> None:
    """Append a cohort-flow row."""
    deaths = int(frame["hospital_expire_flag"].sum()) if len(frame) else 0
    rows.append(
        {
            "step": step,
            "n_stays": len(frame),
            "n_patients": frame["subject_id"].nunique(),
            "n_deaths": deaths,
            "mortality_percent": 100 * deaths / len(frame) if len(frame) else float("nan"),
        }
    )


def main() -> None:
    patients = pd.read_csv(
        DATA_ROOT / "hosp" / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group"],
    )
    admissions = pd.read_csv(
        DATA_ROOT / "hosp" / "admissions.csv.gz",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "hospital_expire_flag",
        ],
        parse_dates=["admittime", "dischtime", "deathtime"],
    )
    icustays = pd.read_csv(
        DATA_ROOT / "icu" / "icustays.csv.gz",
        parse_dates=["intime", "outtime"],
    )

    if patients["subject_id"].duplicated().any():
        raise ValueError("patients.subject_id is not unique")
    if admissions["hadm_id"].duplicated().any():
        raise ValueError("admissions.hadm_id is not unique")
    if icustays["stay_id"].duplicated().any():
        raise ValueError("icustays.stay_id is not unique")

    cohort = icustays.merge(
        admissions,
        on=["subject_id", "hadm_id"],
        how="left",
        validate="many_to_one",
        indicator="admission_match",
    )
    if not cohort["admission_match"].eq("both").all():
        raise ValueError("Some ICU stays do not match an admission")
    cohort = cohort.drop(columns="admission_match").merge(
        patients,
        on="subject_id",
        how="left",
        validate="many_to_one",
        indicator="patient_match",
    )
    if not cohort["patient_match"].eq("both").all():
        raise ValueError("Some ICU stays do not match a patient")
    cohort = cohort.drop(columns="patient_match")

    # MIMIC age at a given event is anchor_age plus elapsed shifted calendar years.
    cohort["age_at_icu"] = (
        cohort["anchor_age"] + cohort["intime"].dt.year - cohort["anchor_year"]
    )
    cohort["landmark_time"] = cohort["intime"] + pd.Timedelta(hours=24)

    flow: list[dict] = []
    count_step(flow, "All ICU stays", cohort)

    adults = cohort.loc[cohort["age_at_icu"] >= 18].copy()
    count_step(flow, "Age 18 years or older", adults)

    # Select first ICU stay before applying landmark eligibility. This prevents a
    # later long stay from replacing an ineligible first stay for the same patient.
    first = (
        adults.sort_values(["subject_id", "intime", "stay_id"])
        .drop_duplicates("subject_id", keep="first")
        .copy()
    )
    count_step(flow, "First ICU stay per patient", first)

    valid_times = first.loc[
        first["intime"].notna()
        & first["outtime"].notna()
        & first["dischtime"].notna()
        & first["outtime"].ge(first["intime"])
        & first["dischtime"].ge(first["admittime"])
    ].copy()
    count_step(flow, "Valid ICU and hospital timestamps", valid_times)

    in_icu_at_landmark = valid_times.loc[
        valid_times["outtime"].ge(valid_times["landmark_time"])
    ].copy()
    count_step(flow, "ICU outtime at/after 24-hour landmark", in_icu_at_landmark)

    # A subset of records has an ICU outtime later than the recorded hospital
    # discharge time. Requiring both timestamps to reach the landmark gives a
    # defensible at-risk population rather than relying on ICU outtime alone.
    at_landmark = in_icu_at_landmark.loc[
        in_icu_at_landmark["dischtime"].ge(in_icu_at_landmark["landmark_time"])
    ].copy()
    count_step(flow, "Still hospitalized and in ICU at 24 hours", at_landmark)

    # Guard against timestamp contradictions: an explicitly recorded death at or
    # before the landmark is incompatible with being at risk after the landmark.
    eligible = at_landmark.loc[
        at_landmark["deathtime"].isna()
        | at_landmark["deathtime"].gt(at_landmark["landmark_time"])
    ].copy()
    eligible["post_landmark_hospital_mortality"] = eligible[
        "hospital_expire_flag"
    ].astype("int8")
    count_step(flow, "Alive at 24-hour landmark (final cohort)", eligible)

    keep_columns = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "gender",
        "age_at_icu",
        "anchor_year_group",
        "first_careunit",
        "last_careunit",
        "admittime",
        "dischtime",
        "intime",
        "outtime",
        "landmark_time",
        "los",
        "hospital_expire_flag",
        "post_landmark_hospital_mortality",
    ]

    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    eligible[keep_columns].sort_values("stay_id").to_csv(
        DERIVED_ROOT / "cohort_24h_landmark.csv.gz", index=False
    )
    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(RESULTS_ROOT / "cohort_flow.csv", index=False)

    quality = pd.DataFrame(
        [
            {"check": "Unmatched ICU-to-admission rows", "count": 0},
            {"check": "Unmatched ICU-to-patient rows", "count": 0},
            {"check": "Duplicate stay_id values", "count": int(icustays.stay_id.duplicated().sum())},
            {"check": "ICU stays with missing outtime", "count": int(icustays.outtime.isna().sum())},
            {
                "check": "First stays excluded due to invalid/missing timestamps",
                "count": int(len(first) - len(valid_times)),
            },
            {
                "check": "ICU outtime reaches landmark but hospital dischtime does not",
                "count": int(len(in_icu_at_landmark) - len(at_landmark)),
            },
            {
                "check": "Death recorded at/before landmark despite landmark eligibility",
                "count": int(len(at_landmark) - len(eligible)),
            },
        ]
    )
    quality.to_csv(RESULTS_ROOT / "cohort_quality_checks.csv", index=False)

    print(flow_df.to_string(index=False, formatters={"mortality_percent": "{:.2f}".format}))
    print("\nQuality checks")
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
