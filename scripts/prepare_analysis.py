#!/usr/bin/env python3
"""Audit landmark availability and freeze a patient-level analysis dataset.

Run locally: python3 scripts/prepare_analysis.py
No model fitting, imputation, scaling, or test-performance inspection occurs here.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split

from audit_candidate_features import LAB_ITEM_IDS, VITAL_ITEM_IDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import duckdb  # noqa: E402

DATA = ROOT / "data/mimiciv/3.1"
OUT = ROOT / "derived"
RESULTS = ROOT / "results"
CACHE = OUT / "availability_cache"
TARGET = "post_landmark_hospital_mortality"
NUMERIC = ["age_at_icu", "heart_rate", "systolic_bp", "respiratory_rate",
           "temperature", "spo2", "creatinine", "bun", "wbc", "hemoglobin",
           "sodium", "potassium", "glucose"]
SEED = 5602026
UNITS = {"heart_rate": "bpm", "systolic_bp": "mmHg", "respiratory_rate": "insp/min",
         "temperature": "degC", "spo2": "%", "creatinine": "mg/dL", "bun": "mg/dL",
         "wbc": "K/uL", "hemoglobin": "g/dL", "sodium": "mEq/L",
         "potassium": "mEq/L", "glucose": "mg/dL", "age_at_icu": "years (deidentified)"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def freeze(path, content):
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Refusing to change frozen artifact: {path.name}")
    path.write_text(content)


def extract(con, source, cohort_hash):
    """Cache only selected items in eligible patients' measurement windows."""
    is_chart = source == "chartevents"
    mapping = VITAL_ITEM_IDS if is_chart else LAB_ITEM_IDS
    raw = DATA / ("icu" if is_chart else "hosp") / f"{source}.csv.gz"
    join = "e.stay_id = c.stay_id" if is_chart else "e.hadm_id = c.hadm_id"
    quality = "e.warning" if is_chart else "NULL::INTEGER"
    query = f"""
        SELECT c.stay_id, e.itemid, e.charttime, e.storetime, c.landmark_time,
               e.valuenum, e.valueuom, {quality} AS warning,
               e.subject_id = c.subject_id AND e.hadm_id = c.hadm_id AS ids_match
        FROM read_csv_auto({sql_string(raw)}, header=true) e
        INNER JOIN cohort c ON {join}
        WHERE e.itemid IN ({','.join(map(str, mapping))})
          AND e.charttime BETWEEN c.intime AND c.landmark_time
    """
    signature = {"query": query, "source_size": raw.stat().st_size,
                 "source_mtime_ns": raw.stat().st_mtime_ns, "cohort_sha256": cohort_hash}
    signature_text = json.dumps(signature, sort_keys=True, indent=2)
    dest = CACHE / f"{source}.parquet"
    metadata = CACHE / f"{source}.json"
    if not (dest.exists() and metadata.exists() and metadata.read_text() == signature_text):
        print(f"Scanning {source}; selected items and first-day windows only...", flush=True)
        temporary = dest.with_suffix(".partial.parquet")
        con.execute(f"COPY ({query}) TO {sql_string(temporary)} (FORMAT PARQUET)")
        temporary.replace(dest)
        metadata.write_text(signature_text)
    else:
        print(f"Using verified extraction cache for {source}.", flush=True)
    return dest


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True)
    cohort_path = OUT / "cohort_24h_landmark.csv.gz"
    cohort = pd.read_csv(cohort_path, parse_dates=["intime", "landmark_time", "outtime", "dischtime"])
    cohort = cohort.sort_values("stay_id").reset_index(drop=True)
    assert cohort.subject_id.is_unique and cohort.stay_id.is_unique
    assert cohort[TARGET].isin([0, 1]).all()
    assert cohort.gender.isin(["F", "M"]).all()
    assert cohort.age_at_icu.ge(18).all()
    assert (cohort.landmark_time - cohort.intime).eq(pd.Timedelta(hours=24)).all()
    assert cohort.outtime.ge(cohort.landmark_time).all()
    assert cohort.dischtime.ge(cohort.landmark_time).all()
    admissions = pd.read_csv(DATA / "hosp/admissions.csv.gz",
                             usecols=["hadm_id", "deathtime", "hospital_expire_flag"],
                             parse_dates=["deathtime"])
    check = cohort.merge(admissions, on="hadm_id", validate="one_to_one", suffixes=("", "_source"))
    assert (check.deathtime.isna() | check.deathtime.gt(check.landmark_time)).all()
    assert check[TARGET].eq(check.hospital_expire_flag_source).all()
    assert check.loc[check[TARGET].eq(0), "deathtime"].isna().all()

    # Freeze the analysis choices before evaluating any fitted models.
    config = {
        "data_version": "MIMIC-IV 3.1", "cohort_sha256": sha(cohort_path),
        "numeric_predictors": NUMERIC, "binary_predictor": "sex_male",
        "target": TARGET, "test_fraction": 0.2, "random_seed": SEED,
        "development_cv": {"n_splits": 5, "shuffle": True, "random_seed": SEED},
        "availability": "intime <= charttime <= landmark; storetime nonmissing and <= landmark",
        "aggregation": "median of all retained measurements per patient and feature",
        "missingness": "Retain patients; median imputation fitted within development training folds only",
        "models": ["linear-term maximum-likelihood logistic regression",
                   "three-knot restricted cubic spline maximum-likelihood logistic regression",
                   "XGBoost binary logistic loss"],
        "spline_knot_quantiles": [0.1, 0.5, 0.9],
        "spline_rule": "Training-only knots for every continuous predictor; linear tails; no interactions",
        "regression_interactions": False, "class_weights": None,
        "primary_comparison": "XGBoost minus spline logistic regression AUROC",
        "secondary_comparison": "spline minus linear-term logistic regression AUROC",
        "xgboost_search": {"max_depth": [2, 3], "learning_rate": [0.03, 0.1],
                           "n_estimators": [200, 500], "min_child_weight": [5],
                           "subsample": [0.8], "colsample_bytree": [1.0],
                           "reg_lambda": [1.0], "reg_alpha": [0.0]},
        "xgboost_selection": "lowest mean five-fold development validation log loss; no test early stopping",
        "test_metrics": ["AUROC", "average precision (stepwise AUPRC)", "Brier score",
                         "calibration-in-the-large (slope fixed to 1)",
                         "calibration slope (intercept freely fitted)"],
        "bootstrap": {"n_resamples": 2000, "unit": "test patients, paired across models",
                      "interval": "percentile 95%", "seed": SEED + 1,
                      "scope": "conditional on fitted models; no refitting"},
        "test_recalibration": False,
    }
    freeze(ROOT / "analysis_config.json", json.dumps(config, indent=2) + "\n")

    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='4GB'")
    con.register("cohort", cohort)
    frames, audits, units = [], [], []
    items = []
    for source in ["chartevents", "labevents"]:
        path = extract(con, source, sha(cohort_path))
        mapping = VITAL_ITEM_IDS if source == "chartevents" else LAB_ITEM_IDS
        frame = con.execute(f"SELECT * FROM read_parquet({sql_string(path)})").fetch_df()
        assert frame.ids_match.fillna(False).all(), f"Identifier mismatch in {source}"
        frame["feature"] = frame.itemid.map(mapping)
        frame["clean_value"] = frame.valuenum
        valid = np.isfinite(frame.valuenum) & frame.valuenum.gt(0)
        if source == "chartevents":
            valid &= frame.warning.isna() | frame.warning.eq(0)
            upper = frame.feature.map({"heart_rate": 300, "systolic_bp": 400,
                                       "respiratory_rate": 70, "temperature": np.inf, "spo2": 101})
            valid &= frame.valuenum.lt(upper)
            valid &= ~frame.feature.eq("spo2") | frame.valuenum.le(100)
            fahrenheit = frame.itemid.eq(223761)
            celsius = frame.itemid.eq(223762)
            valid &= ~fahrenheit | frame.valuenum.between(70, 120, inclusive="neither")
            valid &= ~celsius | frame.valuenum.between(10, 50, inclusive="neither")
            frame.loc[fahrenheit, "clean_value"] = (frame.loc[fahrenheit, "valuenum"] - 32) / 1.8
        frame["valid_value"] = valid
        frame["available"] = frame.storetime.notna() & frame.storetime.le(frame.landmark_time)
        for feature, part in frame.groupby("feature", sort=True):
            good = part.valid_value
            kept = good & part.available
            audits.append({"source": source, "feature": feature, "window_rows": len(part),
                "invalid_value_or_warning": int((~good).sum()),
                "valid_value_rows": int(good.sum()),
                "valid_missing_storetime": int((good & part.storetime.isna()).sum()),
                "valid_storetime_after_landmark": int((good & part.storetime.gt(part.landmark_time)).sum()),
                "retained_rows": int(kept.sum()),
                "retained_storetime_before_charttime": int((kept & part.storetime.lt(part.charttime)).sum()),
                "retained_stays": int(part.loc[kept, "stay_id"].nunique())})
        unit_counts = frame.groupby(["feature", "itemid", "valueuom"], dropna=False).size().reset_index(name="window_rows")
        unit_counts["source"] = source
        units.append(unit_counts)
        kept = frame.loc[valid & frame.available].copy()
        assert kept.storetime.le(kept.landmark_time).all()
        # Detect incompatible or missing units instead of silently mixing scales.
        expected = kept.feature.map(UNITS)
        expected = expected.mask(kept.itemid.eq(223761), "°F").mask(kept.itemid.eq(223762), "°C")
        normalized = kept.valueuom.fillna("").str.strip().str.lower()
        unexpected = normalized.ne(expected.str.lower())
        if unexpected.any():
            bad = kept.loc[unexpected].groupby(["feature", "valueuom"], dropna=False).size()
            raise ValueError(f"Review measurement units before proceeding:\n{bad}")
        counts = kept.groupby(["feature", "itemid"]).agg(n_measurements=("stay_id", "size"),
                    n_stays=("stay_id", "nunique")).reset_index()
        counts["source"] = source
        items.append(counts)
        frames.append(kept[["stay_id", "feature", "clean_value"]])
        del frame

    audit = pd.DataFrame(audits)
    assert (audit.window_rows == audit.invalid_value_or_warning + audit.valid_missing_storetime
            + audit.valid_storetime_after_landmark + audit.retained_rows).all()
    audit.to_csv(RESULTS / "availability_audit.csv", index=False)
    pd.concat(units).to_csv(RESULTS / "measurement_units_audit.csv", index=False)
    pd.concat(items).to_csv(RESULTS / "final_item_counts.csv", index=False)
    long = pd.concat(frames, ignore_index=True)
    medians = long.groupby(["stay_id", "feature"]).clean_value.median().unstack("feature")
    final = cohort[["subject_id", "hadm_id", "stay_id", "age_at_icu", "gender", TARGET]].merge(
        medians, on="stay_id", how="left", validate="one_to_one")
    final["sex_male"] = final.gender.eq("M").astype("int8")
    final = final[["subject_id", "hadm_id", "stay_id"] + NUMERIC + ["sex_male", TARGET]]
    assert final.subject_id.is_unique and len(final) == len(cohort)
    assert not np.isinf(final[NUMERIC].to_numpy()).any()

    dev_idx, test_idx = train_test_split(np.arange(len(final)), test_size=0.2,
                                       stratify=final[TARGET], random_state=SEED)
    split = final[["subject_id", "stay_id"]].copy()
    split["split"] = "development"
    split.loc[test_idx, "split"] = "test"
    split["cv_fold"] = pd.Series(pd.NA, index=split.index, dtype="Int64")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, val) in enumerate(cv.split(final.iloc[dev_idx], final.iloc[dev_idx][TARGET]), 1):
        split.loc[dev_idx[val], "cv_fold"] = fold
    assert set(split.loc[dev_idx, "subject_id"]).isdisjoint(split.loc[test_idx, "subject_id"])
    assert split.loc[test_idx, "cv_fold"].isna().all()
    assert split.loc[dev_idx, "cv_fold"].notna().all()
    freeze(OUT / "patient_split.csv", split.to_csv(index=False))
    analysis_path = OUT / "analysis_features_24h.csv.gz"
    final.to_csv(analysis_path, index=False, compression={"method": "gzip", "mtime": 0})

    joined = final.merge(split, on=["subject_id", "stay_id"], validate="one_to_one")
    summary = joined.groupby("split")[TARGET].agg(n_patients="size", n_deaths="sum")
    summary["mortality_percent"] = 100 * summary.n_deaths / summary.n_patients
    summary.reset_index().to_csv(RESULTS / "split_summary.csv", index=False)
    rows = []
    previous = pd.read_csv(OUT / "candidate_features_24h.csv.gz").set_index("stay_id")
    for feature in NUMERIC:
        old = previous.loc[final.stay_id, feature].to_numpy()
        new = final[feature].to_numpy()
        changed = ~np.isclose(old, new, equal_nan=True, rtol=1e-10, atol=1e-10)
        observed = final[feature].dropna()
        rows.append({"feature": feature, "unit": UNITS[feature],
            "n_observed": len(observed), "percent_missing": 100 * final[feature].isna().mean(),
            "median": observed.median(), "q1": observed.quantile(.25), "q3": observed.quantile(.75),
            "min": observed.min(), "max": observed.max(),
            "changed_vs_preliminary": int(changed.sum()),
            "newly_missing_vs_preliminary": int((pd.notna(old) & pd.isna(new)).sum())})
    feature_audit = pd.DataFrame(rows)
    feature_audit.to_csv(RESULTS / "final_feature_audit.csv", index=False)

    dictionary = [{"feature": k, "source": "patients + icustays" if k == "age_at_icu" else
                  ("chartevents" if k in VITAL_ITEM_IDS.values() else "labevents"),
                  "unit": UNITS[k], "itemids": ",".join(str(i) for i, f in
                      {**VITAL_ITEM_IDS, **LAB_ITEM_IDS}.items() if f == k),
                  "aggregation": "derived age" if k == "age_at_icu" else "median"}
                 for k in NUMERIC]
    dictionary.append({"feature": "sex_male", "source": "patients.gender", "unit": "0=F, 1=M",
                       "itemids": "", "aggregation": "binary encoding of recorded sex"})
    pd.DataFrame(dictionary).to_csv(RESULTS / "predictor_dictionary.csv", index=False)
    checks = {
        "unique_patients": bool(final.subject_id.is_unique),
        "unique_icu_stays": bool(final.stay_id.is_unique),
        "outcome_matches_source": bool(check[TARGET].eq(check.hospital_expire_flag_source).all()),
        "death_times_consistent": bool((check.deathtime.isna() | check.deathtime.gt(check.landmark_time)).all()),
        "no_patient_overlap_between_sets": True, "no_test_cv_folds": True,
        "no_retained_event_after_availability_cutoff": True,
        "units_validated": True, "audit_counts_reconcile": True,
        "n_outtime_equal_landmark": int(cohort.outtime.eq(cohort.landmark_time).sum()),
        "n_dischtime_equal_landmark": int(cohort.dischtime.eq(cohort.landmark_time).sum()),
        "n_deaths_after_recorded_discharge": int((check.deathtime.gt(check.dischtime)).sum()),
        "n_deaths_missing_deathtime": int((check[TARGET].eq(1) & check.deathtime.isna()).sum()),
        "n_death_after_discharge_same_calendar_day": int((check.deathtime.gt(check.dischtime)
            & check.deathtime.dt.normalize().eq(check.dischtime.dt.normalize())).sum()),
        "max_death_after_discharge_hours": float(((check.deathtime - check.dischtime)
            .dt.total_seconds() / 3600).max()),
    }
    (RESULTS / "final_data_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    timestamp_flags = check[["subject_id", "stay_id"]].copy()
    timestamp_flags["death_missing_timestamp"] = check[TARGET].eq(1) & check.deathtime.isna()
    timestamp_flags["death_after_recorded_discharge"] = check.deathtime.gt(check.dischtime)
    timestamp_flags["icu_outtime_equals_landmark"] = check.outtime.eq(check.landmark_time)
    timestamp_flags.to_csv(OUT / "cohort_timestamp_flags.csv.gz", index=False,
                           compression={"method": "gzip", "mtime": 0})
    manifest = {"analysis_sha256": sha(analysis_path), "split_sha256": sha(OUT / "patient_split.csv"),
        "config_sha256": sha(ROOT / "analysis_config.json"), "script_sha256": sha(Path(__file__)),
        "item_mapping_script_sha256": sha(ROOT / "scripts/audit_candidate_features.py"),
        "n_patients": len(final), "n_deaths": int(final[TARGET].sum()),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__, "duckdb": duckdb.__version__}}
    (RESULTS / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    delayed = int(audit.valid_storetime_after_landmark.sum())
    no_time = int(audit.valid_missing_storetime.sum())
    report = f"""BIS560 Final Paper：正式建模前的数据核查

依据：用户于 2026-11-27 提供的修订版 proposal（三模型方案）。
本报告记录数据准备结果，不含任何模型的预测表现。旧的本地两模型 proposal
和初步数据文件均保留。analysis_config.json 是本地分析计划，不是公开预注册。

1. 队列和结局
最终分析人数：{len(final):,}；院内死亡：{int(final[TARGET].sum()):,}；
死亡比例：{100 * final[TARGET].mean():.2f}%。
每位患者仅使用首次 ICU stay。先按时间选择首次 ICU stay，再判断 24 小时资格。
患者年龄至少 18 岁，ICU 与医院离开时间均不早于 landmark，已记录死亡时间
不得在 landmark 或之前。结局是该次住院的 hospital_expire_flag，预测期限
覆盖 landmark 后的剩余住院期间，而不是随后 24 小时。

2. 时间可用性与测量处理
所有临床测量的 charttime 均在 [ICU intime, intime+24小时] 内。
同时要求 storetime 非缺失且不晚于 landmark。不以 charttime 代替缺失的
storetime。有效值中排除晚入库记录 {delayed:,} 条，缺少入库时间记录 {no_time:,} 条。
时间排除、数值排除、保留数逐项对账。audit 中 valid_* 列只统计通过数值规则的
记录，invalid_value_or_warning 与它们不重叠。
保留记录即使 storetime 早于 charttime，仍须同时满足两个时间截止条件；该情况
单列审计，不凭时间顺序异常自动修改原始时间。

沿用初步提取时的数值规则：有限正数；心率 <300，收缩压 <400，呼吸频率 <70，
SpO2 <=100；华氏温度在 (70,120)，摄氏在 (10,50)。华氏转换为摄氏。
chartevents 的非零 warning 排除。化验仅保留有限正数，不额外缩尾或截断。
这些是既有清洗规则，不代表正常参考范围或经过临床逐条判定。
所有实际保留的记录均检查单位，再按每个 stay、每个变量取中位数。
多种血压来源、两种呼吸频率条目及重复测量按记录合并，未作来源优先排序。
化验以 subject_id 与 hadm_id 一致性核查为基础；不补入 hadm_id 缺失的化验。
不使用 chartevents 中复制的化验值填补 labevents。

3. 预测变量和缺失率
13 个连续变量，加记录的 sex 二元编码（F=0，M=1），共 14 个预测变量。
最终数据保留缺失值，本阶段未进行填补或标准化。

{feature_audit[['feature', 'unit', 'n_observed', 'percent_missing', 'changed_vs_preliminary']].round(3).to_string(index=False)}

4. 固定开发集、测试集和交叉验证
按结局分层随机划分，随机种子 {SEED}。
patient_split.csv 保存患者分配；开发集另外保存 1 至 5 的验证折编号。
test 行的 cv_fold 为空，同一患者不会跨集合。

{summary.round(3).to_string()}

5. 需要在 Methods / Limitations 中说明的问题
- {checks['n_deaths_missing_deathtime']} 例 hospital_expire_flag=1 缺少 deathtime，因此不能用死亡
  时间独立验证其 landmark 存活状态。按预定结局与 ICU/医院时间资格保留。
- {checks['n_deaths_after_recorded_discharge']} 例死亡时间晚于记录出院时间；结局继续采用官方住院死亡标志。
  其中 {checks['n_death_after_discharge_same_calendar_day']} 例在同一自然日内，最大时间差
  {checks['max_death_after_discharge_hours']:.2f} 小时。
  这些是源数据时间戳不一致，不能从结果声称时间记录完全无误。
- {checks['n_outtime_equal_landmark']} 例 ICU 离开时间恰等于 landmark。主分析沿用 >= 的资格规则。
- cohort_timestamp_flags.csv.gz 保存上述标记，供后续预先说明的敏感性分析使用。
- age_at_icu 是按 anchor_age 加年份差计算的去标识年龄。anchor_age>89 被映射为
  91，最年长患者的计算年龄不是精确真实年龄，不应把最大值解释为真实高龄纪录。
- 单中心回顾性数据、随机内部验证、用药及治疗对首日数值的影响、以中位数忽略
  动态变化，仍是研究局限。缺失 storetime 的保守排除也可能引入选择性缺失。

6. 下一阶段的已固定方案
线性 logistic、三节点限制性立方样条 logistic、XGBoost 使用相同患者和变量。
样条在训练数据的 10%、50%、90% 分位点设结点，所有连续变量采用相同策略，
两种回归均不含交互。缺失填补、标准化、样条节点只从训练数据估计。
XGBoost 的八组参数组合用开发集五折平均验证 log loss 选取。
最终测试集评估 AUROC、average precision、Brier score、校准曲线、
calibration-in-the-large 和校准斜率。两千次患者配对 bootstrap 用于 95% CI。
校准整体偏差以斜率固定为 1 的截距衡量；校准斜率允许截距同时估计。
不在测试集重新校准，不根据测试表现修改模型。SHAP 和回归关联图在建模后制作。

7. 复现
python3 scripts/prepare_analysis.py
python3 scripts/verify_analysis.py
提取缓存按源文件大小、修改时间、队列 SHA-256、查询文本检查。patient_split.csv
和 analysis_config.json 如已存在，重新运行时必须完全相同，避免意外重新划分。
analysis_manifest.json 记录分析数据、划分、配置及脚本哈希和主要库版本。
原始数据未修改，所有患者级派生数据保存在本机项目目录。

官方数据定义
https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html
https://mimic.mit.edu/docs/iv/modules/icu/chartevents.html
https://mimic.mit.edu/docs/iv/modules/hosp/patients.html
"""
    (RESULTS / "data_preparation_report.txt").write_text(report)
    print(summary.to_string(), flush=True)
    print(feature_audit[["feature", "percent_missing", "changed_vs_preliminary"]].round(3).to_string(index=False))
    print("Availability audit complete. No model has been fitted or evaluated.", flush=True)


if __name__ == "__main__":
    main()
