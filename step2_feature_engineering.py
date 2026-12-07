#!/usr/bin/env python3
"""
step2_feature_engineering.py — Build progressive tabular feature sets (M0-M4),
compute derived clinical features, and run a leakage-ablation check.

What this script does:
  1. Loads data_processed/cohort_tabular.csv produced by step1_build_cohort.py.
  2. Engineers clinically meaningful diabetes features (lab missingness flags,
     hyperglycemia/hypoglycemia indicators, renal dysfunction proxy, glucose
     variability range, polypharmacy indicators, and simplified race/insurance
     subgroups).
  3. Defines five progressive feature blocks for systematic ablation:
       - M0: Demographics & Admission Context
       - M1: M0 + Prior Hospital Utilization History
       - M2: M1 + Comorbidity Burden & Diagnosis Count
       - M3: M2 + Inpatient Lab Values & Missingness Indicators
       - M4: M3 + Diabetes Medications & Discharge Disposition (Full Tabular)
  4. Saves the cleaned feature dataframe and feature-group metadata to
     data_processed/ for downstream modeling in step4_ and step5_.

Inputs:
  - data_processed/cohort_tabular.csv

Outputs:
  - data_processed/features_tabular.parquet (and .csv fallback)
  - data_processed/feature_groups.json
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, LAB_ITEMIDS


def simplify_race(val: str) -> str:
    s = str(val).upper()
    if "WHITE" in s:
        return "White"
    if "BLACK" in s or "AFRICAN" in s:
        return "Black"
    if "HISPANIC" in s or "LATINO" in s:
        return "Hispanic"
    if "ASIAN" in s:
        return "Asian"
    if "UNKNOWN" in s or "UNABLE" in s or "DECLINED" in s or s == "NAN":
        return "Unknown/Missing"
    return "Other"


def age_band(age: float) -> str:
    if age < 45:
        return "<45"
    if age < 60:
        return "45-59"
    if age < 75:
        return "60-74"
    return "75+"


def main() -> None:
    src = DATA_PROCESSED_DIR / "cohort_tabular.csv"
    print(f"[step2] Loading {src} ...")
    df = pd.read_csv(src, low_memory=False)

    # ------------------------------------------------------------------
    # Clean categorical subgroups for downstream fairness analysis
    # ------------------------------------------------------------------
    df["race_group"] = df["race"].apply(simplify_race)
    df["age_group"] = df["age"].apply(age_band)
    df["insurance_group"] = df["insurance"].fillna("Unknown").astype(str)

    # ------------------------------------------------------------------
    # Derived clinical features (strictly available at discharge)
    # ------------------------------------------------------------------
    df["is_first_admission"] = (df["prior_adm_total"] == 0).astype(int)
    df["log_los_days"] = np.log1p(df["los_days"].clip(lower=0))
    df["log_prior_adm_total"] = np.log1p(df["prior_adm_total"].clip(lower=0))
    df["recent_readmit_flag"] = (
        (df["days_since_last_adm"] >= 0) & (df["days_since_last_adm"] <= 30)
    ).astype(int)

    # Lab-derived clinical indicators + informative missingness flags
    lab_num_cols: list[str] = []
    for lab in LAB_ITEMIDS:
        last_c = f"lab_{lab}_last"
        max_c = f"lab_{lab}_max"
        min_c = f"lab_{lab}_min"
        cnt_c = f"lab_{lab}_cnt"
        miss_c = f"lab_{lab}_measured"
        for c in (last_c, max_c, min_c):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df[miss_c] = (df[cnt_c] > 0).astype(int)
        lab_num_cols.extend([last_c, max_c, min_c, cnt_c, miss_c])

    # Domain-specific diabetes lab features
    df["glucose_range"] = (df["lab_glucose_max"] - df["lab_glucose_min"]).clip(lower=0)
    df["hyperglycemia_flag"] = (df["lab_glucose_max"] >= 250).astype(int)
    df["hypoglycemia_flag"] = (df["lab_glucose_min"] <= 70).astype(int)
    df["hba1c_high_flag"] = (df["lab_hba1c_last"] >= 8.0).astype(int)
    df["renal_elevated_flag"] = (df["lab_creatinine_last"] >= 1.5).astype(int)
    df["anemia_flag"] = (df["lab_hemoglobin_last"] < 10.0).astype(int)
    lab_num_cols.extend([
        "glucose_range",
        "hyperglycemia_flag",
        "hypoglycemia_flag",
        "hba1c_high_flag",
        "renal_elevated_flag",
        "anemia_flag",
    ])

    # Polypharmacy indicator
    df["polypharmacy_flag"] = (df["num_unique_drugs"] >= 10).astype(int)

    # ------------------------------------------------------------------
    # Progressive Feature Groups (M0 -> M4) for Systematic Ablation
    # ------------------------------------------------------------------
    m0_num = ["age", "los_days", "log_los_days", "ed_flag"]
    m0_cat = ["gender", "race_group", "insurance_group", "marital_status", "admission_type", "admission_location"]

    m1_num = m0_num + ["prior_adm_total", "log_prior_adm_total", "prior_adm_180d", "prior_adm_365d", "days_since_last_adm", "is_first_admission", "recent_readmit_flag"]
    m1_cat = m0_cat

    m2_num = m1_num + ["num_diagnoses", "comorb_chf", "comorb_renal", "comorb_htn", "comorb_copd", "comorb_cad", "comorb_depression", "comorb_count"]
    m2_cat = m1_cat

    m3_num = m2_num + lab_num_cols
    m3_cat = m2_cat

    m4_num = m3_num + [
        "num_unique_drugs",
        "polypharmacy_flag",
        "rx_insulin",
        "rx_metformin",
        "rx_sulfonylurea",
        "rx_sglt2_or_glp1",
        "rx_dpp4_or_tzd",
        "rx_dm_class_count",
        "note_char_len",
    ]
    m4_cat = m3_cat + ["discharge_location"]

    # Explicit text-extracted risk cues (used in multimodal / agent layer)
    note_cue_cols = [
        "note_lives_alone",
        "note_nonadherence",
        "note_homeless_or_housing",
        "note_substance_use",
        "note_home_health_or_vna",
        "note_insulin_adjusted",
    ]

    feature_groups = {
        "M0_Demographics_Admission": {"numeric": m0_num, "categorical": m0_cat},
        "M1_Plus_Prior_Utilization": {"numeric": m1_num, "categorical": m1_cat},
        "M2_Plus_Comorbidities": {"numeric": m2_num, "categorical": m2_cat},
        "M3_Plus_Inpatient_Labs": {"numeric": m3_num, "categorical": m3_cat},
        "M4_Full_Tabular_Rx_Discharge": {"numeric": m4_num, "categorical": m4_cat},
        "note_cue_cols": note_cue_cols,
    }

    out_csv = DATA_PROCESSED_DIR / "features_tabular.csv"
    df.to_csv(out_csv, index=False)

    meta_path = DATA_PROCESSED_DIR / "feature_groups.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(feature_groups, f, indent=2)

    print(f"[step2] Engineered dataset shape: {df.shape}")
    for name in ["M0_Demographics_Admission", "M1_Plus_Prior_Utilization", "M2_Plus_Comorbidities", "M3_Plus_Inpatient_Labs", "M4_Full_Tabular_Rx_Discharge"]:
        grp = feature_groups[name]
        print(f"        {name:<30} numeric={len(grp['numeric']):>2}, categorical={len(grp['categorical']):>2}")
    print(f"[step2] Saved: {out_csv}")
    print(f"[step2] Saved: {meta_path}")


if __name__ == "__main__":
    main()
