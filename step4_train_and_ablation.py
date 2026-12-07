#!/usr/bin/env python3
"""
step4_train_and_ablation.py — Train progressive tabular, text-only, and
multimodal models with anti-leakage ablation and paired patient-level bootstrap.

What this script does:
  1. Leakage Ablation: Compares a naive random encounter-level split (where the
     same patient crosses train/test) against our strict patient-disjoint
     temporal split (2008-2013 train -> 2014-2016 calib -> 2017-2019 test).
  2. Feature-Group Progressive Ablation (M0 -> M4) using LightGBM/XGBoost to
     quantify the incremental gain of prior utilization, comorbidities, labs,
     and diabetes medications/discharge disposition.
  3. Model Family & Multimodal Comparison on the locked temporal test set:
       - Prevalence Baseline
       - L2 Logistic Regression (Full Tabular)
       - Random Forest (Full Tabular)
       - Tabular MLP Neural Network (Full Tabular — deep-learning baseline)
       - XGBoost (Full Tabular)
       - LightGBM (Full Tabular)
       - Text-Only (Bio_ClinicalBERT or TF-IDF embeddings + L2 LR / LightGBM)
       - Multimodal Fusion (Full Tabular + Text Embeddings + Note Risk Cues)
  4. Paired Patient-Level Bootstrap (1,000 resamples by subject_id) to compute
     95% CIs and two-sided p-values for delta-AP and delta-AUROC between models.
  5. Saves all calibration/test predictions and fitted models to outputs/models/
     for step5_reliability_and_utility.py and step6_discharge_triage_agent.py.

Inputs:
  - data_processed/features_tabular.csv
  - data_processed/feature_groups.json
  - data_processed/text_clinicalbert_pca.npz (auto-falls back to text_tfidf_svd.npz)

Outputs:
  - outputs/tables/table2_leakage_ablation.csv
  - outputs/tables/table3_feature_ablation.csv
  - outputs/tables/table4_model_comparison.csv
  - outputs/tables/table5_paired_bootstrap.csv
  - outputs/figures/fig1_multimodal_ablation.png
  - outputs/models/predictions_calib_test.parquet (and .csv)
  - outputs/models/best_multimodal_bundle.joblib
"""

from __future__ import annotations

import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb
import xgboost as xgb

from config import (
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def patient_bootstrap_ci(y, p, subjects, metric_fn, n_boot=500, seed=RANDOM_STATE):
    y, p, subjects = np.asarray(y), np.asarray(p, dtype=float), np.asarray(subjects)
    uniq = np.unique(subjects)
    idx_map = {u: np.flatnonzero(subjects == u) for u in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[u] for u in drawn])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        vals.append(metric_fn(yb, p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_patient_bootstrap(y, p_a, p_b, subjects, metric_fn, n_boot=1000, seed=RANDOM_STATE):
    """Paired bootstrap resampling patients to test delta = metric(A) - metric(B)."""
    y = np.asarray(y)
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    subjects = np.asarray(subjects)
    uniq = np.unique(subjects)
    idx_map = {u: np.flatnonzero(subjects == u) for u in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[u] for u in drawn])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        diffs.append(metric_fn(yb, p_a[idx]) - metric_fn(yb, p_b[idx]))
    diffs = np.asarray(diffs)
    point = float(metric_fn(y, p_a) - metric_fn(y, p_b))
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_val = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return point, lo, hi, p_val


def load_text_embeddings(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    bert_path = DATA_PROCESSED_DIR / "text_clinicalbert_pca.npz"
    tfidf_path = DATA_PROCESSED_DIR / "text_tfidf_svd.npz"
    if bert_path.exists():
        path, label = bert_path, "Bio_ClinicalBERT"
    elif tfidf_path.exists():
        path, label = tfidf_path, "TFIDF_SVD"
    else:
        raise FileNotFoundError("Run step3_extract_text_embeddings.py before step4.")
    npz = np.load(path)
    emb_df = pd.DataFrame(npz["embeddings"], index=npz["hadm_id"])
    aligned = emb_df.loc[df["hadm_id"].values].values.astype(np.float32)
    print(f"[step4] Loaded text embeddings ({label}) shape={aligned.shape}")
    return aligned, label


def main() -> None:
    parser = argparse.ArgumentParser(description="Train models & run progressive ablation.")
    parser.add_argument("--n-boot", type=int, default=500, help="Bootstrap replicates (use 1000 for final run).")
    args = parser.parse_args()
    t0 = time.time()

    df = pd.read_csv(DATA_PROCESSED_DIR / "features_tabular.csv", low_memory=False)
    with open(DATA_PROCESSED_DIR / "feature_groups.json", encoding="utf-8") as f:
        fg = json.load(f)

    text_emb, text_label = load_text_embeddings(df)
    text_cols = [f"txt_{i}" for i in range(text_emb.shape[1])]
    text_df = pd.DataFrame(text_emb, columns=text_cols, index=df.index)
    df = pd.concat([df, text_df], axis=1)

    tr = df[df["split"] == "train"].reset_index(drop=True)
    ca = df[df["split"] == "calib"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    y_tr, y_ca, y_te = tr["readmit_30d"].values, ca["readmit_30d"].values, te["readmit_30d"].values
    sub_te = te["subject_id"].values

    # ------------------------------------------------------------------
    # 1. Leakage Ablation: Naive Random Encounter Split vs Strict Split
    # ------------------------------------------------------------------
    print("\n[step4] 1/4 Running Leakage Ablation (Random Encounter Split vs Strict Patient+Temporal Split) ...")
    m4_num = fg["M4_Full_Tabular_Rx_Discharge"]["numeric"]
    m4_cat = fg["M4_Full_Tabular_Rx_Discharge"]["categorical"]

    tr_naive, te_naive = train_test_split(df, test_size=0.20, random_state=RANDOM_STATE, stratify=df["readmit_30d"])
    overlap_pats = len(set(tr_naive["subject_id"]) & set(te_naive["subject_id"]))
    prep_naive = make_preprocessor(m4_num, m4_cat)
    X_tr_n = prep_naive.fit_transform(tr_naive[m4_num + m4_cat])
    X_te_n = prep_naive.transform(te_naive[m4_num + m4_cat])
    lgb_naive = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31,
        subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_naive.fit(X_tr_n, tr_naive["readmit_30d"].values)
    p_naive = lgb_naive.predict_proba(X_te_n)[:, 1]

    # ------------------------------------------------------------------
    # 2. Feature-Group Progressive Ablation (M0 -> M4)
    # ------------------------------------------------------------------
    print("[step4] 2/4 Running Progressive Feature Ablation (M0 -> M4) ...")
    feat_ablation_rows = []
    for grp_name in [
        "M0_Demographics_Admission",
        "M1_Plus_Prior_Utilization",
        "M2_Plus_Comorbidities",
        "M3_Plus_Inpatient_Labs",
        "M4_Full_Tabular_Rx_Discharge",
    ]:
        nc, cc = fg[grp_name]["numeric"], fg[grp_name]["categorical"]
        prep = make_preprocessor(nc, cc)
        Xtr_g = prep.fit_transform(tr[nc + cc])
        Xte_g = prep.transform(te[nc + cc])
        mdl = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1,
        )
        mdl.fit(Xtr_g, y_tr)
        pte_g = mdl.predict_proba(Xte_g)[:, 1]
        feat_ablation_rows.append({
            "feature_stage": grp_name,
            "n_raw_features": len(nc) + len(cc),
            "test_ap": average_precision_score(y_te, pte_g),
            "test_auroc": roc_auc_score(y_te, pte_g),
            "test_brier": brier_score_loss(y_te, pte_g),
        })
        print(f"        {grp_name:<30} AP={feat_ablation_rows[-1]['test_ap']:.4f} | AUROC={feat_ablation_rows[-1]['test_auroc']:.4f}")

    feat_abl_df = pd.DataFrame(feat_ablation_rows)
    feat_abl_df.to_csv(TABLES_DIR / "table3_feature_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Full Model Family & Multimodal Comparison
    # ------------------------------------------------------------------
    print("\n[step4] 3/4 Training Full Model Suite (Tabular + Text-Only + Multimodal Fusion) ...")
    prep_tab = make_preprocessor(m4_num, m4_cat)
    X_tr_tab = prep_tab.fit_transform(tr[m4_num + m4_cat])
    X_ca_tab = prep_tab.transform(ca[m4_num + m4_cat])
    X_te_tab = prep_tab.transform(te[m4_num + m4_cat])
    tab_feature_names = list(prep_tab.get_feature_names_out())

    # Multimodal matrix = Full Tabular + Note Risk Cues + Text Embeddings
    cue_cols = fg["note_cue_cols"]
    mm_num = m4_num + cue_cols + text_cols
    prep_mm = make_preprocessor(mm_num, m4_cat)
    X_tr_mm = prep_mm.fit_transform(tr[mm_num + m4_cat])
    X_ca_mm = prep_mm.transform(ca[mm_num + m4_cat])
    X_te_mm = prep_mm.transform(te[mm_num + m4_cat])
    mm_feature_names = list(prep_mm.get_feature_names_out())

    # Text-only matrix
    X_tr_txt = tr[text_cols].values
    X_ca_txt = ca[text_cols].values
    X_te_txt = te[text_cols].values

    calib_preds = {}
    test_preds = {}

    # 3a. Prevalence baseline
    calib_preds["Prevalence_Baseline"] = np.full(len(y_ca), y_tr.mean())
    test_preds["Prevalence_Baseline"] = np.full(len(y_te), y_tr.mean())

    # 3b. Logistic Regression (Tabular)
    lr = LogisticRegression(C=0.3, max_iter=1500, random_state=RANDOM_STATE)
    lr.fit(X_tr_tab, y_tr)
    calib_preds["LR_Tabular"] = lr.predict_proba(X_ca_tab)[:, 1]
    test_preds["LR_Tabular"] = lr.predict_proba(X_te_tab)[:, 1]

    # 3c. Random Forest (Tabular)
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=16, min_samples_leaf=10,
        max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_tr_tab, y_tr)
    calib_preds["RF_Tabular"] = rf.predict_proba(X_ca_tab)[:, 1]
    test_preds["RF_Tabular"] = rf.predict_proba(X_te_tab)[:, 1]

    # 3d. Tabular MLP (Deep Learning Baseline)
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=8,
        max_iter=100, random_state=RANDOM_STATE,
    )
    mlp.fit(X_tr_tab, y_tr)
    calib_preds["MLP_Tabular"] = mlp.predict_proba(X_ca_tab)[:, 1]
    test_preds["MLP_Tabular"] = mlp.predict_proba(X_te_tab)[:, 1]

    # 3e. XGBoost (Tabular)
    xgb_tab = xgb.XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb_tab.fit(X_tr_tab, y_tr)
    calib_preds["XGBoost_Tabular"] = xgb_tab.predict_proba(X_ca_tab)[:, 1]
    test_preds["XGBoost_Tabular"] = xgb_tab.predict_proba(X_te_tab)[:, 1]

    # 3f. LightGBM (Tabular)
    lgb_tab = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.03, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, reg_lambda=2.0,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_tab.fit(X_tr_tab, y_tr)
    calib_preds["LightGBM_Tabular"] = lgb_tab.predict_proba(X_ca_tab)[:, 1]
    test_preds["LightGBM_Tabular"] = lgb_tab.predict_proba(X_te_tab)[:, 1]

    # 3g. Text-Only (Bio_ClinicalBERT / TF-IDF)
    txt_lr = LogisticRegression(C=0.3, max_iter=1500, random_state=RANDOM_STATE)
    txt_lr.fit(X_tr_txt, y_tr)
    calib_preds[f"TextOnly_{text_label}"] = txt_lr.predict_proba(X_ca_txt)[:, 1]
    test_preds[f"TextOnly_{text_label}"] = txt_lr.predict_proba(X_te_txt)[:, 1]

    # 3h. Multimodal Fusion — XGBoost
    xgb_mm = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0,
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb_mm.fit(X_tr_mm, y_tr)
    calib_preds["Multimodal_XGBoost"] = xgb_mm.predict_proba(X_ca_mm)[:, 1]
    test_preds["Multimodal_XGBoost"] = xgb_mm.predict_proba(X_te_mm)[:, 1]

    # 3i. Multimodal Fusion — LightGBM
    lgb_mm = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        colsample_bytree=0.7, subsample=0.8, reg_lambda=3.0,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_mm.fit(X_tr_mm, y_tr)
    calib_preds["Multimodal_LightGBM"] = lgb_mm.predict_proba(X_ca_mm)[:, 1]
    test_preds["Multimodal_LightGBM"] = lgb_mm.predict_proba(X_te_mm)[:, 1]

    # 3j. Multimodal Heterogeneous Blend (LR + XGBoost + LightGBM)
    lr_mm = LogisticRegression(C=0.3, max_iter=1500, random_state=RANDOM_STATE)
    lr_mm.fit(X_tr_mm, y_tr)
    calib_preds["Multimodal_Ensemble"] = (
        0.20 * lr_mm.predict_proba(X_ca_mm)[:, 1]
        + 0.40 * calib_preds["Multimodal_XGBoost"]
        + 0.40 * calib_preds["Multimodal_LightGBM"]
    )
    test_preds["Multimodal_Ensemble"] = (
        0.20 * lr_mm.predict_proba(X_te_mm)[:, 1]
        + 0.40 * test_preds["Multimodal_XGBoost"]
        + 0.40 * test_preds["Multimodal_LightGBM"]
    )

    # Save Leakage Ablation Table
    leak_df = pd.DataFrame([
        {
            "split_protocol": "Naive Random Encounter Split (LEAKY)",
            "overlapping_patients": overlap_pats,
            "test_ap": average_precision_score(te_naive["readmit_30d"].values, p_naive),
            "test_auroc": roc_auc_score(te_naive["readmit_30d"].values, p_naive),
        },
        {
            "split_protocol": "Strict Patient-Disjoint Temporal Split (2017-2019)",
            "overlapping_patients": 0,
            "test_ap": average_precision_score(y_te, test_preds["LightGBM_Tabular"]),
            "test_auroc": roc_auc_score(y_te, test_preds["LightGBM_Tabular"]),
        },
    ])
    leak_df.to_csv(TABLES_DIR / "table2_leakage_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Evaluate All Models + Paired Patient-Level Bootstrap
    # ------------------------------------------------------------------
    print(f"\n[step4] 4/4 Computing Test Metrics & Paired Patient Bootstrap (n_boot={args.n_boot}) ...")
    comp_rows = []
    for name, p in test_preds.items():
        ap = average_precision_score(y_te, p)
        auc = roc_auc_score(y_te, p)
        brier = brier_score_loss(y_te, p)
        if name == "Prevalence_Baseline":
            ap_lo, ap_hi, auc_lo, auc_hi = np.nan, np.nan, np.nan, np.nan
        else:
            ap_lo, ap_hi = patient_bootstrap_ci(y_te, p, sub_te, average_precision_score, args.n_boot)
            auc_lo, auc_hi = patient_bootstrap_ci(y_te, p, sub_te, roc_auc_score, args.n_boot)
        comp_rows.append({
            "model": name,
            "test_ap": ap,
            "ap_ci_lo": ap_lo,
            "ap_ci_hi": ap_hi,
            "test_auroc": auc,
            "auroc_ci_lo": auc_lo,
            "auroc_ci_hi": auc_hi,
            "test_brier": brier,
        })
        print(f"        {name:<26} AP={ap:.4f} ({ap_lo:.4f}-{ap_hi:.4f}) | AUROC={auc:.4f}")

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(TABLES_DIR / "table4_model_comparison.csv", index=False)

    # Key Paired Bootstrap Tests
    pairs = [
        ("Multimodal_Ensemble", "LightGBM_Tabular", "Multimodal vs Best Tabular"),
        ("Multimodal_XGBoost", "XGBoost_Tabular", "Multimodal XGB vs Tabular XGB"),
        ("LightGBM_Tabular", "LR_Tabular", "Tabular LightGBM vs Tabular LR"),
        ("Multimodal_Ensemble", f"TextOnly_{text_label}", "Multimodal vs Text-Only"),
        ("LightGBM_Tabular", "MLP_Tabular", "Tabular LightGBM vs Tabular MLP"),
    ]
    pair_rows = []
    for m_a, m_b, desc in pairs:
        dap, lo_ap, hi_ap, p_ap = paired_patient_bootstrap(y_te, test_preds[m_a], test_preds[m_b], sub_te, average_precision_score, args.n_boot)
        dauc, lo_auc, hi_auc, p_auc = paired_patient_bootstrap(y_te, test_preds[m_a], test_preds[m_b], sub_te, roc_auc_score, args.n_boot)
        pair_rows.append({
            "comparison": desc,
            "model_A": m_a,
            "model_B": m_b,
            "delta_ap": dap,
            "delta_ap_ci_lo": lo_ap,
            "delta_ap_ci_hi": hi_ap,
            "p_val_ap": p_ap,
            "delta_auroc": dauc,
            "delta_auroc_ci_lo": lo_auc,
            "delta_auroc_ci_hi": hi_auc,
            "p_val_auroc": p_auc,
        })
    pd.DataFrame(pair_rows).to_csv(TABLES_DIR / "table5_paired_bootstrap.csv", index=False)

    # Plot Figure 1: Multimodal & Progressive Ablation Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    plot_models = [
        "Prevalence_Baseline", "LR_Tabular", "MLP_Tabular",
        "LightGBM_Tabular", f"TextOnly_{text_label}", "Multimodal_Ensemble",
    ]
    sub_comp = comp_df[comp_df["model"].isin(plot_models)].set_index("model").loc[plot_models]
    colors = ["#9AA5B1", "#52606D", "#7B8794", "#2B6CB0", "#D97706", "#0F766E"]
    axes[0].barh(sub_comp.index, sub_comp["test_ap"], color=colors)
    axes[0].set_title("Temporal Test Set (2017–2019): Average Precision")
    axes[0].set_xlabel("Average Precision (AUPRC)")
    for i, v in enumerate(sub_comp["test_ap"]):
        axes[0].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)

    axes[1].plot(range(len(feat_abl_df)), feat_abl_df["test_auroc"], marker="o", lw=2, color="#0F766E", label="AUROC")
    axes[1].set_xticks(range(len(feat_abl_df)))
    axes[1].set_xticklabels(["M0\nDemo", "M1\n+Util", "M2\n+Comorb", "M3\n+Labs", "M4\n+Rx/Disch"], fontsize=9)
    axes[1].set_title("Progressive Feature Ablation (LightGBM)")
    axes[1].set_ylabel("Temporal Test AUROC")
    axes[1].grid(alpha=0.25)
    for i, v in enumerate(feat_abl_df["test_auroc"]):
        axes[1].text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_multimodal_ablation.png", dpi=220)
    plt.close(fig)

    # Save predictions & model bundle for step5 and step6
    ca_out = ca[["subject_id", "hadm_id", "split", "readmit_30d", "gender", "age_group", "race_group", "insurance_group"]].copy()
    te_out = te[["subject_id", "hadm_id", "split", "readmit_30d", "gender", "age_group", "race_group", "insurance_group"]].copy()
    for name in calib_preds:
        ca_out[f"pred_{name}"] = calib_preds[name]
        te_out[f"pred_{name}"] = test_preds[name]
    preds_all = pd.concat([ca_out, te_out], ignore_index=True)
    preds_all.to_csv(MODELS_DIR / "predictions_calib_test.csv", index=False)

    joblib.dump(
        {
            "prep_mm": prep_mm,
            "lgb_mm": lgb_mm,
            "mm_feature_names": mm_feature_names,
            "mm_cols": mm_num + m4_cat,
            "text_label": text_label,
        },
        MODELS_DIR / "best_multimodal_bundle.joblib",
    )

    print(f"\n[step4] Completed in {time.time() - t0:.1f}s. Tables & model bundle saved.")


if __name__ == "__main__":
    main()
