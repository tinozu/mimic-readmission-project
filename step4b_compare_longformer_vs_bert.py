#!/usr/bin/env python3
"""
step4b_compare_longformer_vs_bert.py — Apples-to-apples ablation comparing
regex-sliced Bio_ClinicalBERT (256 tokens) against full-note Clinical-Longformer
(4,096 tokens) on the exact same 2017-2019 patient-disjoint temporal test set.

What this script does:
  1. Loads data_processed/features_tabular.csv, text_clinicalbert_pca.npz,
     and text_longformer_4096_pca64.npz (optionally --pca-dim 128).
  2. Trains identical Text-Only, Multimodal XGBoost, Multimodal LightGBM,
     and Multimodal Ensemble models using the exact hyperparameters from step4.
  3. Runs paired patient-clustered bootstrap (default 1,000 resamples) testing:
       - Longformer_4096_Ensemble vs Bio_ClinicalBERT_256_Ensemble
       - Longformer_4096_Ensemble vs LightGBM_Tabular
       - Longformer_4096_TextOnly vs Bio_ClinicalBERT_256_TextOnly
  4. Saves dedicated comparison tables without overwriting any original step4 files:
       - outputs/tables/table4b_bert256_vs_longformer4096.csv
       - outputs/tables/table5b_longformer_paired_bootstrap.csv
       - outputs/models/predictions_longformer_calib_test.csv
"""

from __future__ import annotations

import argparse
import json
import time
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb
import xgboost as xgb

from config import DATA_PROCESSED_DIR, MODELS_DIR, RANDOM_STATE, TABLES_DIR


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


def patient_bootstrap_ci(y, p, subjects, metric_fn, n_boot=1000, seed=RANDOM_STATE):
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


def load_npz_aligned(path, hadm_ids) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing embedding file: {path}")
    npz = np.load(path)
    emb_df = pd.DataFrame(npz["embeddings"], index=npz["hadm_id"])
    return emb_df.loc[hadm_ids].values.astype(np.float32)


def train_multimodal_suite(tr, ca, te, m4_num, m4_cat, cue_cols, emb_cols, prefix: str):
    y_tr = tr["readmit_30d"].values
    mm_num = m4_num + cue_cols + emb_cols
    prep = make_preprocessor(mm_num, m4_cat)
    X_tr = prep.fit_transform(tr[mm_num + m4_cat])
    X_ca = prep.transform(ca[mm_num + m4_cat])
    X_te = prep.transform(te[mm_num + m4_cat])

    cal_p, te_p = {}, {}

    txt_lr = LogisticRegression(C=0.3, max_iter=1500, random_state=RANDOM_STATE)
    txt_lr.fit(tr[emb_cols].values, y_tr)
    cal_p[f"{prefix}_TextOnly"] = txt_lr.predict_proba(ca[emb_cols].values)[:, 1]
    te_p[f"{prefix}_TextOnly"] = txt_lr.predict_proba(te[emb_cols].values)[:, 1]

    xgb_mm = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0,
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
    )
    xgb_mm.fit(X_tr, y_tr)
    cal_p[f"{prefix}_XGBoost"] = xgb_mm.predict_proba(X_ca)[:, 1]
    te_p[f"{prefix}_XGBoost"] = xgb_mm.predict_proba(X_te)[:, 1]

    lgb_mm = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        colsample_bytree=0.7, subsample=0.8, reg_lambda=3.0,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_mm.fit(X_tr, y_tr)
    cal_p[f"{prefix}_LightGBM"] = lgb_mm.predict_proba(X_ca)[:, 1]
    te_p[f"{prefix}_LightGBM"] = lgb_mm.predict_proba(X_te)[:, 1]

    lr_mm = LogisticRegression(C=0.3, max_iter=1500, random_state=RANDOM_STATE)
    lr_mm.fit(X_tr, y_tr)
    cal_p[f"{prefix}_Ensemble"] = (
        0.20 * lr_mm.predict_proba(X_ca)[:, 1]
        + 0.40 * cal_p[f"{prefix}_XGBoost"]
        + 0.40 * cal_p[f"{prefix}_LightGBM"]
    )
    te_p[f"{prefix}_Ensemble"] = (
        0.20 * lr_mm.predict_proba(X_te)[:, 1]
        + 0.40 * te_p[f"{prefix}_XGBoost"]
        + 0.40 * te_p[f"{prefix}_LightGBM"]
    )
    return cal_p, te_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Bio_ClinicalBERT (256) vs Clinical-Longformer (4096).")
    parser.add_argument("--pca-dim", type=int, default=64, choices=[64, 128])
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    t0 = time.time()

    df = pd.read_csv(DATA_PROCESSED_DIR / "features_tabular.csv", low_memory=False)
    with open(DATA_PROCESSED_DIR / "feature_groups.json", encoding="utf-8") as f:
        fg = json.load(f)

    hadms = df["hadm_id"].values
    bert_emb = load_npz_aligned(DATA_PROCESSED_DIR / "text_clinicalbert_pca.npz", hadms)
    lf_path = DATA_PROCESSED_DIR / f"text_longformer_4096_pca{args.pca_dim}.npz"
    lf_emb = load_npz_aligned(lf_path, hadms)
    print(f"[step4b] Loaded BERT256={bert_emb.shape} & Longformer4096={lf_emb.shape}")

    bert_cols = [f"bert_{i}" for i in range(bert_emb.shape[1])]
    lf_cols = [f"lf_{i}" for i in range(lf_emb.shape[1])]
    df = pd.concat(
        [
            df,
            pd.DataFrame(bert_emb, columns=bert_cols, index=df.index),
            pd.DataFrame(lf_emb, columns=lf_cols, index=df.index),
        ],
        axis=1,
    )

    tr = df[df["split"] == "train"].reset_index(drop=True)
    ca = df[df["split"] == "calib"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    y_tr, y_te, sub_te = tr["readmit_30d"].values, te["readmit_30d"].values, te["subject_id"].values

    m4_num = fg["M4_Full_Tabular_Rx_Discharge"]["numeric"]
    m4_cat = fg["M4_Full_Tabular_Rx_Discharge"]["categorical"]
    cue_cols = fg["note_cue_cols"]

    # Tabular reference (LightGBM)
    prep_tab = make_preprocessor(m4_num, m4_cat)
    X_tr_tab = prep_tab.fit_transform(tr[m4_num + m4_cat])
    X_ca_tab = prep_tab.transform(ca[m4_num + m4_cat])
    X_te_tab = prep_tab.transform(te[m4_num + m4_cat])
    lgb_tab = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.03, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, reg_lambda=2.0,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_tab.fit(X_tr_tab, y_tr)

    calib_preds = {"Tabular_LightGBM": lgb_tab.predict_proba(X_ca_tab)[:, 1]}
    test_preds = {"Tabular_LightGBM": lgb_tab.predict_proba(X_te_tab)[:, 1]}

    print("[step4b] Training Bio_ClinicalBERT (256-tok regex) multimodal suite ...")
    c_b, t_b = train_multimodal_suite(tr, ca, te, m4_num, m4_cat, cue_cols, bert_cols, "BERT256")
    calib_preds.update(c_b)
    test_preds.update(t_b)

    print(f"[step4b] Training Clinical-Longformer (4096-tok full note, PCA-{args.pca_dim}) multimodal suite ...")
    c_l, t_l = train_multimodal_suite(tr, ca, te, m4_num, m4_cat, cue_cols, lf_cols, "Longformer4096")
    calib_preds.update(c_l)
    test_preds.update(t_l)

    print(f"\n[step4b] Evaluating with {args.n_boot} patient-clustered bootstrap resamples ...")
    rows = []
    for name, p in test_preds.items():
        ap = average_precision_score(y_te, p)
        auc = roc_auc_score(y_te, p)
        brier = brier_score_loss(y_te, p)
        ap_lo, ap_hi = patient_bootstrap_ci(y_te, p, sub_te, average_precision_score, args.n_boot)
        auc_lo, auc_hi = patient_bootstrap_ci(y_te, p, sub_te, roc_auc_score, args.n_boot)
        rows.append({
            "model": name,
            "test_ap": ap, "ap_ci_lo": ap_lo, "ap_ci_hi": ap_hi,
            "test_auroc": auc, "auroc_ci_lo": auc_lo, "auroc_ci_hi": auc_hi,
            "test_brier": brier,
        })
        print(f"         {name:<26} AP={ap:.4f} ({ap_lo:.4f}-{ap_hi:.4f}) | AUROC={auc:.4f} ({auc_lo:.4f}-{auc_hi:.4f})")

    pd.DataFrame(rows).to_csv(TABLES_DIR / "table4b_bert256_vs_longformer4096.csv", index=False)

    pairs = [
        ("Longformer4096_Ensemble", "BERT256_Ensemble", "Longformer-4096 vs BERT-256 (Ensemble)"),
        ("Longformer4096_TextOnly", "BERT256_TextOnly", "Longformer-4096 vs BERT-256 (Text-Only)"),
        ("Longformer4096_Ensemble", "Tabular_LightGBM", "Longformer-4096 Ensemble vs Tabular LightGBM"),
    ]
    pair_rows = []
    print("\n[step4b] Paired Patient Bootstrap Comparisons:")
    for m_a, m_b, desc in pairs:
        dap, lo_ap, hi_ap, p_ap = paired_patient_bootstrap(y_te, test_preds[m_a], test_preds[m_b], sub_te, average_precision_score, args.n_boot)
        dauc, lo_auc, hi_auc, p_auc = paired_patient_bootstrap(y_te, test_preds[m_a], test_preds[m_b], sub_te, roc_auc_score, args.n_boot)
        pair_rows.append({
            "comparison": desc, "model_A": m_a, "model_B": m_b,
            "delta_ap": dap, "delta_ap_ci_lo": lo_ap, "delta_ap_ci_hi": hi_ap, "p_val_ap": p_ap,
            "delta_auroc": dauc, "delta_auroc_ci_lo": lo_auc, "delta_auroc_ci_hi": hi_auc, "p_val_auroc": p_auc,
        })
        print(f"         {desc:<44} dAP={dap:+.4f} (p={p_ap:.3f}) | dAUROC={dauc:+.4f} (p={p_auc:.3f})")

    pd.DataFrame(pair_rows).to_csv(TABLES_DIR / "table5b_longformer_paired_bootstrap.csv", index=False)

    # Save Longformer calib/test predictions for optional downstream calibration check
    ca_out = ca[["subject_id", "hadm_id", "split", "readmit_30d", "gender", "age_group", "race_group", "insurance_group"]].copy()
    te_out = te[["subject_id", "hadm_id", "split", "readmit_30d", "gender", "age_group", "race_group", "insurance_group"]].copy()
    for name in calib_preds:
        ca_out[f"pred_{name}"] = calib_preds[name]
        te_out[f"pred_{name}"] = test_preds[name]
    pd.concat([ca_out, te_out], ignore_index=True).to_csv(MODELS_DIR / "predictions_longformer_calib_test.csv", index=False)

    print(f"\n[step4b] Completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
