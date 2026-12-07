#!/usr/bin/env python3
"""
step5_reliability_and_utility.py — Evaluate calibration (unregularized CITL &
slope), subgroup fairness + mitigation, clinical/economic utility (DCA & ROI),
selective prediction (abstention), SHAP explainability, and FN error analysis.

What this script does:
  1. Calibration Audit (Fixing the Regularized-Slope Confounding Bug):
       - Computes EXACT unregularized Calibration-in-the-Large (CITL, fixing
         slope = 1 via MLE), unregularized Calibration Slope, O/E Ratio, and ECE.
       - Compares Uncalibrated vs Platt (Sigmoid) vs Isotonic calibration fitted
         strictly on the 2014-2016 calibration partition.
  2. Subgroup Fairness Audit & Group-Specific Recalibration Mitigation:
       - Audits gender, age_group, race_group, and insurance_group with O/E
         ratio, CITL, AP, and AUROC.
       - Fits group-specific recalibration on the calibration split and verifies
         whether subgroup calibration error drops on the 2017-2019 test split.
  3. Clinical & Economic Utility (Course Week 4 Framework):
       - Decision Curve Analysis (DCA) comparing Treat All, Treat None, Raw RF,
         Calibrated LightGBM, and Calibrated Multimodal Ensemble.
       - Hospital ROI calculation under US Medicare HRRP readmission cost
         ($16,300) vs follow-up intervention cost ($350).
  4. Selective Prediction / Abstention (Course Week 5 Uncertainty Quantification):
       - Evaluates routing the most uncertain borderline patients (probabilities
         closest to the decision threshold) to manual clinician review, plotting
         automated-tier precision & accuracy vs coverage (60%-100%).
  5. SHAP Explainability & False-Negative (FN) Error Analysis:
       - Compares TP, FN, FP, and TN patient profiles at the top-15% operating
         point to uncover systematic blind spots (e.g., first-time admissions).

Inputs:
  - outputs/models/predictions_calib_test.csv
  - outputs/models/best_multimodal_bundle.joblib
  - data_processed/features_tabular.csv

Outputs:
  - outputs/tables/table6_calibration_comparison.csv
  - outputs/tables/table7_subgroup_mitigation.csv
  - outputs/tables/table8_selective_abstention.csv
  - outputs/tables/table9_error_analysis_tp_fn_fp.csv
  - outputs/tables/table10_economic_roi.csv
  - outputs/figures/fig2_calibration_and_dca.png
  - outputs/figures/fig3_selective_abstention.png
  - outputs/figures/fig4_shap_summary.png
  - outputs/models/test_calibrated_triage.csv
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from config import (
    AVG_READMISSION_COST_USD,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    FOLLOWUP_INTERVENTION_COST_USD,
    INTERVENTION_RELATIVE_RISK_REDUCTION,
    MODELS_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def exact_citl_and_slope(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Unregularized MLE Calibration-in-the-large (fixed slope=1), Slope, O/E, ECE."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    lp = logit(p)

    # 1. Exact CITL (fixed slope = 1): minimize log-loss over scalar intercept a
    res_citl = minimize(
        lambda a: np.mean(np.logaddexp(0.0, a[0] + lp) - y * (a[0] + lp)),
        x0=np.array([0.0]),
        method="BFGS",
    )
    citl = float(res_citl.x[0])

    # 2. Exact Calibration Slope (unregularized 2-param logistic recalibration)
    res_slope = minimize(
        lambda th: np.mean(np.logaddexp(0.0, th[0] + th[1] * lp) - y * (th[0] + th[1] * lp)),
        x0=np.array([0.0, 1.0]),
        method="BFGS",
    )
    slope = float(res_slope.x[1])

    # 3. O/E Ratio & 10-bin ECE
    oe_ratio = float(y.mean() / p.mean())
    bins = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    ece = 0.0
    for b in range(10):
        m = bins == b
        ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())

    return {
        "obs_rate": float(y.mean()),
        "mean_pred": float(p.mean()),
        "oe_ratio": oe_ratio,
        "citl_fixed_slope1": citl,
        "calib_slope": slope,
        "ece": float(ece),
        "brier": float(brier_score_loss(y, p)),
    }


def fit_platt(p_cal, y_cal):
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    lr.fit(logit(p_cal).reshape(-1, 1), y_cal)
    return lambda p: lr.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def fit_isotonic(p_cal, y_cal):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal, y_cal)
    return lambda p: np.clip(iso.predict(p), EPS, 1.0 - EPS)


def decision_curve_net_benefit(y, p, thresholds):
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    nbs = []
    for pt in thresholds:
        pred_pos = p >= pt
        tp = ((pred_pos) & (y == 1)).sum()
        fp = ((pred_pos) & (y == 0)).sum()
        nb = (tp / n) - (fp / n) * (pt / (1.0 - pt))
        nbs.append(nb)
    return np.array(nbs)


def main() -> None:
    preds = pd.read_csv(MODELS_DIR / "predictions_calib_test.csv")
    ca = preds[preds["split"] == "calib"].reset_index(drop=True)
    te = preds[preds["split"] == "test"].reset_index(drop=True)
    y_ca, y_te = ca["readmit_30d"].values, te["readmit_30d"].values

    # ------------------------------------------------------------------
    # 1. Calibration Audit: Raw vs Platt vs Isotonic
    # ------------------------------------------------------------------
    print("[step5] 1/5 Running Unregularized Calibration Audit (Platt vs Isotonic) ...")
    cal_rows = []
    calibrated_test = {}

    for model_name in ["LR_Tabular", "RF_Tabular", "LightGBM_Tabular", "Multimodal_Ensemble"]:
        col = f"pred_{model_name}"
        p_ca, p_te = ca[col].values, te[col].values

        platt_fn = fit_platt(p_ca, y_ca)
        iso_fn = fit_isotonic(p_ca, y_ca)

        for method, p_eval in [
            ("Raw", p_te),
            ("Platt_Sigmoid", platt_fn(p_te)),
            ("Isotonic", iso_fn(p_te)),
        ]:
            stats = exact_citl_and_slope(y_te, p_eval)
            cal_rows.append({"model": model_name, "calibration": method, **stats})
            if model_name == "Multimodal_Ensemble" and method == "Platt_Sigmoid":
                calibrated_test["Multimodal_Platt"] = p_eval
                cal_fn_final = platt_fn
            if model_name == "RF_Tabular" and method == "Raw":
                calibrated_test["RF_Raw"] = p_eval
            if model_name == "LightGBM_Tabular" and method == "Platt_Sigmoid":
                calibrated_test["LightGBM_Platt"] = p_eval

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(TABLES_DIR / "table6_calibration_comparison.csv", index=False)
    print(cal_df[["model", "calibration", "oe_ratio", "citl_fixed_slope1", "calib_slope", "ece"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Subgroup Fairness Audit + Group-Specific Recalibration Mitigation
    # ------------------------------------------------------------------
    print("\n[step5] 2/5 Running Subgroup Fairness Audit & Group-Specific Recalibration ...")
    p_ca_raw = ca["pred_Multimodal_Ensemble"].values
    p_te_global = calibrated_test["Multimodal_Platt"]

    sub_rows = []
    for var in ["gender", "age_group", "race_group", "insurance_group"]:
        for lvl in sorted(te[var].dropna().unique()):
            m_te = (te[var] == lvl).values
            m_ca = (ca[var] == lvl).values
            if m_te.sum() < 150 or y_te[m_te].sum() < 20:
                continue
            before = exact_citl_and_slope(y_te[m_te], p_te_global[m_te])
            # Fit group-specific recalibrator on calibration split if enough samples
            if m_ca.sum() >= 150 and y_ca[m_ca].sum() >= 20:
                grp_fn = fit_platt(p_ca_raw[m_ca], y_ca[m_ca])
                p_te_grp = grp_fn(te["pred_Multimodal_Ensemble"].values[m_te])
                after = exact_citl_and_slope(y_te[m_te], p_te_grp)
                after_citl, after_oe, after_ece = after["citl_fixed_slope1"], after["oe_ratio"], after["ece"]
            else:
                after_citl, after_oe, after_ece = np.nan, np.nan, np.nan

            sub_rows.append({
                "variable": var,
                "subgroup": lvl,
                "n_test": int(m_te.sum()),
                "events": int(y_te[m_te].sum()),
                "ap": average_precision_score(y_te[m_te], p_te_global[m_te]),
                "auroc": roc_auc_score(y_te[m_te], p_te_global[m_te]),
                "oe_before": before["oe_ratio"],
                "citl_before": before["citl_fixed_slope1"],
                "ece_before": before["ece"],
                "oe_after_group_cal": after_oe,
                "citl_after_group_cal": after_citl,
                "ece_after_group_cal": after_ece,
            })

    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(TABLES_DIR / "table7_subgroup_mitigation.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Clinical & Economic Utility (DCA + Hospital ROI)
    # ------------------------------------------------------------------
    print("[step5] 3/5 Computing Decision Curve Analysis (DCA) & Hospital Economic ROI ...")
    thresholds = np.linspace(0.05, 0.45, 41)
    nb_all = y_te.mean() - (1.0 - y_te.mean()) * (thresholds / (1.0 - thresholds))
    nb_rf_raw = decision_curve_net_benefit(y_te, calibrated_test["RF_Raw"], thresholds)
    nb_lgb = decision_curve_net_benefit(y_te, calibrated_test["LightGBM_Platt"], thresholds)
    nb_mm = decision_curve_net_benefit(y_te, p_te_global, thresholds)

    # Plot Figure 2: Reliability Diagram + DCA
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    axes[0].plot([0, 0.7], [0, 0.7], "k--", lw=1, label="Perfect calibration")
    for lbl, p_arr, col in [
        ("RF Raw", calibrated_test["RF_Raw"], "#C1491F"),
        ("LightGBM Calibrated", calibrated_test["LightGBM_Platt"], "#2B6CB0"),
        ("Multimodal Calibrated", p_te_global, "#0F766E"),
    ]:
        bins = pd.qcut(pd.Series(p_arr).rank(method="first"), 10, labels=False)
        mp = [p_arr[bins == b].mean() for b in range(10)]
        mo = [y_te[bins == b].mean() for b in range(10)]
        axes[0].plot(mp, mo, marker="o", lw=1.8, label=lbl, color=col)
    axes[0].set_xlabel("Mean predicted 30-day readmission probability")
    axes[0].set_ylabel("Observed readmission rate")
    axes[0].set_title("Reliability Diagram (Temporal Test 2017–2019)")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.25)

    axes[1].plot(thresholds, nb_all, "k:", lw=1.4, label="Treat All")
    axes[1].axhline(0.0, color="gray", ls="--", lw=1, label="Treat None")
    axes[1].plot(thresholds, nb_rf_raw, color="#C1491F", lw=1.6, label="RF Raw")
    axes[1].plot(thresholds, nb_lgb, color="#2B6CB0", lw=1.6, label="LightGBM Calibrated")
    axes[1].plot(thresholds, nb_mm, color="#0F766E", lw=2.2, label="Multimodal Calibrated")
    axes[1].set_ylim(-0.02, max(nb_mm.max(), 0.15) * 1.15)
    axes[1].set_xlabel("Clinical decision threshold probability")
    axes[1].set_ylabel("Net Benefit")
    axes[1].set_title("Decision Curve Analysis (Clinical Utility)")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_calibration_and_dca.png", dpi=220)
    plt.close(fig)

    # Economic ROI across top-K% follow-up capacities
    roi_rows = []
    for frac in [0.10, 0.15, 0.20, 0.30]:
        k = int(len(y_te) * frac)
        top_idx = np.argsort(-p_te_global)[:k]
        tp = int(y_te[top_idx].sum())
        prevented = tp * INTERVENTION_RELATIVE_RISK_REDUCTION
        gross_savings = prevented * AVG_READMISSION_COST_USD
        program_cost = k * FOLLOWUP_INTERVENTION_COST_USD
        net_savings = gross_savings - program_cost
        roi_pct = (net_savings / program_cost) * 100.0
        roi_rows.append({
            "capacity_top_pct": f"Top {int(frac*100)}%",
            "patients_contacted": k,
            "true_readmissions_captured": tp,
            "recall": tp / y_te.sum(),
            "precision": tp / k,
            "est_prevented_readmissions": round(prevented, 1),
            "program_cost_usd": round(program_cost, 0),
            "net_savings_usd": round(net_savings, 0),
            "roi_pct": round(roi_pct, 1),
        })
    pd.DataFrame(roi_rows).to_csv(TABLES_DIR / "table10_economic_roi.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Selective Prediction / Conformal Abstention (Human-in-the-Loop)
    # ------------------------------------------------------------------
    print("[step5] 4/5 Evaluating Selective Prediction (Abstention -> Clinician Review) ...")
    # Decision boundary at base rate (~0.23); uncertainty = proximity to decision boundary
    tau = float(y_ca.mean())
    confidence = np.abs(p_te_global - tau)
    sel_rows = []
    for cov in [1.00, 0.90, 0.85, 0.80, 0.70, 0.60]:
        k_keep = int(len(y_te) * cov)
        keep_idx = np.argsort(-confidence)[:k_keep]
        yk, pk = y_te[keep_idx], p_te_global[keep_idx]
        pred_hi = pk >= tau
        sel_rows.append({
            "automated_coverage": cov,
            "deferred_to_clinician": round(1.0 - cov, 2),
            "n_automated": k_keep,
            "automated_auroc": roc_auc_score(yk, pk),
            "automated_ap": average_precision_score(yk, pk),
            "high_risk_precision": float(yk[pred_hi].mean()) if pred_hi.sum() else np.nan,
            "low_risk_npv": float((1 - yk[~pred_hi]).mean()) if (~pred_hi).sum() else np.nan,
        })
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(TABLES_DIR / "table8_selective_abstention.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(sel_df["automated_coverage"] * 100, sel_df["automated_auroc"], marker="o", lw=2, color="#0F766E", label="Automated-tier AUROC")
    ax.plot(sel_df["automated_coverage"] * 100, sel_df["high_risk_precision"], marker="s", lw=2, color="#D97706", label="High-risk Precision")
    ax.invert_xaxis()
    ax.set_xlabel("Automated Triage Coverage (% of discharges; rest deferred to clinician)")
    ax.set_ylabel("Score")
    ax.set_title("Selective Prediction: Reliability Gain via Clinician Abstention")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_selective_abstention.png", dpi=220)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Error Analysis (TP / FN / FP / TN) + SHAP Global Summary
    # ------------------------------------------------------------------
    print("[step5] 5/5 Running False-Negative Error Analysis & SHAP Explainability ...")
    feat_full = pd.read_csv(DATA_PROCESSED_DIR / "features_tabular.csv", low_memory=False)
    te_feat = feat_full[feat_full["split"] == "test"].reset_index(drop=True)
    te_feat["p_cal"] = p_te_global
    te_feat["confidence"] = confidence

    # Assign 3-tier Human-in-the-Loop triage status (top 15% high-risk, bottom 15% uncertain deferred)
    hi_cut = float(np.quantile(p_te_global, 0.85))
    unc_cut = float(np.quantile(confidence, 0.15))

    def assign_triage(row):
        if row["confidence"] <= unc_cut:
            return "DEFER_CLINICIAN_REVIEW"
        if row["p_cal"] >= hi_cut:
            return "HIGH_RISK_PRIORITY_FOLLOWUP"
        return "STANDARD_DISCHARGE"

    te_feat["triage_action"] = te_feat.apply(assign_triage, axis=1)
    te_feat["top15_flag"] = (te_feat["p_cal"] >= hi_cut).astype(int)

    def outcome_bucket(r):
        if r["readmit_30d"] == 1 and r["top15_flag"] == 1:
            return "TP (Captured Readmission)"
        if r["readmit_30d"] == 1 and r["top15_flag"] == 0:
            return "FN (Missed Readmission)"
        if r["readmit_30d"] == 0 and r["top15_flag"] == 1:
            return "FP (False Alarm)"
        return "TN (Correct Low-Risk)"

    te_feat["error_bucket"] = te_feat.apply(outcome_bucket, axis=1)
    err_cols = [
        "age", "los_days", "prior_adm_total", "prior_adm_180d",
        "is_first_admission", "comorb_count", "num_unique_drugs",
        "lab_glucose_max", "lab_creatinine_last", "note_nonadherence", "p_cal",
    ]
    err_summary = te_feat.groupby("error_bucket")[err_cols].mean().reset_index()
    err_counts = te_feat["error_bucket"].value_counts().rename("n_admissions")
    err_summary = err_summary.merge(err_counts, left_on="error_bucket", right_index=True)
    err_summary.to_csv(TABLES_DIR / "table9_error_analysis_tp_fn_fp.csv", index=False)

    # Save enriched test table for step6 Agent
    te_feat.to_csv(MODELS_DIR / "test_calibrated_triage.csv", index=False)

    # SHAP on a 400-patient test sample
    try:
        import shap
        bundle = joblib.load(MODELS_DIR / "best_multimodal_bundle.joblib")
        prep_mm, lgb_mm = bundle["prep_mm"], bundle["lgb_mm"]
        mm_names, mm_cols = bundle["mm_feature_names"], bundle["mm_cols"]

        # Re-attach text embeddings for SHAP transform
        bert_path = DATA_PROCESSED_DIR / "text_clinicalbert_pca.npz"
        txt_npz = np.load(bert_path if bert_path.exists() else DATA_PROCESSED_DIR / "text_tfidf_svd.npz")
        emb_df = pd.DataFrame(txt_npz["embeddings"], index=txt_npz["hadm_id"])
        txt_aligned = emb_df.loc[te_feat["hadm_id"].values].values.astype(np.float32)
        txt_part = pd.DataFrame(txt_aligned, columns=[f"txt_{i}" for i in range(txt_aligned.shape[1])], index=te_feat.index)
        te_mm_df = pd.concat([te_feat, txt_part], axis=1)

        rng = np.random.default_rng(RANDOM_STATE)
        s_idx = rng.choice(len(te_mm_df), size=min(400, len(te_mm_df)), replace=False)
        X_s = prep_mm.transform(te_mm_df.iloc[s_idx][mm_cols])
        explainer = shap.TreeExplainer(lgb_mm)
        sv = explainer.shap_values(X_s)
        if isinstance(sv, list):
            sv = sv[1]

        fig = plt.figure(figsize=(8.0, 6.2))
        shap.summary_plot(sv, X_s, feature_names=mm_names, max_display=15, show=False)
        plt.title("SHAP Global Feature Impact — Multimodal LightGBM (Temporal Test)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "fig4_shap_summary.png", dpi=220)
        plt.close(fig)
        print("        Saved fig4_shap_summary.png")
    except Exception as e:
        print(f"        [warning] SHAP skipped: {e}")

    print("[step5] All reliability, fairness, DCA/ROI, abstention, and error analysis outputs saved.")


if __name__ == "__main__":
    main()
