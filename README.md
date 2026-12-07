# Reliable 30-Day Readmission Risk Prediction for Patients with Diabetes (MIMIC-IV Multimodal + Triage Agent)

**Course:** SDSC 6018 — Healthcare Data Analytics (2026/2027 Fall)  
**Group 24:** Zixuan YAO, Zeyuan ZU, Ningke, HE Zijiu

## Project Overview

This repository implements a reproducible, end-to-end multimodal clinical ML pipeline and Human-in-the-Loop discharge triage agent built on **MIMIC-IV v3.1** (structured EHR) and **MIMIC-IV-Note v2.2** (physician discharge summaries). Rather than chasing raw accuracy on an outdated tabular dataset, we evaluate and engineer **clinical reliability** across four pillars:

1. **Strict Validity & Anti-Leakage:** Patient-disjoint + temporal split (`2008–2013` train, `2014–2016` calibration, `2017–2019` future test), quantified against a naive leakage ablation.
2. **Multimodal Progressive Ablation:** Structured clinical features (demographics, prior utilization, comorbidities, labs, diabetes medications) fused with `Bio_ClinicalBERT` discharge-summary embeddings, verified via paired patient-level bootstrap.
3. **Calibration, Clinical/Economic Utility & Fairness:** Unregularized calibration-in-the-large (fixed slope = 1), Platt vs. Isotonic comparison, Decision Curve Analysis (DCA) + Hospital ROI, subgroup fairness auditing + group-specific recalibration, and conformal/selective abstention.
4. **Human-in-the-Loop Discharge Triage Agent:** Translates calibrated probabilities, uncertainty flags, SHAP drivers, and discharge-note social/clinical risk cues into structured follow-up recommendations with automated success/failure case auditing.

## Folder Structure

```text
mimic_readmission_project/
├── config.py                          # Centralized paths, verified lab itemids, split rules
├── requirements.txt                   # Python dependencies for Steps 2-6
├── step1_build_cohort.py              # [Stdlib-only] Stream .csv.gz -> clean DM cohort + labs + rx + note sections
├── step2_feature_engineering.py       # Progressive feature groups (M0-M4) + leakage ablation split
├── step3_extract_text_embeddings.py   # Bio_ClinicalBERT embeddings (GPU/MPS/CPU) + SVD + TF-IDF baseline
├── step4_train_and_ablation.py        # LR, RF, XGBoost, LightGBM, MLP, Text-Only, Multimodal Fusion + Paired Bootstrap
├── step5_reliability_and_utility.py   # Calibration, Subgroup Mitigation, DCA/ROI, Selective Abstention, SHAP, FN Error Analysis
├── step6_discharge_triage_agent.py    # Human-in-the-Loop Triage Agent + Case Study & Faithfulness Audit
├── data_processed/                    # Clean intermediate CSV/NPZ files (original .csv.gz files stay untouched)
└── outputs/
    ├── tables/                        # All CSV & Markdown tables
    ├── figures/                       # All publication-grade PNG figures
    ├── models/                        # Saved models, calibrators, and test predictions
    └── agent_cases/                   # Generated triage cards & case evaluations
```

## Quick Start

> **Important:** Do **not** manually unzip the raw `.csv.gz` MIMIC-IV files. `step1_build_cohort.py` streams them directly in compressed form using only the Python standard library.

```bash
# Step 1: Run locally (zero external packages required; takes ~3-8 minutes)
python3 step1_build_cohort.py

# Step 2-6: Run in a Python venv or Google Colab (GPU recommended for Step 3)
pip install -r requirements.txt
python step2_feature_engineering.py
python step3_extract_text_embeddings.py          # Add --fast-tfidf for instant CPU baseline
python step4_train_and_ablation.py
python step5_reliability_and_utility.py
python step6_discharge_triage_agent.py
```

## Repository data policy

This repository contains source code and documentation only. MIMIC-IV source files, processed patient-level data, embeddings, model outputs, predictions, and generated case studies are excluded from Git. Obtain MIMIC-IV and MIMIC-IV-Note through their authorized access channels, place the raw datasets in the paths expected by `config.py`, and regenerate outputs locally. Do not commit patient-level derivatives or discharge-note excerpts.
