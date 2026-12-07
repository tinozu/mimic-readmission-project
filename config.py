"""
config.py — Centralized configuration for the MIMIC-IV Diabetes 30-Day Readmission Project.

Defines all directory paths, MIMIC-IV v3.1 / MIMIC-IV-Note v2.2 source files,
verified clinical lab itemids, temporal/patient split rules, and modeling constants
so every pipeline step (step1_ through step6_) stays strictly consistent and reproducible.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent  # Place MIMIC source directories alongside this project

MIMIC_HOSP_DIR = WORKSPACE_ROOT / "mimic-iv-3.1" / "hosp"
MIMIC_NOTE_DIR = WORKSPACE_ROOT / "mimic-iv-note-2.2" / "note"

DATA_PROCESSED_DIR = PROJECT_ROOT / "data_processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TABLES_DIR = OUTPUTS_DIR / "tables"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
AGENT_CASES_DIR = OUTPUTS_DIR / "agent_cases"

for _d in [DATA_PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, MODELS_DIR, AGENT_CASES_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility & Cohort Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 20240024
READMISSION_WINDOW_DAYS = 30

# Temporal + Patient-disjoint split by patient's earliest anchor_year_group
# Note: mimic-iv-note-2.2 covers 2008-2019; 2020-2022 is reserved as a
# structured-only future drift check if needed.
TRAIN_YEAR_GROUPS = {"2008 - 2010", "2011 - 2013"}
CALIB_YEAR_GROUPS = {"2014 - 2016"}
TEST_YEAR_GROUPS = {"2017 - 2019"}

# ---------------------------------------------------------------------------
# Verified MIMIC-IV v3.1 Blood Lab ItemIDs (from d_labitems.csv.gz)
# ---------------------------------------------------------------------------
LAB_ITEMIDS = {
    "glucose": {"50931", "50809", "52569"},
    "hba1c": {"50852"},
    "creatinine": {"50912", "52546"},
    "bun": {"51006", "52647"},
    "sodium": {"50983", "52623"},
    "potassium": {"50971", "52610"},
    "hemoglobin": {"51222", "50811", "51640"},
    "wbc": {"51301", "51755", "51756"},
}

ITEMID_TO_LAB = {
    itemid: lab_name
    for lab_name, ids in LAB_ITEMIDS.items()
    for itemid in ids
}

# Key diabetes medication substrings (lowercased) in prescriptions.csv.gz
DIABETES_DRUG_PATTERNS = {
    "insulin": ("insulin", "glargine", "lispro", "aspart", "detemir", "degludec", "humalog", "novolog", "lantus"),
    "metformin": ("metformin",),
    "sulfonylurea": ("glipizide", "glyburide", "glimepiride"),
    "sglt2_or_glp1": ("empagliflozin", "dapagliflozin", "canagliflozin", "liraglutide", "semaglutide", "dulaglutide", "exenatide"),
    "dpp4_or_tzd": ("sitagliptin", "linagliptin", "saxagliptin", "pioglitazone", "rosiglitazone"),
}

# Target sections to extract from discharge summaries (mimic-iv-note-2.2)
DISCHARGE_SECTIONS = [
    "Brief Hospital Course",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
    "Social History",
    "Discharge Diagnosis",
]

# Clinical & Economic Utility Assumptions (US Medicare HRRP context)
AVG_READMISSION_COST_USD = 16300.0
FOLLOWUP_INTERVENTION_COST_USD = 350.0
INTERVENTION_RELATIVE_RISK_REDUCTION = 0.20  # Conservative 20% reduction in preventable readmissions
