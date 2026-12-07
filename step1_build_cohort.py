#!/usr/bin/env python3
"""
step1_build_cohort.py — Stream raw MIMIC-IV v3.1 & MIMIC-IV-Note v2.2 (.csv.gz)
files to construct a clean, leakage-free diabetes 30-day readmission cohort.

What this script does:
  1. Identifies all hospital admissions with a diabetes diagnosis (ICD-9 250.*
     or ICD-10 E08-E13) and computes comorbidity burden (diagnosis count + key
     comorbidity flags such as heart failure, renal disease, hypertension).
  2. Excludes in-hospital deaths and hospice discharges, computes exact 30-day
     all-cause readmission labels and prior inpatient utilization counts
     strictly before each index admission (zero future leakage).
  3. Streams labevents.csv.gz and prescriptions.csv.gz once to aggregate key
     discharge-time labs (Glucose, HbA1c, Creatinine, BUN, Sodium, Potassium,
     Hemoglobin, WBC) and diabetes medication complexity per admission.
  4. Streams discharge.csv.gz to attach discharge summaries and extract high-
     signal clinical sections (Brief Hospital Course, Social History, Discharge
     Instructions, Followup Instructions, Discharge Condition).
  5. Assigns a strictly patient-disjoint temporal split (Train: 2008-2013,
     Calib: 2014-2016, Test: 2017-2019) based on each patient's earliest year
     group, and verifies zero patient overlap across splits.

Design note:
  Uses ONLY the Python standard library so it runs immediately on any local Mac
  without installing third-party packages or decompressing multi-GB .csv.gz files.

Outputs:
  - data_processed/cohort_tabular.csv
  - data_processed/cohort_notes.csv
  - outputs/tables/table1_cohort_audit.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from config import (
    CALIB_YEAR_GROUPS,
    DATA_PROCESSED_DIR,
    DIABETES_DRUG_PATTERNS,
    DISCHARGE_SECTIONS,
    ITEMID_TO_LAB,
    LAB_ITEMIDS,
    MIMIC_HOSP_DIR,
    MIMIC_NOTE_DIR,
    READMISSION_WINDOW_DAYS,
    TABLES_DIR,
    TEST_YEAR_GROUPS,
    TRAIN_YEAR_GROUPS,
)

csv.field_size_limit(10**7)


def is_diabetes_icd(version: str, code: str) -> bool:
    return (version == "9" and code.startswith("250")) or (
        version == "10" and code[:3] in ("E08", "E09", "E10", "E11", "E13")
    )


def classify_comorbidity(version: str, code: str) -> str | None:
    """Flag major diabetes-relevant comorbidities from ICD-9/10 codes."""
    if (version == "9" and code.startswith("428")) or (version == "10" and code.startswith("I50")):
        return "comorb_chf"
    if (version == "9" and code[:3] in ("584", "585", "586")) or (
        version == "10" and code[:3] in ("N17", "N18", "N19")
    ):
        return "comorb_renal"
    if (version == "9" and code[:3] in ("401", "402", "403", "404", "405")) or (
        version == "10" and code[:3] in ("I10", "I11", "I12", "I13", "I15")
    ):
        return "comorb_htn"
    if (version == "9" and code[:3] in ("491", "492", "496")) or (
        version == "10" and code[:3] in ("J44",)
    ):
        return "comorb_copd"
    if (version == "9" and code[:3] in ("410", "411", "412", "413", "414")) or (
        version == "10" and code[:3] in ("I20", "I21", "I22", "I24", "I25")
    ):
        return "comorb_cad"
    if (version == "9" and code[:3] in ("296", "311")) or (
        version == "10" and code[:3] in ("F32", "F33")
    ):
        return "comorb_depression"
    return None


def extract_discharge_sections(text: str, max_chars: int = 3500) -> str:
    """Extract high-signal narrative sections from a MIMIC-IV discharge summary."""
    if not text:
        return ""
    header_pattern = re.compile(
        r"(?im)^(" + "|".join(re.escape(s) for s in DISCHARGE_SECTIONS) + r")\s*:"
    )
    matches = list(header_pattern.finditer(text))
    if not matches:
        # Fallback: take the tail of the note where hospital course & discharge plan live
        cleaned = re.sub(r"\s+", " ", text).strip()
        return cleaned[-max_chars:]

    chunks: list[str] = []
    for idx, m in enumerate(matches):
        sec_name = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        # Stop before next unrelated section header (e.g. "Medications on Admission:")
        body = text[start:end]
        next_any_header = re.search(r"\n[A-Z][A-Za-z /]{2,45}:\s*\n", body)
        if next_any_header:
            body = body[: next_any_header.start()]
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            chunks.append(f"{sec_name}: {body[:900]}")

    combined = " | ".join(chunks)
    return combined[:max_chars]


def extract_note_risk_flags(text: str) -> dict[str, int]:
    """Rule-based extraction of key post-discharge social/clinical risk cues from notes."""
    low = text.lower()
    return {
        "note_lives_alone": int(bool(re.search(r"lives alone|living alone", low))),
        "note_nonadherence": int(bool(re.search(r"non[- ]?adheren|non[- ]?complian|missed doses|stopped taking|ran out of", low))),
        "note_homeless_or_housing": int(bool(re.search(r"homeless|shelter|housing instability|undomiciled", low))),
        "note_substance_use": int(bool(re.search(r"alcohol abuse|etoh abuse|ivdu|substance abuse|cocaine|heroin", low))),
        "note_home_health_or_vna": int(bool(re.search(r"visiting nurse|vna|home health|home care", low))),
        "note_insulin_adjusted": int(bool(re.search(r"insulin.*(adjust|increas|decreas|chang|start|titrat)|(adjust|increas|decreas|chang|start|titrat).*insulin", low))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean MIMIC-IV diabetes cohort.")
    parser.add_argument(
        "--skip-labs",
        action="store_true",
        help="Skip streaming labevents.csv.gz (2.6 GB) for a fast ~30s test build.",
    )
    parser.add_argument(
        "--max-notes",
        type=int,
        default=0,
        help="Optional cap on processed admissions for quick smoke testing (0 = full cohort).",
    )
    args = parser.parse_args()
    t0 = time.time()

    audit_rows: list[dict] = []

    # ------------------------------------------------------------------
    # 1. Scan diagnoses_icd.csv.gz -> diabetes hadm_ids + comorbidities
    # ------------------------------------------------------------------
    print("[step1] 1/5 Scanning diagnoses_icd.csv.gz ...")
    dm_hadms: set[str] = set()
    diag_count: dict[str, int] = defaultdict(int)
    comorbs: dict[str, set[str]] = defaultdict(set)

    with gzip.open(MIMIC_HOSP_DIR / "diagnoses_icd.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            v, c = row["icd_version"], row["icd_code"]
            diag_count[hid] += 1
            if is_diabetes_icd(v, c):
                dm_hadms.add(hid)
            flag = classify_comorbidity(v, c)
            if flag:
                comorbs[hid].add(flag)

    print(f"        Found {len(dm_hadms):,} diabetes hospital admissions.")

    # ------------------------------------------------------------------
    # 2. Load patients.csv.gz
    # ------------------------------------------------------------------
    print("[step1] 2/5 Loading patients.csv.gz ...")
    patients: dict[str, dict] = {}
    with gzip.open(MIMIC_HOSP_DIR / "patients.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            patients[row["subject_id"]] = {
                "gender": row["gender"],
                "anchor_age": int(row["anchor_age"]) if row["anchor_age"] else 0,
                "anchor_year": int(row["anchor_year"]) if row["anchor_year"] else 0,
                "anchor_year_group": row["anchor_year_group"],
            }

    # ------------------------------------------------------------------
    # 3. Load admissions.csv.gz -> compute prior history & 30d readmission
    # ------------------------------------------------------------------
    print("[step1] 3/5 Processing admissions.csv.gz & computing 30-day readmission labels ...")
    subj_adms: dict[str, list[dict]] = defaultdict(list)
    total_raw_adm = 0
    total_raw_pats: set[str] = set()

    with gzip.open(MIMIC_HOSP_DIR / "admissions.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total_raw_adm += 1
            total_raw_pats.add(row["subject_id"])
            subj_adms[row["subject_id"]].append(row)

    audit_rows.append({
        "step": "All MIMIC-IV v3.1 admissions",
        "admissions": total_raw_adm,
        "patients": len(total_raw_pats),
        "events_30d": "",
    })

    # Compute exact chronological order per patient across ALL admissions
    # (so readmission captures returning for ANY cause within 30 days)
    dm_records: dict[str, dict] = {}
    dm_all_cnt = 0
    dm_all_pats: set[str] = set()
    dm_alive_cnt = 0
    dm_alive_pats: set[str] = set()
    dm_alive_events = 0

    for sid, rows in subj_adms.items():
        rows.sort(key=lambda r: r["admittime"])
        pinfo = patients.get(sid, {})
        prior_adm_times: list[datetime] = []

        for i, r in enumerate(rows):
            at = datetime.fromisoformat(r["admittime"])
            dt = datetime.fromisoformat(r["dischtime"]) if r["dischtime"] else at
            hid = r["hadm_id"]

            # Count prior admissions strictly before current admittime
            prior_total = len(prior_adm_times)
            prior_180d = sum(1 for pt in prior_adm_times if 0 < (at - pt).total_seconds() / 86400.0 <= 180)
            prior_365d = sum(1 for pt in prior_adm_times if 0 < (at - pt).total_seconds() / 86400.0 <= 365)
            days_since_last = (
                (at - prior_adm_times[-1]).total_seconds() / 86400.0
                if prior_adm_times
                else -1.0
            )
            prior_adm_times.append(at)

            if hid not in dm_hadms:
                continue

            dm_all_cnt += 1
            dm_all_pats.add(sid)

            dloc = (r["discharge_location"] or "").upper()
            if r["hospital_expire_flag"] == "1" or "DIED" in dloc or "HOSPICE" in dloc:
                continue

            # Determine 30-day all-cause readmission
            readmit_30d = 0
            if i + 1 < len(rows):
                next_at = datetime.fromisoformat(rows[i + 1]["admittime"])
                gap_days = (next_at - dt).total_seconds() / 86400.0
                if 0 <= gap_days <= READMISSION_WINDOW_DAYS:
                    readmit_30d = 1

            dm_alive_cnt += 1
            dm_alive_pats.add(sid)
            dm_alive_events += readmit_30d

            # Restrict to 2008-2019 where MIMIC-IV-Note v2.2 exists
            yg = pinfo.get("anchor_year_group", "")
            if yg in TRAIN_YEAR_GROUPS:
                split = "train"
            elif yg in CALIB_YEAR_GROUPS:
                split = "calib"
            elif yg in TEST_YEAR_GROUPS:
                split = "test"
            else:
                continue  # 2020-2022 has no discharge notes in note-2.2

            los_days = max(0.0, (dt - at).total_seconds() / 86400.0)
            age_at_adm = pinfo.get("anchor_age", 0) + max(0, at.year - pinfo.get("anchor_year", at.year))
            cset = comorbs.get(hid, set())

            dm_records[hid] = {
                "subject_id": sid,
                "hadm_id": hid,
                "split": split,
                "anchor_year_group": yg,
                "readmit_30d": readmit_30d,
                "age": min(age_at_adm, 100),
                "gender": pinfo.get("gender", "Unknown"),
                "race": r["race"] or "UNKNOWN",
                "insurance": r["insurance"] or "Unknown",
                "marital_status": r["marital_status"] or "Unknown",
                "admission_type": r["admission_type"] or "Unknown",
                "admission_location": r["admission_location"] or "Unknown",
                "discharge_location": r["discharge_location"] or "Unknown",
                "los_days": round(los_days, 3),
                "ed_flag": 1 if r["edregtime"] else 0,
                "prior_adm_total": prior_total,
                "prior_adm_180d": prior_180d,
                "prior_adm_365d": prior_365d,
                "days_since_last_adm": round(days_since_last, 2),
                "num_diagnoses": diag_count.get(hid, 0),
                "comorb_chf": int("comorb_chf" in cset),
                "comorb_renal": int("comorb_renal" in cset),
                "comorb_htn": int("comorb_htn" in cset),
                "comorb_copd": int("comorb_copd" in cset),
                "comorb_cad": int("comorb_cad" in cset),
                "comorb_depression": int("comorb_depression" in cset),
                "comorb_count": len(cset),
            }

    audit_rows.append({
        "step": "Diabetes admissions (ICD-9 250.* / ICD-10 E08-E13)",
        "admissions": dm_all_cnt,
        "patients": len(dm_all_pats),
        "events_30d": "",
    })
    audit_rows.append({
        "step": "Exclude in-hospital death & hospice discharges",
        "admissions": dm_alive_cnt,
        "patients": len(dm_alive_pats),
        "events_30d": dm_alive_events,
    })
    audit_rows.append({
        "step": "Restrict to 2008-2019 (MIMIC-IV-Note v2.2 window)",
        "admissions": len(dm_records),
        "patients": len({r["subject_id"] for r in dm_records.values()}),
        "events_30d": sum(r["readmit_30d"] for r in dm_records.values()),
    })

    # ------------------------------------------------------------------
    # 4. Stream discharge.csv.gz -> attach discharge summaries
    # ------------------------------------------------------------------
    print("[step1] 4/5 Streaming discharge.csv.gz (1.14 GB) to match diabetes admissions ...")
    notes_map: dict[str, dict] = {}
    with gzip.open(MIMIC_NOTE_DIR / "discharge.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            if hid not in dm_records:
                continue
            raw_text = row["text"] or ""
            sec_text = extract_discharge_sections(raw_text)
            flags = extract_note_risk_flags(raw_text)
            notes_map[hid] = {
                "subject_id": row["subject_id"],
                "hadm_id": hid,
                "split": dm_records[hid]["split"],
                "readmit_30d": dm_records[hid]["readmit_30d"],
                "note_char_len": len(raw_text),
                "section_text": sec_text,
                **flags,
            }
            if args.max_notes and len(notes_map) >= args.max_notes:
                break

    # Keep only admissions with a valid discharge summary (multimodal cohort)
    valid_hadms = set(notes_map.keys())
    dm_records = {hid: dm_records[hid] for hid in valid_hadms}

    # Verify strict patient-disjointness across train/calib/test
    split_pats = defaultdict(set)
    for rec in dm_records.values():
        split_pats[rec["split"]].add(rec["subject_id"])
    assert not (split_pats["train"] & split_pats["calib"]), "Patient leak: train/calib"
    assert not (split_pats["train"] & split_pats["test"]), "Patient leak: train/test"
    assert not (split_pats["calib"] & split_pats["test"]), "Patient leak: calib/test"

    audit_rows.append({
        "step": "Final multimodal cohort (matched discharge summary)",
        "admissions": len(dm_records),
        "patients": len({r["subject_id"] for r in dm_records.values()}),
        "events_30d": sum(r["readmit_30d"] for r in dm_records.values()),
    })
    print(
        f"        Matched {len(dm_records):,} admissions with discharge summaries "
        f"({len({r['subject_id'] for r in dm_records.values()}):,} unique patients)."
    )

    # ------------------------------------------------------------------
    # 5a. Stream prescriptions.csv.gz -> medication complexity & DM drugs
    # ------------------------------------------------------------------
    print("[step1] 5a/5 Streaming prescriptions.csv.gz ...")
    rx_unique: dict[str, set[str]] = defaultdict(set)
    rx_flags: dict[str, set[str]] = defaultdict(set)
    with gzip.open(MIMIC_HOSP_DIR / "prescriptions.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            if hid not in valid_hadms:
                continue
            drug = (row["drug"] or "").strip().lower()
            if not drug:
                continue
            rx_unique[hid].add(drug)
            for grp, patterns in DIABETES_DRUG_PATTERNS.items():
                if any(p in drug for p in patterns):
                    rx_flags[hid].add(grp)

    for hid, rec in dm_records.items():
        rec["num_unique_drugs"] = len(rx_unique.get(hid, set()))
        fset = rx_flags.get(hid, set())
        for grp in DIABETES_DRUG_PATTERNS:
            rec[f"rx_{grp}"] = int(grp in fset)
        rec["rx_dm_class_count"] = len(fset)
        # Attach note metadata & structured risk cues
        ninfo = notes_map[hid]
        rec["note_char_len"] = ninfo["note_char_len"]
        for k in [
            "note_lives_alone",
            "note_nonadherence",
            "note_homeless_or_housing",
            "note_substance_use",
            "note_home_health_or_vna",
            "note_insulin_adjusted",
        ]:
            rec[k] = ninfo[k]

    # ------------------------------------------------------------------
    # 5b. Stream labevents.csv.gz -> last / max / count per key blood lab
    # ------------------------------------------------------------------
    lab_names = list(LAB_ITEMIDS.keys())
    if not args.skip_labs:
        print("[step1] 5b/5 Streaming labevents.csv.gz (2.59 GB) for key diabetes labs ...")
        # Store (last_charttime, last_val, max_val, min_val, count) per (hadm_id, lab)
        lab_stats: dict[tuple[str, str], list] = {}
        with gzip.open(MIMIC_HOSP_DIR / "labevents.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                hid = row["hadm_id"]
                if hid not in valid_hadms:
                    continue
                lab = ITEMID_TO_LAB.get(row["itemid"])
                if not lab:
                    continue
                val_str = row["valuenum"]
                if not val_str:
                    continue
                try:
                    val = float(val_str)
                    if math.isnan(val) or math.isinf(val):
                        continue
                except ValueError:
                    continue
                ct = row["charttime"] or ""
                key = (hid, lab)
                st = lab_stats.get(key)
                if st is None:
                    lab_stats[key] = [ct, val, val, val, 1]
                else:
                    if ct >= st[0]:
                        st[0] = ct
                        st[1] = val
                    if val > st[2]:
                        st[2] = val
                    if val < st[3]:
                        st[3] = val
                    st[4] += 1

        for hid, rec in dm_records.items():
            for lab in lab_names:
                st = lab_stats.get((hid, lab))
                if st is not None:
                    rec[f"lab_{lab}_last"] = round(st[1], 3)
                    rec[f"lab_{lab}_max"] = round(st[2], 3)
                    rec[f"lab_{lab}_min"] = round(st[3], 3)
                    rec[f"lab_{lab}_cnt"] = st[4]
                else:
                    rec[f"lab_{lab}_last"] = ""
                    rec[f"lab_{lab}_max"] = ""
                    rec[f"lab_{lab}_min"] = ""
                    rec[f"lab_{lab}_cnt"] = 0
    else:
        print("[step1] 5b/5 Skipping labevents.csv.gz (--skip-labs enabled).")
        for rec in dm_records.values():
            for lab in lab_names:
                rec[f"lab_{lab}_last"] = ""
                rec[f"lab_{lab}_max"] = ""
                rec[f"lab_{lab}_min"] = ""
                rec[f"lab_{lab}_cnt"] = 0

    # ------------------------------------------------------------------
    # Write clean processed CSVs & cohort audit table
    # ------------------------------------------------------------------
    ordered_hadms = sorted(dm_records.keys(), key=lambda h: (dm_records[h]["split"], int(h)))
    tab_path = DATA_PROCESSED_DIR / "cohort_tabular.csv"
    tab_fields = list(dm_records[ordered_hadms[0]].keys())
    with open(tab_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tab_fields)
        w.writeheader()
        for hid in ordered_hadms:
            w.writerow(dm_records[hid])

    note_path = DATA_PROCESSED_DIR / "cohort_notes.csv"
    note_fields = ["subject_id", "hadm_id", "split", "readmit_30d", "note_char_len", "section_text"]
    with open(note_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=note_fields)
        w.writeheader()
        for hid in ordered_hadms:
            n = notes_map[hid]
            w.writerow({k: n[k] for k in note_fields})

    audit_path = TABLES_DIR / "table1_cohort_audit.csv"
    with open(audit_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "admissions", "patients", "events_30d"])
        w.writeheader()
        w.writerows(audit_rows)

    # Print summary
    print("\n[step1] Split summary (strictly patient-disjoint + temporal):")
    for sp in ("train", "calib", "test"):
        sub = [dm_records[h] for h in ordered_hadms if dm_records[h]["split"] == sp]
        ev = sum(r["readmit_30d"] for r in sub)
        pats = len({r["subject_id"] for r in sub})
        rate = (ev / len(sub) * 100) if sub else 0.0
        print(f"        {sp:<6} admissions={len(sub):>7,} | patients={pats:>6,} | events={ev:>6,} ({rate:.2f}%)")

    print(f"\n[step1] Done in {time.time() - t0:.1f}s.")
    print(f"        Saved: {tab_path}")
    print(f"        Saved: {note_path}")
    print(f"        Saved: {audit_path}")


if __name__ == "__main__":
    main()
