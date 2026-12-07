#!/usr/bin/env python3
"""
step3b_prepare_full_notes_for_autodl.py — Package full, un-truncated MIMIC-IV
discharge summaries for 4,096-token ClinicalLongformer extraction on AutoDL.

What this script does:
  1. Reads data_processed/cohort_tabular.csv to obtain the exact 87,003 cohort
     admissions (hadm_id, subject_id, split, readmit_30d) in canonical order.
  2. Streams mimic-iv-note-2.2/note/discharge.csv.gz once (no decompression)
     to extract the COMPLETE discharge summary text (whitespace-normalized,
     WITHOUT regex section slicing or 3,500-char truncation).
  3. Writes a single compact gzipped file:
       autodl_longformer/cohort_full_notes.csv.gz
     ready to upload directly to AutoDL alongside step3b_extract_longformer_4096.py.

Note:
  Does NOT modify step1, step3, or any existing data_processed/ files.
"""

from __future__ import annotations

import csv
import gzip
import re
import time
from pathlib import Path

from config import DATA_PROCESSED_DIR, MIMIC_NOTE_DIR, PROJECT_ROOT

csv.field_size_limit(10**7)


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def main() -> None:
    t0 = time.time()
    out_dir = PROJECT_ROOT / "autodl_longformer"
    out_dir.mkdir(parents=True, exist_ok=True)

    tab_path = DATA_PROCESSED_DIR / "cohort_tabular.csv"
    print(f"[step3b-prep] Loading cohort keys from {tab_path} ...")
    cohort_meta: dict[str, dict] = {}
    ordered_hadms: list[str] = []
    with open(tab_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            ordered_hadms.append(hid)
            cohort_meta[hid] = {
                "subject_id": row["subject_id"],
                "hadm_id": hid,
                "split": row["split"],
                "readmit_30d": row["readmit_30d"],
            }
    print(f"              Loaded {len(ordered_hadms):,} cohort admissions.")

    note_src = MIMIC_NOTE_DIR / "discharge.csv.gz"
    print(f"[step3b-prep] Streaming full notes from {note_src} ...")
    full_texts: dict[str, str] = {}
    with gzip.open(note_src, "rt", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            hid = row["hadm_id"]
            if hid in cohort_meta:
                full_texts[hid] = clean_whitespace(row["text"])

    missing = len(ordered_hadms) - len(full_texts)
    assert missing == 0, f"Expected 0 missing notes, found {missing}"

    out_path = out_dir / "cohort_full_notes.csv.gz"
    print(f"[step3b-prep] Writing {out_path} ...")
    lengths = []
    with gzip.open(out_path, "wt", newline="", encoding="utf-8", compresslevel=6) as f:
        w = csv.DictWriter(
            f,
            fieldnames=["subject_id", "hadm_id", "split", "readmit_30d", "full_char_len", "full_text"],
        )
        w.writeheader()
        for hid in ordered_hadms:
            txt = full_texts[hid]
            lengths.append(len(txt))
            meta = cohort_meta[hid]
            w.writerow({
                **meta,
                "full_char_len": len(txt),
                "full_text": txt,
            })

    lengths.sort()
    n = len(lengths)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n[step3b-prep] Done in {time.time() - t0:.1f}s.")
    print(f"              Saved: {out_path} ({size_mb:.1f} MB)")
    print(
        f"              Full note chars: median={lengths[n//2]:,}, "
        f"p90={lengths[int(n*0.9)]:,}, max={lengths[-1]:,}"
    )


if __name__ == "__main__":
    main()
