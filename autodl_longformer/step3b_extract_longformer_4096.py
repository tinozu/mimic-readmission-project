#!/usr/bin/env python3
"""
step3b_extract_longformer_4096.py — Standalone GPU script for AutoDL to extract
4,096-token Clinical-Longformer embeddings from full MIMIC-IV discharge notes.

What this script does:
  1. Loads cohort_full_notes.csv.gz (87,003 full discharge summaries, no regex
     section truncation).
  2. Runs yikuan8/Clinical-Longformer (max_length=4096) in BF16/FP16 on CUDA GPU
     using length-sorted dynamic-padded batching (3x-4x faster than unsorted
     padding to 4,096) with global attention on the [CLS] token and attention-
     masked mean pooling across all tokens (768 dims).
  3. Fits StandardScaler + PCA strictly on the 2008-2013 training split
     (zero leakage) to produce compact 64-dim and 128-dim .npz files matching
     the exact schema expected by step4b_compare_longformer_vs_bert.py.

Usage on AutoDL (A100 80GB / RTX 5090 32GB / RTX Pro 6000):
  export HF_ENDPOINT=https://hf-mirror.com
  python step3b_extract_longformer_4096.py --input cohort_full_notes.csv.gz --batch-size 32

Outputs (saved in --out-dir, default current directory):
  - text_longformer_4096_pca64.npz   (~22 MB — download back to Mac data_processed/)
  - text_longformer_4096_pca128.npz  (~44 MB — optional higher-dim variant)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

RANDOM_STATE = 20240024


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 4096-token Clinical-Longformer embeddings on GPU.")
    parser.add_argument("--input", default="cohort_full_notes.csv.gz", help="Path to cohort_full_notes.csv.gz")
    parser.add_argument("--out-dir", default=".", help="Directory to save output .npz files")
    parser.add_argument("--model-name", default="yikuan8/Clinical-Longformer")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32, help="32 for 32GB (5090), 64 for 80GB (A100/Pro6000)")
    parser.add_argument("--save-raw", action="store_true", help="Also save 768-dim FP16 raw embeddings (~130 MB)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU is required for fast 4096-token Clinical-Longformer extraction."
    device = torch.device("cuda")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[step3b-gpu] Device: {gpu_name} | dtype={amp_dtype} | batch_size={args.batch_size} | max_len={args.max_length}")

    t0 = time.time()
    print(f"[step3b-gpu] Loading {args.input} ...")
    df = pd.read_csv(args.input)
    n = len(df)
    texts = df["full_text"].fillna("").astype(str).tolist()
    print(f"             Loaded {n:,} full discharge summaries in {time.time() - t0:.1f}s.")

    # Sort indices by character length so batches have uniform sequence lengths
    # (avoids padding 800-token notes to 4096 -> 3x-4x speedup on Longformer)
    order = np.argsort([len(t) for t in texts])
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n)

    print(f"[step3b-gpu] Loading tokenizer & model: {args.model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).to(device)
    model.eval()

    hidden_size = model.config.hidden_size
    sorted_emb = np.zeros((n, hidden_size), dtype=np.float32)

    t_inf = time.time()
    with torch.inference_mode():
        for start in tqdm(range(0, n, args.batch_size), desc="Clinical-Longformer 4096"):
            end = min(start + args.batch_size, n)
            batch_idx = order[start:end]
            batch_texts = [texts[i] for i in batch_idx]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                pad_to_multiple_of=512,  # Longformer requires sequence length multiple of attention_window (512)
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attention_mask = enc["attention_mask"].to(device, non_blocking=True)

            # Set global attention on the first token ([CLS] / <s>)
            global_attention_mask = torch.zeros_like(attention_mask)
            global_attention_mask[:, 0] = 1

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    global_attention_mask=global_attention_mask,
                )
                mask = attention_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

            sorted_emb[start:end] = pooled.float().cpu().numpy()

    # Restore original DataFrame order
    raw_emb = sorted_emb[inv_order]
    assert not np.isnan(raw_emb).any(), "NaN detected in raw embeddings!"
    print(f"[step3b-gpu] Extracted raw embeddings shape={raw_emb.shape} in {time.time() - t_inf:.1f}s.")

    if args.save_raw:
        raw_path = out_dir / "text_longformer_4096_raw_fp16.npz"
        np.savez_compressed(raw_path, hadm_id=df["hadm_id"].values, embeddings=raw_emb.astype(np.float16))
        print(f"             Saved raw FP16 embeddings: {raw_path}")

    # Strictly train-only StandardScaler + PCA (zero temporal/patient leakage)
    train_mask = (df["split"] == "train").values
    scaler = StandardScaler()
    scaler.fit(raw_emb[train_mask])
    scaled = scaler.transform(raw_emb)

    for pca_dim in (64, 128):
        pca = PCA(n_components=pca_dim, random_state=RANDOM_STATE)
        pca.fit(scaled[train_mask])
        reduced = pca.transform(scaled).astype(np.float32)
        out_path = out_dir / f"text_longformer_4096_pca{pca_dim}.npz"
        np.savez_compressed(
            out_path,
            hadm_id=df["hadm_id"].values,
            embeddings=reduced,
            explained_variance_ratio=pca.explained_variance_ratio_,
        )
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(
            f"[step3b-gpu] Saved {out_path} ({size_mb:.1f} MB) | "
            f"shape={reduced.shape} | PCA var explained={pca.explained_variance_ratio_.sum():.4f}"
        )

    print(f"\n[step3b-gpu] All done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
