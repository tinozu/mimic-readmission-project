#!/usr/bin/env python3
"""
step3_extract_text_embeddings.py — Extract frozen clinical language model
embeddings (Bio_ClinicalBERT) and TF-IDF SVD features from discharge summaries.

What this script does:
  1. Loads data_processed/cohort_notes.csv produced by step1_build_cohort.py.
  2. Computes a fast TF-IDF + TruncatedSVD text representation (fitted strictly
     on the training split to prevent leakage) as a lightweight NLP baseline.
  3. Extracts frozen mean-pooled embeddings from Bio_ClinicalBERT
     (emilyalsentzer/Bio_ClinicalBERT) using automatic hardware acceleration
     (CUDA GPU on Colab, Apple MPS on M-series Mac, or CPU fallback), then
     applies train-fitted PCA compression (default 64 dims) so tabular fusion
     remains fast and low-variance.
  4. Saves aligned embedding matrices keyed by hadm_id to data_processed/.

Usage:
  python step3_extract_text_embeddings.py                 # Full Bio_ClinicalBERT + TF-IDF
  python step3_extract_text_embeddings.py --fast-tfidf    # Instant TF-IDF only (no GPU needed)
  python step3_extract_text_embeddings.py --batch-size 64 --pca-dim 64

Inputs:
  - data_processed/cohort_notes.csv

Outputs:
  - data_processed/text_tfidf_svd.npz
  - data_processed/text_clinicalbert_pca.npz (unless --fast-tfidf)
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED_DIR, RANDOM_STATE


def extract_tfidf_svd(df: pd.DataFrame, n_components: int = 64) -> None:
    print(f"[step3] Fitting TF-IDF + TruncatedSVD ({n_components} dims, train-only fit) ...")
    t0 = time.time()
    texts = df["section_text"].fillna("").astype(str).tolist()
    train_mask = (df["split"] == "train").values

    vec = TfidfVectorizer(
        max_features=15000,
        ngram_range=(1, 2),
        min_df=5,
        sublinear_tf=True,
        stop_words="english",
    )
    X_tr = vec.fit_transform([texts[i] for i in range(len(texts)) if train_mask[i]])
    X_all = vec.transform(texts)

    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    svd.fit(X_tr)
    emb = svd.transform(X_all).astype(np.float32)

    out_path = DATA_PROCESSED_DIR / "text_tfidf_svd.npz"
    np.savez_compressed(
        out_path,
        hadm_id=df["hadm_id"].values,
        embeddings=emb,
        explained_variance_ratio=svd.explained_variance_ratio_,
    )
    print(
        f"        Saved {out_path} shape={emb.shape} "
        f"(var explained={svd.explained_variance_ratio_.sum():.3f}) in {time.time() - t0:.1f}s."
    )


def extract_clinicalbert(
    df: pd.DataFrame,
    model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
    batch_size: int = 64,
    max_length: int = 256,
    pca_dim: int = 64,
) -> None:
    import torch
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[step3] Loading {model_name} on device={device} (batch_size={batch_size}, max_len={max_length}) ...")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    texts = df["section_text"].fillna("").astype(str).tolist()
    all_vecs = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Bio_ClinicalBERT"):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            # Attention-masked mean pooling
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            all_vecs.append(pooled.cpu().numpy().astype(np.float32))

    raw_emb = np.vstack(all_vecs)
    print(f"        Extracted raw embeddings shape={raw_emb.shape} in {time.time() - t0:.1f}s.")

    # Fit StandardScaler + PCA strictly on training split (zero leakage)
    train_mask = (df["split"] == "train").values
    scaler = StandardScaler()
    scaler.fit(raw_emb[train_mask])
    scaled = scaler.transform(raw_emb)

    pca = PCA(n_components=pca_dim, random_state=RANDOM_STATE)
    pca.fit(scaled[train_mask])
    reduced = pca.transform(scaled).astype(np.float32)

    out_path = DATA_PROCESSED_DIR / "text_clinicalbert_pca.npz"
    np.savez_compressed(
        out_path,
        hadm_id=df["hadm_id"].values,
        embeddings=reduced,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
    print(
        f"        Saved {out_path} shape={reduced.shape} "
        f"(PCA var explained={pca.explained_variance_ratio_.sum():.3f})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract discharge-summary text embeddings.")
    parser.add_argument("--fast-tfidf", action="store_true", help="Skip Bio_ClinicalBERT and run TF-IDF SVD only.")
    parser.add_argument("--model-name", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--pca-dim", type=int, default=64)
    args = parser.parse_args()

    src = DATA_PROCESSED_DIR / "cohort_notes.csv"
    print(f"[step3] Loading {src} ...")
    df = pd.read_csv(src)
    print(f"        Loaded {len(df):,} discharge summaries.")

    extract_tfidf_svd(df, n_components=args.pca_dim)
    if not args.fast_tfidf:
        extract_clinicalbert(
            df,
            model_name=args.model_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pca_dim=args.pca_dim,
        )


if __name__ == "__main__":
    main()
