# AutoDL Quick-Run Guide: 4,096-Token Clinical-Longformer Extraction

## 1. Files to Upload to AutoDL (`/root/autodl-tmp/longformer/`)
Upload only these **2 files** from this folder:
1. `cohort_full_notes.csv.gz` (~200–300 MB, full un-truncated discharge notes for all 87,003 cohort admissions)
2. `step3b_extract_longformer_4096.py`

## 2. Recommended AutoDL GPU & Runtime
- **A100 80GB / RTX Pro 6000 96GB**: `--batch-size 64` (~8–12 minutes total)
- **RTX 5090 32GB / RTX 4090 24GB**: `--batch-size 24` or `--batch-size 32` (~10–15 minutes total)

## 3. Exact Commands on AutoDL Terminal
```bash
cd /root/autodl-tmp/longformer

# Install lightweight deps if not already in the PyTorch image
pip install -q transformers scikit-learn pandas tqdm

# Use China HuggingFace mirror for fast download of yikuan8/Clinical-Longformer
export HF_ENDPOINT=https://hf-mirror.com

# Run extraction (adjust --batch-size to 64 on A100/Pro6000, or 24-32 on 5090/4090)
python step3b_extract_longformer_4096.py \
  --input cohort_full_notes.csv.gz \
  --out-dir . \
  --batch-size 32
```

## 4. Download Back to Mac & Run Comparison
Download **`text_longformer_4096_pca64.npz`** (~22 MB; optionally also `text_longformer_4096_pca128.npz`) into:
```
<project-root>/data_processed/
```

Then run the local comparison script on your Mac (does NOT overwrite original `step3` or `step4` outputs):
```bash
conda activate sdsc6018
cd <project-root>
python step4b_compare_longformer_vs_bert.py --n-boot 1000
```
