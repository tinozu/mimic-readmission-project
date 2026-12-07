"""
Standalone supplementary ablation (does not touch step1-6 code or their outputs).

Separates the two effects bundled in table2_leakage_ablation.csv:
  A. Random encounter split       -> nothing isolated (patients shared, time mixed)
  B. Random patient-grouped split -> patient leakage removed, time NOT isolated
  C. Patient-disjoint temporal    -> our protocol (train 2008-13, test 2017-19)
Same LightGBM, M4 tabular features and preprocessing as step4.
Random splits are repeated over several seeds. Reports AP, AUROC, test
prevalence and lift (AP / prevalence), because AP depends on prevalence.
Output: outputs/extra_split_ablation/split_ablation.csv
"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from config import DATA_PROCESSED_DIR, OUTPUTS_DIR, RANDOM_STATE
from step4_train_and_ablation import make_preprocessor

OUT = OUTPUTS_DIR / "extra_split_ablation"
OUT.mkdir(exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]


def fit_eval(tr, te, num, cat):
    prep = make_preprocessor(num, cat)
    X_tr = prep.fit_transform(tr[num + cat])
    X_te = prep.transform(te[num + cat])
    m = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31,
        subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, tr["readmit_30d"].values)
    p = m.predict_proba(X_te)[:, 1]
    y = te["readmit_30d"].values
    prev = y.mean()
    ap = average_precision_score(y, p)
    return dict(
        n_train=len(tr), n_test=len(te),
        overlap_patients=len(set(tr["subject_id"]) & set(te["subject_id"])),
        test_prevalence=prev, ap=ap, lift=ap / prev, auroc=roc_auc_score(y, p),
    )


def main():
    df = pd.read_csv(DATA_PROCESSED_DIR / "features_tabular.csv", low_memory=False)
    fg = json.load(open(DATA_PROCESSED_DIR / "feature_groups.json", encoding="utf-8"))
    num = fg["M4_Full_Tabular_Rx_Discharge"]["numeric"]
    cat = fg["M4_Full_Tabular_Rx_Discharge"]["categorical"]
    rows = []
    for s in SEEDS:
        tr, te = train_test_split(df, test_size=0.20, random_state=s, stratify=df["readmit_30d"])
        rows.append(dict(protocol="A. Random encounter split", seed=s, **fit_eval(tr, te, num, cat)))
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=s)
        i_tr, i_te = next(gss.split(df, groups=df["subject_id"]))
        rows.append(dict(protocol="B. Random patient-grouped split", seed=s,
                         **fit_eval(df.iloc[i_tr], df.iloc[i_te], num, cat)))
        print("seed", s, "done", flush=True)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    rows.append(dict(protocol="C. Patient-disjoint temporal split (ours)", seed=-1, **fit_eval(tr, te, num, cat)))
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "split_ablation_raw.csv", index=False)
    summ = raw.groupby("protocol")[["overlap_patients", "test_prevalence", "ap", "lift", "auroc"]].agg(["mean", "std"])
    summ.to_csv(OUT / "split_ablation.csv")
    pd.set_option("display.width", 200)
    print(raw.groupby("protocol")[["overlap_patients", "test_prevalence", "ap", "lift", "auroc"]].mean().round(4))
    print(raw.groupby("protocol")[["ap", "lift", "auroc"]].std().round(4))


if __name__ == "__main__":
    main()
