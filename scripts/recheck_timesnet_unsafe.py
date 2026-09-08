import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    precision_recall_curve, precision_score, recall_score,
    accuracy_score, f1_score, roc_auc_score, confusion_matrix
)
from superialist.model import CNNModel

BASE = Path("reviewer2_revision/outputs/timesnet")

def labels(path):
    df = CNNModel.extract_dataset(path).copy()
    return (
        df.groupby(["log_folder", "log_name"], as_index=False)
          .agg(unsafe=("unsafe", "max"))
    )

test1_labels = labels("datasets/test1_dataset.csv")
test2_labels = labels("datasets/test2_dataset.csv")

score_cols = [
    "score_mean", "score_max", "score_p90",
    "score_p95", "score_top5mean"
]

def calc(y, s, th):
    pred = (s > th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "F1-score": f1_score(y, pred, zero_division=0),
        "AUC": roc_auc_score(y, s),
        "TP": int(tp), "FP": int(fp),
        "TN": int(tn), "FN": int(fn),
    }

results = []

for seed in [42, 52, 62]:
    t1 = pd.read_csv(BASE / f"seed{seed}_test1_log_scores.csv")
    t2 = pd.read_csv(BASE / f"seed{seed}_test2_log_scores.csv")

    t1 = t1.drop(columns=["unsafe"], errors="ignore").merge(
        test1_labels, on=["log_folder", "log_name"], validate="one_to_one"
    )
    t2 = t2.drop(columns=["unsafe"], errors="ignore").merge(
        test2_labels, on=["log_folder", "log_name"], validate="one_to_one"
    )

    rows = []
    y1 = t1["unsafe"].astype(int).to_numpy()

    for col in score_cols:
        s1 = t1[col].to_numpy(float)
        p, r, ths = precision_recall_curve(y1, s1)
        f1 = 2*p[:-1]*r[:-1] / (p[:-1]+r[:-1]+1e-12)
        idx = int(np.argmax(f1))
        th = float(ths[idx])

        rows.append({
            "Aggregation": col,
            "Threshold": th,
            **calc(y1, s1, th)
        })

    cal = pd.DataFrame(rows).sort_values(
        ["F1-score", "Accuracy", "Precision"],
        ascending=False
    ).reset_index(drop=True)

    best = cal.iloc[0]
    agg = best["Aggregation"]
    th = float(best["Threshold"])

    y2 = t2["unsafe"].astype(int).to_numpy()
    s2 = t2[agg].to_numpy(float)

    result = {
        "Seed": seed,
        "Aggregation": agg,
        "Threshold": th,
        **calc(y2, s2, th)
    }

    results.append(result)

    print(f"\n===== SEED {seed} =====")
    for k, v in result.items():
        print(f"{k}: {v}")

df = pd.DataFrame(results)

print("\n===== TIMESNET CORRECT UNSAFE MEAN ± STD =====")
for m in ["Precision","Recall","Accuracy","F1-score","AUC"]:
    print(f"{m}: {df[m].mean():.4f} ± {df[m].std(ddof=1):.4f}")

df.to_csv(
    BASE / "timesnet_three_seed_authoritative_unsafe.csv",
    index=False
)

print("\nCORRECTED TIMESNET RESULT SAVED")
