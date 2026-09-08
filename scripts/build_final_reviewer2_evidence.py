from pathlib import Path
import pandas as pd

OUT = Path("reviewer2_revision/outputs")
FINAL = OUT / "final_reviewer2_evidence"
FINAL.mkdir(parents=True, exist_ok=True)

metrics = ["Precision", "Recall", "Accuracy", "F1-score", "AUC"]

rows = []

# ============================================================
# 1. Original submitted/proposed UA-SafeNav branches
#    Regenerated official three-seed evaluation
# ============================================================
official = pd.read_csv(
    "results/final_seed_evaluation/three_seed_metrics.csv"
)

# Use only held-out Test2 results for the final performance comparison.
official = official[
    official["Dataset"] == "Test2-Evaluation"
].copy()

# Use only held-out Test2 results for the final performance comparison.
official = official[
    official["Dataset"] == "Test2-Evaluation"
].copy()

# Use only held-out Test2 results for the final performance comparison.
official = official[
    official["Dataset"] == "Test2-Evaluation"
].copy()

model_map = {
    "UA-LSTM-AE": "UA-LSTM-AE",
    "MV-UA-MTL-LSTM-AE": "MV-UA-MTL-LSTM-AE",
}

for model_name, group in official.groupby("Model"):
    if model_name not in model_map:
        continue

    task = str(group["Task"].iloc[0])

    row = {
        "Category": "Proposed UA-SafeNav branch",
        "Model": model_map[model_name],
        "Task": task,
    }

    for m in metrics:
        row[f"{m}_Mean"] = group[m].mean()
        row[f"{m}_Std"] = group[m].std(ddof=1)

    rows.append(row)


# ============================================================
# 2. TranAD stronger baseline — uncertainty detection
# ============================================================
tranad = pd.concat(
    [
        pd.read_csv(
            OUT / "tranad" / f"seed{s}_test2_metrics.csv"
        )
        for s in [42, 52, 62]
    ],
    ignore_index=True,
)

row = {
    "Category": "Stronger baseline",
    "Model": "TranAD",
    "Task": "Uncertainty Detection",
}

for m in metrics:
    row[f"{m}_Mean"] = tranad[m].mean()
    row[f"{m}_Std"] = tranad[m].std(ddof=1)

rows.append(row)


# ============================================================
# 3. Anomaly Transformer stronger baseline — uncertainty
# ============================================================
at = pd.concat(
    [
        pd.read_csv(
            OUT
            / "anomaly_transformer"
            / f"seed{s}_test2_metrics.csv"
        )
        for s in [42, 52, 62]
    ],
    ignore_index=True,
)

row = {
    "Category": "Stronger baseline",
    "Model": "Anomaly Transformer",
    "Task": "Uncertainty Detection",
}

for m in metrics:
    row[f"{m}_Mean"] = at[m].mean()
    row[f"{m}_Std"] = at[m].std(ddof=1)

rows.append(row)


# ============================================================
# 4. TimesNet — MUST use corrected authoritative unsafe target
# ============================================================
timesnet = pd.read_csv(
    OUT
    / "timesnet"
    / "timesnet_three_seed_authoritative_unsafe.csv"
)

row = {
    "Category": "Stronger baseline",
    "Model": "TimesNet",
    "Task": "Unsafe-State Detection",
}

for m in metrics:
    row[f"{m}_Mean"] = timesnet[m].mean()
    row[f"{m}_Std"] = timesnet[m].std(ddof=1)

rows.append(row)


# ============================================================
# MASTER PERFORMANCE TABLE
# ============================================================
master = pd.DataFrame(rows)

master.to_csv(
    FINAL / "Reviewer2_Final_Performance_Evidence.csv",
    index=False,
)


# ============================================================
# 5. Final corrected ablation results
# ============================================================
variants = [
    "no_bidirectional",
    "no_attention",
    "no_reconstruction",
    "no_obstacle",
]

abl_rows = []

for variant in variants:
    data = pd.concat(
        [
            pd.read_csv(
                OUT
                / "ablations"
                / f"{variant}_seed{s}_test2_metrics.csv"
            )
            for s in [42, 52, 62]
        ],
        ignore_index=True,
    )

    row = {
        "Variant": variant,
        "Task": "Unsafe-State Detection",
    }

    for m in metrics:
        row[f"{m}_Mean"] = data[m].mean()
        row[f"{m}_Std"] = data[m].std(ddof=1)

    abl_rows.append(row)

ablations = pd.DataFrame(abl_rows)

ablations.to_csv(
    FINAL / "Reviewer2_Final_Ablation_Evidence.csv",
    index=False,
)


# ============================================================
# 6. Full-model Test1 aggregation audit
# ============================================================
aggregation_source = pd.read_csv(
    "results/final_seed_evaluation/"
    "three_seed_calibration_details.csv"
)

aggregation_source = aggregation_source[
    aggregation_source["Task"].str.contains(
        "Unsafe",
        case=False,
        na=False,
    )
].copy()

agg_rows = []

for agg, g in aggregation_source.groupby("Aggregation"):
    row = {
        "Aggregation": agg,
        "Dataset": "Test1 calibration",
        "Task": "Unsafe-State Detection",
    }

    for m in metrics:
        row[f"{m}_Mean"] = g[m].mean()
        row[f"{m}_Std"] = g[m].std(ddof=1)

    agg_rows.append(row)

aggregation = pd.DataFrame(agg_rows)

aggregation.to_csv(
    FINAL / "Reviewer2_Final_Aggregation_Evidence.csv",
    index=False,
)


# ============================================================
# PRINT REVIEWER-READY SUMMARY
# ============================================================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\n===== FINAL PERFORMANCE EVIDENCE =====")
print(
    master[
        [
            "Category",
            "Model",
            "Task",
            "Precision_Mean",
            "Recall_Mean",
            "Accuracy_Mean",
            "F1-score_Mean",
            "AUC_Mean",
        ]
    ].to_string(index=False)
)

print("\n===== FINAL ABLATION EVIDENCE =====")
print(
    ablations[
        [
            "Variant",
            "Precision_Mean",
            "Recall_Mean",
            "Accuracy_Mean",
            "F1-score_Mean",
            "AUC_Mean",
        ]
    ].to_string(index=False)
)

print("\n===== FINAL TEST1 AGGREGATION EVIDENCE =====")
print(
    aggregation[
        [
            "Aggregation",
            "Precision_Mean",
            "Recall_Mean",
            "Accuracy_Mean",
            "F1-score_Mean",
            "AUC_Mean",
        ]
    ].to_string(index=False)
)

print("\n===== FILES SAVED =====")
for f in sorted(FINAL.glob("*.csv")):
    print(f)

print("\nFINAL REVIEWER #2 EVIDENCE CONSOLIDATION: COMPLETE")
