from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path("results/final_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_PATH = Path("baseline_all_metrics.csv")

UA_UNCERTAINTY_PATH = Path(
    "results/ua_lstm_ae_logsplit/"
    "ua_lstm_ae_uncertainty_calibrated_metrics.csv"
)

UA_UNSAFE_PATH = Path(
    "results/ua_lstm_ae_logsplit/"
    "ua_lstm_ae_unsafe_calibrated_metrics.csv"
)

MTL_PATH = Path(
    "results/ua_mtl_lstm_ae/"
    "ua_mtl_lstm_ae_final_metrics.csv"
)

required_files = [
    BASELINE_PATH,
    UA_UNCERTAINTY_PATH,
    UA_UNSAFE_PATH,
    MTL_PATH,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def select_row(data, dataset_text, task):
    dataset_mask = (
        data["Dataset"]
        .astype(str)
        .str.contains(dataset_text, case=False, na=False)
    )

    task_mask = data["Task"].astype(str).eq(task)

    selected = data.loc[dataset_mask & task_mask]

    if selected.empty:
        raise ValueError(
            f"No row found for dataset={dataset_text}, task={task}"
        )

    return selected.iloc[0]


def format_result(model_name, row):
    result = {
        "Model": model_name,
        "Dataset": "Test2",
        "Task": row["Task"],
    }

    for column in [
        "Precision",
        "Recall",
        "Accuracy",
        "F1-score",
        "AUC",
    ]:
        if column in row.index and pd.notna(row[column]):
            result[column] = float(row[column])
        else:
            result[column] = np.nan

    return result


baseline = pd.read_csv(BASELINE_PATH)
ua_uncertainty = pd.read_csv(UA_UNCERTAINTY_PATH)
ua_unsafe = pd.read_csv(UA_UNSAFE_PATH)
mtl = pd.read_csv(MTL_PATH)

rows = []

# Original Conv-AE baseline
for task in [
    "Uncertainty Detection",
    "Unsafe-State Detection",
]:
    row = select_row(baseline, "Test2", task)
    rows.append(format_result("Baseline Conv-AE", row))

# Best UA-LSTM-AE configuration
row = select_row(
    ua_uncertainty,
    "Test2",
    "Uncertainty Detection",
)
rows.append(format_result("UA-LSTM-AE", row))

row = select_row(
    ua_unsafe,
    "Test2",
    "Unsafe-State Detection",
)
rows.append(format_result("UA-LSTM-AE", row))

# Multi-task model retained as an ablation
for task in [
    "Uncertainty Detection",
    "Unsafe-State Detection",
]:
    row = select_row(mtl, "Test2", task)
    rows.append(
        format_result(
            "UA-MTL-LSTM-AE (Ablation)",
            row,
        )
    )

comparison = pd.DataFrame(rows)

baseline_lookup = (
    comparison[
        comparison["Model"] == "Baseline Conv-AE"
    ]
    .set_index("Task")
)

for metric in [
    "Precision",
    "Recall",
    "Accuracy",
    "F1-score",
]:
    difference_column = f"{metric}_vs_Baseline"
    comparison[difference_column] = 0.0

    for index, row in comparison.iterrows():
        baseline_value = baseline_lookup.loc[
            row["Task"], metric
        ]

        comparison.loc[
            index,
            difference_column,
        ] = row[metric] - baseline_value

comparison.to_csv(
    OUTPUT_DIR / "all_model_comparison.csv",
    index=False,
)

recommended = comparison[
    comparison["Model"].isin(
        ["Baseline Conv-AE", "UA-LSTM-AE"]
    )
].copy()

recommended.to_csv(
    OUTPUT_DIR / "recommended_final_comparison.csv",
    index=False,
)

print("\nAll-model comparison")
print(comparison.to_string(index=False))

print("\nRecommended manuscript comparison")
print(recommended.to_string(index=False))

print(
    "\nSaved:",
    OUTPUT_DIR / "all_model_comparison.csv",
)

print(
    "Saved:",
    OUTPUT_DIR / "recommended_final_comparison.csv",
)
