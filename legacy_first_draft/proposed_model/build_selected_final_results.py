from pathlib import Path
import pandas as pd

OUTPUT_DIR = Path("results/final_selected")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv("baseline_all_metrics.csv")

ua_uncertainty = pd.read_csv(
    "results/ua_lstm_ae_logsplit/"
    "ua_lstm_ae_uncertainty_calibrated_metrics.csv"
)

mv_results = pd.read_csv(
    "results/mv_ua_mtl_lstm_ae/"
    "mv_ua_mtl_lstm_ae_final_metrics.csv"
)


def select_test2(data, task):
    selected = data[
        data["Dataset"].astype(str).str.contains(
            "Test2",
            case=False,
            na=False,
        )
        & data["Task"].astype(str).eq(task)
    ]

    if selected.empty:
        raise ValueError(f"Missing Test2 row for {task}")

    return selected.iloc[0]


def create_row(model, row):
    return {
        "Model": model,
        "Dataset": "Test2",
        "Task": row["Task"],
        "Precision": float(row["Precision"]),
        "Recall": float(row["Recall"]),
        "Accuracy": float(row["Accuracy"]),
        "F1-score": float(row["F1-score"]),
        "AUC": (
            float(row["AUC"])
            if "AUC" in row.index and pd.notna(row["AUC"])
            else None
        ),
    }


rows = [
    create_row(
        "Baseline Conv-AE",
        select_test2(baseline, "Uncertainty Detection"),
    ),
    create_row(
        "UA-LSTM-AE Uncertainty Branch",
        select_test2(
            ua_uncertainty,
            "Uncertainty Detection",
        ),
    ),
    create_row(
        "Baseline Conv-AE",
        select_test2(baseline, "Unsafe-State Detection"),
    ),
    create_row(
        "MV-UA-MTL-LSTM-AE Safety Branch",
        select_test2(
            mv_results,
            "Unsafe-State Detection",
        ),
    ),
]

final_results = pd.DataFrame(rows)

baseline_lookup = (
    final_results[
        final_results["Model"] == "Baseline Conv-AE"
    ]
    .set_index("Task")
)

for metric in ["Precision", "Recall", "Accuracy", "F1-score"]:
    final_results[f"{metric}_Improvement"] = final_results.apply(
        lambda row: (
            row[metric]
            - baseline_lookup.loc[row["Task"], metric]
        ),
        axis=1,
    )

output_path = OUTPUT_DIR / "selected_final_results.csv"
final_results.to_csv(output_path, index=False)

print("\nSelected final results")
print(final_results.to_string(index=False))
print("\nSaved:", output_path)
