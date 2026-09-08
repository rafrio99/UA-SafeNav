import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

RESULT_DIR = "results/ua_lstm_ae_logsplit"
os.makedirs(RESULT_DIR, exist_ok=True)


def top_k_mean(values, k=5):
    values = np.asarray(values, dtype=float)
    k = min(k, len(values))
    return float(np.mean(np.sort(values)[-k:]))


def aggregate_logs(path):
    data = pd.read_csv(path)

    grouped = data.groupby(
        ["log_folder", "log_name"],
        as_index=False,
    )

    log_data = grouped.agg(
        uncertain=("uncertain", "max"),
        unsafe=("unsafe", "max"),
        score_max=("ua_reconstruction_error", "max"),
        score_mean=("ua_reconstruction_error", "mean"),
        score_p90=(
            "ua_reconstruction_error",
            lambda x: np.percentile(x, 90),
        ),
        score_p95=(
            "ua_reconstruction_error",
            lambda x: np.percentile(x, 95),
        ),
        score_top5mean=(
            "ua_reconstruction_error",
            lambda x: top_k_mean(x, 5),
        ),
    )

    return log_data


def metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1-score": float(f1),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


test1 = aggregate_logs(
    f"{RESULT_DIR}/test1_ua_lstm_ae_predictions.csv"
)

test2 = aggregate_logs(
    f"{RESULT_DIR}/test2_ua_lstm_ae_predictions.csv"
)

score_columns = [
    "score_max",
    "score_p95",
    "score_p90",
    "score_mean",
    "score_top5mean",
]

calibration_rows = []

y_validation = test1["uncertain"].astype(int).to_numpy()

for score_column in score_columns:
    scores = test1[score_column].to_numpy()

    candidate_thresholds = np.unique(
        np.quantile(
            scores,
            np.linspace(0.01, 0.99, 199),
        )
    )

    for threshold in candidate_thresholds:
        predictions = (scores > threshold).astype(int)
        result = metrics(y_validation, predictions)

        calibration_rows.append(
            {
                "Aggregation": score_column,
                "Threshold": float(threshold),
                **result,
            }
        )

calibration_df = pd.DataFrame(calibration_rows)

calibration_df = calibration_df.sort_values(
    ["F1-score", "Accuracy", "Precision"],
    ascending=False,
).reset_index(drop=True)

best = calibration_df.iloc[0]

best_aggregation = best["Aggregation"]
best_threshold = float(best["Threshold"])

calibration_df.to_csv(
    f"{RESULT_DIR}/threshold_calibration_test1.csv",
    index=False,
)

print("Best aggregation:", best_aggregation)
print("Best threshold:", best_threshold)
print("Test1 uncertainty F1:", best["F1-score"])

final_rows = []

for dataset_name, data in [
    ("Test1-Validation", test1),
    ("Test2-Held-Out", test2),
]:
    predictions = (
        data[best_aggregation].to_numpy() > best_threshold
    ).astype(int)

    for task_name, label_column in [
        ("Uncertainty Detection", "uncertain"),
        ("Unsafe-State Detection", "unsafe"),
    ]:
        y_true = data[label_column].astype(int).to_numpy()
        result = metrics(y_true, predictions)

        final_rows.append(
            {
                "Dataset": dataset_name,
                "Task": task_name,
                "Aggregation": best_aggregation,
                "Threshold": best_threshold,
                **result,
            }
        )

final_df = pd.DataFrame(final_rows)

final_df.to_csv(
    f"{RESULT_DIR}/ua_lstm_ae_calibrated_metrics.csv",
    index=False,
)

print("\nCalibrated evaluation completed: OK")
print(final_df.to_string(index=False))
