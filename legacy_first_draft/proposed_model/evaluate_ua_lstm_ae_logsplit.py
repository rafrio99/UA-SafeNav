import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras.models import load_model

from superialist.model import CNNModel


MODEL_PATH = "models/ua_lstm_ae_logsplit/best_ua_lstm_ae_logsplit.h5"
THRESHOLD_PATH = "results/ua_lstm_ae_logsplit/log_level_thresholds.json"
RESULT_DIR = "results/ua_lstm_ae_logsplit"
BATCH_SIZE = 256

os.makedirs(RESULT_DIR, exist_ok=True)

with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
    threshold_data = json.load(file)

threshold = float(threshold_data["log_max_percentile_95"])

print("Loading model:", MODEL_PATH)
print("95th-percentile threshold:", threshold)

model = load_model(MODEL_PATH, compile=False)

all_metrics = []


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(y_true, y_pred)

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(accuracy),
        "F1-score": float(f1_score),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def evaluate_dataset(dataset_name):
    print(f"\n===== {dataset_name.upper()} =====")

    data = CNNModel.extract_dataset(
        f"datasets/{dataset_name}_dataset.csv"
    )

    X = np.asarray(
        data["r_zero"].tolist(),
        dtype=np.float32,
    )[..., np.newaxis]

    reconstructed = model.predict(
        X,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    reconstruction_error = np.mean(
        np.square(X - reconstructed),
        axis=(1, 2),
    )

    prediction_data = data.copy()
    prediction_data["ua_reconstruction_error"] = reconstruction_error
    prediction_data["ua_window_prediction"] = (
        reconstruction_error > threshold
    ).astype(int)

    prediction_path = (
        f"{RESULT_DIR}/{dataset_name}_ua_lstm_ae_predictions.csv"
    )
    prediction_data.to_csv(prediction_path, index=False)

    # Log-level aggregation matching the baseline evaluation level.
    log_data = (
        prediction_data.groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            uncertain=("uncertain", "max"),
            unsafe=("unsafe", "max"),
            maximum_reconstruction_error=(
                "ua_reconstruction_error",
                "max",
            ),
            predicted_uncertain=("ua_window_prediction", "max"),
        )
    )

    log_path = f"{RESULT_DIR}/{dataset_name}_ua_lstm_ae_log_results.csv"
    log_data.to_csv(log_path, index=False)

    for task_name, label_column in [
        ("Uncertainty Detection", "uncertain"),
        ("Unsafe-State Detection", "unsafe"),
    ]:
        y_true = log_data[label_column].astype(int).to_numpy()
        y_pred = log_data["predicted_uncertain"].astype(int).to_numpy()

        metrics = calculate_metrics(y_true, y_pred)

        row = {
            "Dataset": dataset_name.capitalize(),
            "Task": task_name,
            "Threshold": threshold,
            **metrics,
        }

        all_metrics.append(row)

        print(f"\n{task_name}")
        print("TP:", metrics["TP"])
        print("FP:", metrics["FP"])
        print("TN:", metrics["TN"])
        print("FN:", metrics["FN"])
        print("Precision:", metrics["Precision"])
        print("Recall:", metrics["Recall"])
        print("Accuracy:", metrics["Accuracy"])
        print("F1-score:", metrics["F1-score"])

    print("\nPrediction file:", prediction_path)
    print("Log-level file:", log_path)


evaluate_dataset("test1")
evaluate_dataset("test2")

metrics_df = pd.DataFrame(all_metrics)
metrics_path = f"{RESULT_DIR}/ua_lstm_ae_all_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

print("\nLog-split UA-LSTM-AE evaluation completed: OK")
print(metrics_df.to_string(index=False))
print("\nCombined metrics:", metrics_path)
