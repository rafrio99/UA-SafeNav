import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tensorflow.keras.models import load_model

from superialist.model import CNNModel


MODEL_PATH = (
    "models/mv_ua_mtl_lstm_ae/"
    "best_mv_ua_mtl_lstm_ae.h5"
)

SCALER_PATH = (
    "results/mv_ua_mtl_lstm_ae/"
    "feature_scaler.json"
)

RESULT_DIR = "results/mv_ua_mtl_lstm_ae"
BATCH_SIZE = 128

TEMPORAL_FEATURES = [
    "x_zero",
    "y_zero",
    "z_zero",
    "r_zero",
]

os.makedirs(RESULT_DIR, exist_ok=True)


def top_k_mean(values, k=5):
    values = np.asarray(values, dtype=float)
    k = min(k, len(values))
    return float(np.mean(np.sort(values)[-k:]))


def calculate_metrics(y_true, y_pred, scores):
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

    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:
        auc = float("nan")

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1-score": float(f1),
        "AUC": float(auc),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def build_temporal_tensor(frame):
    channels = [
        np.asarray(
            frame[column].tolist(),
            dtype=np.float32,
        )
        for column in TEMPORAL_FEATURES
    ]

    tensor = np.stack(channels, axis=-1)

    if tensor.ndim != 3 or tensor.shape[1:] != (25, 4):
        raise ValueError(
            f"Unexpected temporal tensor shape: {tensor.shape}"
        )

    return tensor


def predict_dataset(
    model,
    dataset_name,
    obstacle_mean,
    obstacle_std,
):
    print(f"\n===== {dataset_name.upper()} PREDICTION =====")

    data = CNNModel.extract_dataset(
        f"datasets/{dataset_name}_dataset.csv"
    ).copy()

    temporal_tensor = build_temporal_tensor(data)

    obstacle_tensor = (
        data["obstacle-distance"]
        .to_numpy(dtype=np.float32)
        .reshape(-1, 1)
    )

    obstacle_tensor = (
        obstacle_tensor - obstacle_mean
    ) / obstacle_std

    raw_predictions = model.predict(
        {
            "temporal_sequence": temporal_tensor,
            "obstacle_distance": obstacle_tensor,
        },
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    if isinstance(raw_predictions, dict):
        reconstruction = raw_predictions[
            "reconstruction_output"
        ]
        safety_probability = raw_predictions[
            "safety_output"
        ]
    else:
        output_map = dict(
            zip(model.output_names, raw_predictions)
        )
        reconstruction = output_map[
            "reconstruction_output"
        ]
        safety_probability = output_map[
            "safety_output"
        ]

    reconstruction_error = np.mean(
        np.square(
            temporal_tensor - reconstruction
        ),
        axis=(1, 2),
    )

    safety_probability = np.asarray(
        safety_probability
    ).reshape(-1)

    window_results = pd.DataFrame({
        "log_folder": data["log_folder"],
        "log_name": data["log_name"],
        "uncertain": data["uncertain"].astype(int),
        "unsafe": data["unsafe"].astype(int),
        "win_risky": data["win_risky"].astype(int),
        "reconstruction_error": reconstruction_error,
        "safety_probability": safety_probability,
    })

    window_path = (
        f"{RESULT_DIR}/"
        f"{dataset_name}_mv_window_predictions.csv"
    )

    window_results.to_csv(
        window_path,
        index=False,
    )

    log_results = (
        window_results.groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            uncertain=("uncertain", "max"),
            unsafe=("unsafe", "max"),

            reconstruction_mean=(
                "reconstruction_error",
                "mean",
            ),
            reconstruction_max=(
                "reconstruction_error",
                "max",
            ),
            reconstruction_p90=(
                "reconstruction_error",
                lambda x: np.percentile(x, 90),
            ),
            reconstruction_p95=(
                "reconstruction_error",
                lambda x: np.percentile(x, 95),
            ),
            reconstruction_top5mean=(
                "reconstruction_error",
                lambda x: top_k_mean(x, 5),
            ),

            safety_mean=(
                "safety_probability",
                "mean",
            ),
            safety_max=(
                "safety_probability",
                "max",
            ),
            safety_p90=(
                "safety_probability",
                lambda x: np.percentile(x, 90),
            ),
            safety_p95=(
                "safety_probability",
                lambda x: np.percentile(x, 95),
            ),
            safety_top5mean=(
                "safety_probability",
                lambda x: top_k_mean(x, 5),
            ),
        )
    )

    log_path = (
        f"{RESULT_DIR}/"
        f"{dataset_name}_mv_log_scores.csv"
    )

    log_results.to_csv(
        log_path,
        index=False,
    )

    print("Window rows:", len(window_results))
    print("Flight logs:", len(log_results))
    print("Window file:", window_path)
    print("Log-score file:", log_path)

    return log_results


def calibrate_task(
    validation_data,
    target_column,
    score_columns,
    task_name,
):
    y_true = (
        validation_data[target_column]
        .astype(int)
        .to_numpy()
    )

    rows = []

    for score_column in score_columns:
        scores = validation_data[
            score_column
        ].to_numpy(dtype=float)

        precision, recall, thresholds = (
            precision_recall_curve(
                y_true,
                scores,
            )
        )

        if len(thresholds) == 0:
            continue

        f1_values = (
            2.0
            * precision[:-1]
            * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        best_index = int(np.argmax(f1_values))
        threshold = float(
            thresholds[best_index]
        )

        predictions = (
            scores >= threshold
        ).astype(int)

        metrics = calculate_metrics(
            y_true,
            predictions,
            scores,
        )

        rows.append({
            "Task": task_name,
            "Aggregation": score_column,
            "Threshold": threshold,
            **metrics,
        })

    calibration = pd.DataFrame(rows)

    calibration = calibration.sort_values(
        ["F1-score", "Accuracy", "Precision"],
        ascending=False,
    ).reset_index(drop=True)

    if calibration.empty:
        raise RuntimeError(
            f"No calibration generated for {task_name}"
        )

    return calibration


def evaluate_selected(
    dataset_name,
    data,
    target_column,
    calibration_row,
    task_name,
):
    score_column = calibration_row[
        "Aggregation"
    ]

    threshold = float(
        calibration_row["Threshold"]
    )

    y_true = (
        data[target_column]
        .astype(int)
        .to_numpy()
    )

    scores = data[
        score_column
    ].to_numpy(dtype=float)

    predictions = (
        scores >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        y_true,
        predictions,
        scores,
    )

    return {
        "Dataset": dataset_name,
        "Task": task_name,
        "Aggregation": score_column,
        "Threshold": threshold,
        **metrics,
    }


with open(
    SCALER_PATH,
    "r",
    encoding="utf-8",
) as file:
    scaler = json.load(file)

obstacle_mean = float(
    scaler["obstacle_mean"]
)

obstacle_std = float(
    scaler["obstacle_std"]
)

if obstacle_std < 1e-8:
    obstacle_std = 1.0

print("Loading model:", MODEL_PATH)
print("Obstacle mean:", obstacle_mean)
print("Obstacle standard deviation:", obstacle_std)

model = load_model(
    MODEL_PATH,
    compile=False,
)

test1 = predict_dataset(
    model,
    "test1",
    obstacle_mean,
    obstacle_std,
)

test2 = predict_dataset(
    model,
    "test2",
    obstacle_mean,
    obstacle_std,
)

# Test1 only: aggregation and threshold selection.
uncertainty_calibration = calibrate_task(
    validation_data=test1,
    target_column="uncertain",
    score_columns=[
        "reconstruction_mean",
        "reconstruction_max",
        "reconstruction_p90",
        "reconstruction_p95",
        "reconstruction_top5mean",
    ],
    task_name="Uncertainty Detection",
)

unsafe_calibration = calibrate_task(
    validation_data=test1,
    target_column="unsafe",
    score_columns=[
        "safety_mean",
        "safety_max",
        "safety_p90",
        "safety_p95",
        "safety_top5mean",
    ],
    task_name="Unsafe-State Detection",
)

uncertainty_calibration.to_csv(
    f"{RESULT_DIR}/"
    "mv_uncertainty_calibration_test1.csv",
    index=False,
)

unsafe_calibration.to_csv(
    f"{RESULT_DIR}/"
    "mv_unsafe_calibration_test1.csv",
    index=False,
)

best_uncertainty = uncertainty_calibration.iloc[0]
best_unsafe = unsafe_calibration.iloc[0]

print("\n===== BEST TEST1 CALIBRATION =====")
print(
    "Uncertainty:",
    best_uncertainty["Aggregation"],
    best_uncertainty["Threshold"],
    best_uncertainty["F1-score"],
)

print(
    "Unsafe state:",
    best_unsafe["Aggregation"],
    best_unsafe["Threshold"],
    best_unsafe["F1-score"],
)

final_rows = []

for dataset_name, dataset in [
    ("Test1-Validation", test1),
    ("Test2-Evaluation", test2),
]:
    final_rows.append(
        evaluate_selected(
            dataset_name,
            dataset,
            "uncertain",
            best_uncertainty,
            "Uncertainty Detection",
        )
    )

    final_rows.append(
        evaluate_selected(
            dataset_name,
            dataset,
            "unsafe",
            best_unsafe,
            "Unsafe-State Detection",
        )
    )

final_metrics = pd.DataFrame(final_rows)

final_metrics.to_csv(
    f"{RESULT_DIR}/"
    "mv_ua_mtl_lstm_ae_final_metrics.csv",
    index=False,
)

print(
    "\nMV-UA-MTL-LSTM-AE evaluation completed: OK"
)

print(
    final_metrics.to_string(index=False)
)

print(
    "\nFinal metrics:",
    f"{RESULT_DIR}/"
    "mv_ua_mtl_lstm_ae_final_metrics.csv",
)
