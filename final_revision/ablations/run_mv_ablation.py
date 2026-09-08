import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reviewer2_revision.ablations.mv_ablation_models import build_mv_ablation

PROCESSED_DIR = (
    ROOT
    / "reviewer2_revision"
    / "baselines"
    / "tranad_uasafenav"
    / "processed"
)

OUTPUT_DIR = (
    ROOT
    / "reviewer2_revision"
    / "outputs"
    / "ablations"
)

MODEL_DIR = (
    ROOT
    / "reviewer2_revision"
    / "ablations"
    / "models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TEMPORAL_FEATURES = [
    "x_zero",
    "y_zero",
    "z_zero",
    "r_zero",
]

OBSTACLE_FEATURE = "obstacle-distance"

VALID_VARIANTS = [
    "no_bidirectional",
    "no_attention",
    "no_reconstruction",
    "no_obstacle",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_processed(split):
    return pd.read_pickle(
        PROCESSED_DIR / f"{split}_processed.pkl"
    )


def split_logs(train_df, seed):
    log_table = (
        train_df
        .groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(log_risky=("win_risky", "max"))
    )

    train_logs, val_logs = train_test_split(
        log_table,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
        stratify=log_table["log_risky"],
    )

    train_data = train_df.merge(
        train_logs[["log_folder", "log_name"]],
        on=["log_folder", "log_name"],
        how="inner",
    )

    val_data = train_df.merge(
        val_logs[["log_folder", "log_name"]],
        on=["log_folder", "log_name"],
        how="inner",
    )

    return train_data, val_data


def temporal_tensor(df):
    channels = []

    for column in TEMPORAL_FEATURES:
        arr = np.asarray(
            df[column].tolist(),
            dtype=np.float32,
        )

        if arr.ndim != 2 or arr.shape[1] != 25:
            raise ValueError(
                f"{column} shape is {arr.shape}"
            )

        channels.append(arr)

    return np.stack(
        channels,
        axis=-1,
    )


def fit_obstacle_scaler(train_df):
    x = train_df[
        OBSTACLE_FEATURE
    ].to_numpy(dtype=np.float32)

    mean = float(np.mean(x))
    std = float(np.std(x))

    if std < 1e-8:
        std = 1.0

    return mean, std


def obstacle_tensor(df, mean, std):
    x = (
        df[OBSTACLE_FEATURE]
        .to_numpy(dtype=np.float32)
        .reshape(-1, 1)
    )

    return (
        (x - mean) / std
    ).astype(np.float32)


def labels(df):
    return (
        df["win_risky"]
        .astype(np.float32)
        .to_numpy()
        .reshape(-1, 1)
    )


def make_inputs(
    df,
    variant,
    obstacle_mean,
    obstacle_std,
):
    x = {
        "temporal_sequence":
            temporal_tensor(df),
    }

    if variant != "no_obstacle":
        x["obstacle_distance"] = (
            obstacle_tensor(
                df,
                obstacle_mean,
                obstacle_std,
            )
        )

    return x


def top5_mean(x):
    arr = np.asarray(
        x,
        dtype=float,
    )

    k = min(5, len(arr))

    return float(
        np.mean(
            np.partition(arr, -k)[-k:]
        )
    )


def aggregate_scores(window_df):
    out = (
        window_df
        .groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            unsafe=("unsafe", "max"),
            safety_mean=("window_score", "mean"),
            safety_max=("window_score", "max"),
            safety_p90=(
                "window_score",
                lambda x:
                np.percentile(x, 90),
            ),
            safety_p95=(
                "window_score",
                lambda x:
                np.percentile(x, 95),
            ),
            safety_top5mean=(
                "window_score",
                top5_mean,
            ),
        )
    )

    out["unsafe"] = (
        out["unsafe"].astype(int)
    )

    return out


def calculate_metrics(
    y_true,
    scores,
    threshold,
):
    pred = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            pred,
            labels=[0, 1],
        ).ravel()
    )

    try:
        auc = roc_auc_score(
            y_true,
            scores,
        )
    except ValueError:
        auc = np.nan

    return {
        "Precision": precision_score(
            y_true,
            pred,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true,
            pred,
            zero_division=0,
        ),
        "Accuracy": accuracy_score(
            y_true,
            pred,
        ),
        "F1-score": f1_score(
            y_true,
            pred,
            zero_division=0,
        ),
        "AUC": float(auc),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def calibrate(test1_logs):
    score_columns = [
        "safety_mean",
        "safety_max",
        "safety_p90",
        "safety_p95",
        "safety_top5mean",
    ]

    y_true = (
        test1_logs["unsafe"]
        .astype(int)
        .to_numpy()
    )

    rows = []

    for column in score_columns:
        scores = test1_logs[
            column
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
            2
            * precision[:-1]
            * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        idx = int(
            np.argmax(f1_values)
        )

        threshold = float(
            thresholds[idx]
        )

        rows.append(
            {
                "Aggregation": column,
                "Threshold": threshold,
                **calculate_metrics(
                    y_true,
                    scores,
                    threshold,
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "F1-score",
                "Accuracy",
                "Precision",
            ],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def predict_scores(
    model,
    df,
    variant,
    obstacle_mean,
    obstacle_std,
    batch_size,
):
    x = make_inputs(
        df,
        variant,
        obstacle_mean,
        obstacle_std,
    )

    pred = model.predict(
        x,
        batch_size=batch_size,
        verbose=0,
    )

    if variant == "no_reconstruction":
        safety = pred
    else:
        safety = pred["safety_output"]

    safety = np.asarray(
        safety
    ).reshape(-1)

    out = df[
        [
            "log_folder",
            "log_name",
            "unsafe",
        ]
    ].copy()

    out["window_score"] = safety

    return out


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        required=True,
        choices=VALID_VARIANTS,
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12,
    )

    args = parser.parse_args()

    set_seed(args.seed)

    variant = args.variant
    seed = args.seed

    print(
        f"===== {variant} | SEED {seed} ====="
    )

    print(
        "GPUs:",
        tf.config.list_physical_devices(
            "GPU"
        ),
    )

    train_df = load_processed(
        "train"
    )

    test1_df = load_processed(
        "test1"
    )

    test2_df = load_processed(
        "test2"
    )

    train_data, val_data = split_logs(
        train_df,
        seed,
    )

    obstacle_mean, obstacle_std = (
        fit_obstacle_scaler(
            train_data
        )
    )

    x_train = make_inputs(
        train_data,
        variant,
        obstacle_mean,
        obstacle_std,
    )

    x_val = make_inputs(
        val_data,
        variant,
        obstacle_mean,
        obstacle_std,
    )

    y_train = labels(train_data)
    y_val = labels(val_data)

    model = build_mv_ablation(
        variant=variant,
        safety_loss_weight=0.50,
    )

    checkpoint = (
        MODEL_DIR
        / f"{variant}_seed{seed}.weights.h5"
    )

    auc_monitor = (
        "val_auc"
        if variant == "no_reconstruction"
        else "val_safety_output_auc"
    )

    callbacks = [
        ModelCheckpoint(
            filepath=str(checkpoint),
            monitor=auc_monitor,
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor=auc_monitor,
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    y_train_flat = y_train.reshape(-1)
    y_val_flat = y_val.reshape(-1)

    # Original MV-UA-MTL-LSTM-AE protocol:
    # reconstruction is learned only from nominal windows.
    reconstruction_train_weights = (
        y_train_flat == 0
    ).astype(np.float32)

    reconstruction_validation_weights = (
        y_val_flat == 0
    ).astype(np.float32)

    # Focal loss handles class imbalance, therefore safety weights = 1.
    safety_train_weights = np.ones(
        len(y_train_flat),
        dtype=np.float32,
    )

    safety_validation_weights = np.ones(
        len(y_val_flat),
        dtype=np.float32,
    )

    if variant == "no_reconstruction":
        train_targets = y_train
        val_targets = y_val

        train_sample_weight = safety_train_weights
        val_sample_weight = safety_validation_weights

    else:
        train_targets = {
            "reconstruction_output":
                x_train["temporal_sequence"],
            "safety_output":
                y_train,
        }

        val_targets = {
            "reconstruction_output":
                x_val["temporal_sequence"],
            "safety_output":
                y_val,
        }

        train_sample_weight = {
            "reconstruction_output":
                reconstruction_train_weights,
            "safety_output":
                safety_train_weights,
        }

        val_sample_weight = {
            "reconstruction_output":
                reconstruction_validation_weights,
            "safety_output":
                safety_validation_weights,
        }

    history = model.fit(
        x_train,
        train_targets,
        sample_weight=train_sample_weight,
        validation_data=(
            x_val,
            val_targets,
            val_sample_weight,
        ),
        epochs=args.max_epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    history_path = (
        OUTPUT_DIR
        / f"{variant}_seed{seed}_history.csv"
    )

    pd.DataFrame(
        history.history
    ).to_csv(
        history_path,
        index=False,
    )

    test1_windows = predict_scores(
        model,
        test1_df,
        variant,
        obstacle_mean,
        obstacle_std,
        args.batch_size,
    )

    test2_windows = predict_scores(
        model,
        test2_df,
        variant,
        obstacle_mean,
        obstacle_std,
        args.batch_size,
    )

    test1_logs = aggregate_scores(
        test1_windows
    )

    test2_logs = aggregate_scores(
        test2_windows
    )

    calibration = calibrate(
        test1_logs
    )

    best = calibration.iloc[0]

    aggregation = str(
        best["Aggregation"]
    )

    threshold = float(
        best["Threshold"]
    )

    y_true = (
        test2_logs["unsafe"]
        .astype(int)
        .to_numpy()
    )

    scores = (
        test2_logs[aggregation]
        .to_numpy(dtype=float)
    )

    metrics = calculate_metrics(
        y_true,
        scores,
        threshold,
    )

    result = {
        "Variant": variant,
        "Seed": seed,
        "Aggregation": aggregation,
        "Threshold": threshold,
        "Epochs": len(
            history.history["loss"]
        ),
        **metrics,
    }

    calibration.to_csv(
        OUTPUT_DIR
        / f"{variant}_seed{seed}_test1_calibration.csv",
        index=False,
    )

    test2_logs.to_csv(
        OUTPUT_DIR
        / f"{variant}_seed{seed}_test2_log_scores.csv",
        index=False,
    )

    pd.DataFrame(
        [result]
    ).to_csv(
        OUTPUT_DIR
        / f"{variant}_seed{seed}_test2_metrics.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR
        / f"{variant}_seed{seed}_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        "\n===== ABLATION TEST2 RESULT ====="
    )

    for key, value in result.items():
        print(
            f"{key}: {value}"
        )

    print(
        "\nABLATION RUN COMPLETE"
    )


if __name__ == "__main__":
    main()
