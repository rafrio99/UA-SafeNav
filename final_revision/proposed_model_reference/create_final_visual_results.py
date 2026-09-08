import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model

from superialist.model import CNNModel


OUTPUT_DIR = Path(
    "results/conference_outputs/final_visuals"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128
SEEDS = [42, 52, 62]

TEMPORAL_FEATURES = [
    "x_zero",
    "y_zero",
    "z_zero",
    "r_zero",
]

UA_MODELS = {
    42: Path(
        "models/ua_lstm_ae_logsplit/"
        "best_ua_lstm_ae_logsplit.h5"
    ),
    52: Path(
        "models/final_seed_runs/"
        "ua_lstm_ae_logsplit_seed52/"
        "best_ua_lstm_ae_logsplit.h5"
    ),
    62: Path(
        "models/final_seed_runs/"
        "ua_lstm_ae_logsplit_seed62/"
        "best_ua_lstm_ae_logsplit.h5"
    ),
}

MV_MODELS = {
    42: Path(
        "models/mv_ua_mtl_lstm_ae/"
        "best_mv_ua_mtl_lstm_ae.h5"
    ),
    52: Path(
        "models/final_seed_runs/"
        "mv_ua_mtl_lstm_ae_seed52/"
        "best_mv_ua_mtl_lstm_ae.h5"
    ),
    62: Path(
        "models/final_seed_runs/"
        "mv_ua_mtl_lstm_ae_seed62/"
        "best_mv_ua_mtl_lstm_ae.h5"
    ),
}

MV_SCALERS = {
    42: Path(
        "results/mv_ua_mtl_lstm_ae/"
        "feature_scaler.json"
    ),
    52: Path(
        "results/final_seed_runs/"
        "mv_ua_mtl_lstm_ae_seed52/"
        "feature_scaler.json"
    ),
    62: Path(
        "results/final_seed_runs/"
        "mv_ua_mtl_lstm_ae_seed62/"
        "feature_scaler.json"
    ),
}


def top5_mean(values):
    values = np.asarray(values, dtype=float)
    k = min(5, len(values))
    return float(np.mean(np.sort(values)[-k:]))


def select_calibration(
    frame,
    target_column,
    score_columns,
):
    y_true = frame[target_column].astype(int).to_numpy()

    best_result = None

    for score_column in score_columns:
        scores = frame[
            score_column
        ].to_numpy(dtype=float)

        precision, recall, thresholds = (
            precision_recall_curve(y_true, scores)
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
        threshold = float(thresholds[best_index])
        prediction = (scores >= threshold).astype(int)

        result = {
            "aggregation": score_column,
            "threshold": threshold,
            "f1": float(
                f1_score(
                    y_true,
                    prediction,
                    zero_division=0,
                )
            ),
        }

        if (
            best_result is None
            or result["f1"] > best_result["f1"]
        ):
            best_result = result

    if best_result is None:
        raise RuntimeError(
            "Calibration could not be completed."
        )

    return best_result


def ua_log_scores(model, frame):
    sequence = np.asarray(
        frame["r_zero"].tolist(),
        dtype=np.float32,
    ).reshape(-1, 25, 1)

    prediction = model.predict(
        sequence,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    if isinstance(prediction, dict):
        reconstruction = list(
            prediction.values()
        )[0]
    elif isinstance(prediction, list):
        reconstruction = prediction[0]
    else:
        reconstruction = prediction

    reconstruction_error = np.mean(
        np.square(sequence - reconstruction),
        axis=(1, 2),
    )

    windows = pd.DataFrame({
        "log_folder": frame["log_folder"],
        "log_name": frame["log_name"],
        "uncertain": frame["uncertain"].astype(int),
        "reconstruction_error": reconstruction_error,
    })

    logs = (
        windows.groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            uncertain=("uncertain", "max"),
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
                lambda values: np.percentile(
                    values,
                    90,
                ),
            ),
            reconstruction_p95=(
                "reconstruction_error",
                lambda values: np.percentile(
                    values,
                    95,
                ),
            ),
            reconstruction_top5mean=(
                "reconstruction_error",
                top5_mean,
            ),
        )
    )

    return windows, logs


def mv_scores(
    model,
    frame,
    obstacle_mean,
    obstacle_std,
):
    channels = [
        np.asarray(
            frame[column].tolist(),
            dtype=np.float32,
        )
        for column in TEMPORAL_FEATURES
    ]

    temporal = np.stack(channels, axis=-1)

    obstacle = (
        frame["obstacle-distance"]
        .to_numpy(dtype=np.float32)
        .reshape(-1, 1)
    )

    obstacle = (
        obstacle - obstacle_mean
    ) / obstacle_std

    prediction = model.predict(
        {
            "temporal_sequence": temporal,
            "obstacle_distance": obstacle,
        },
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    if isinstance(prediction, dict):
        safety_probability = prediction[
            "safety_output"
        ]
    else:
        output_map = dict(
            zip(model.output_names, prediction)
        )
        safety_probability = output_map[
            "safety_output"
        ]

    safety_probability = np.asarray(
        safety_probability
    ).reshape(-1)

    windows = pd.DataFrame({
        "log_folder": frame["log_folder"],
        "log_name": frame["log_name"],
        "unsafe": frame["unsafe"].astype(int),
        "win_risky": frame["win_risky"].astype(int),
        "safety_probability": safety_probability,
    })

    logs = (
        windows.groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            unsafe=("unsafe", "max"),
            risky_windows=("win_risky", "sum"),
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
                lambda values: np.percentile(
                    values,
                    90,
                ),
            ),
            safety_p95=(
                "safety_probability",
                lambda values: np.percentile(
                    values,
                    95,
                ),
            ),
            safety_top5mean=(
                "safety_probability",
                top5_mean,
            ),
        )
    )

    return windows, logs


def create_confusion_matrix(
    y_true,
    y_pred,
    title,
    output_name,
):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    percentages = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(
            matrix,
            dtype=float,
        ),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(
        figsize=(6.2, 5.2)
    )

    image = ax.imshow(percentages)
    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(
        ["Predicted Negative", "Predicted Positive"]
    )
    ax.set_yticklabels(
        ["Actual Negative", "Actual Positive"]
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground-Truth Class")
    ax.set_title(title)

    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                (
                    f"{matrix[row, column]}\n"
                    f"({percentages[row, column] * 100:.1f}%)"
                ),
                ha="center",
                va="center",
                fontweight="bold",
            )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def create_roc_curve(
    seed_results,
    title,
    output_name,
):
    fig, ax = plt.subplots(
        figsize=(7.2, 5.5)
    )

    for seed, result in seed_results.items():
        y_true = result["y_true"]
        scores = result["scores"]

        false_positive_rate, true_positive_rate, _ = (
            roc_curve(y_true, scores)
        )

        auc = roc_auc_score(y_true, scores)

        ax.plot(
            false_positive_rate,
            true_positive_rate,
            linewidth=2,
            label=f"Seed {seed} (AUC = {auc:.4f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        label="Random classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


def create_pr_curve(
    seed_results,
    title,
    output_name,
):
    fig, ax = plt.subplots(
        figsize=(7.2, 5.5)
    )

    for seed, result in seed_results.items():
        y_true = result["y_true"]
        scores = result["scores"]

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                scores,
            )
        )

        average_precision = (
            average_precision_score(
                y_true,
                scores,
            )
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=(
                f"Seed {seed} "
                f"(AP = {average_precision:.4f})"
            ),
        )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{output_name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


for required_path in [
    *UA_MODELS.values(),
    *MV_MODELS.values(),
    *MV_SCALERS.values(),
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Missing required file: {required_path}"
        )


print("Loading Test1 and Test2 datasets...")

test1 = CNNModel.extract_dataset(
    "datasets/test1_dataset.csv"
).copy()

test2 = CNNModel.extract_dataset(
    "datasets/test2_dataset.csv"
).copy()


uncertainty_results = {}
unsafe_results = {}
unsafe_window_results = {}

summary_rows = []


for seed in SEEDS:
    print(f"Processing seed {seed}: UA-LSTM-AE")

    ua_model = load_model(
        UA_MODELS[seed],
        compile=False,
    )

    _, ua_test1_logs = ua_log_scores(
        ua_model,
        test1,
    )

    _, ua_test2_logs = ua_log_scores(
        ua_model,
        test2,
    )

    ua_calibration = select_calibration(
        ua_test1_logs,
        "uncertain",
        [
            "reconstruction_mean",
            "reconstruction_max",
            "reconstruction_p90",
            "reconstruction_p95",
            "reconstruction_top5mean",
        ],
    )

    ua_scores = ua_test2_logs[
        ua_calibration["aggregation"]
    ].to_numpy(dtype=float)

    ua_true = ua_test2_logs[
        "uncertain"
    ].astype(int).to_numpy()

    ua_prediction = (
        ua_scores >= ua_calibration["threshold"]
    ).astype(int)

    uncertainty_results[seed] = {
        "y_true": ua_true,
        "scores": ua_scores,
        "prediction": ua_prediction,
        "logs": ua_test2_logs,
        "aggregation": ua_calibration["aggregation"],
        "threshold": ua_calibration["threshold"],
        "f1": f1_score(
            ua_true,
            ua_prediction,
            zero_division=0,
        ),
    }

    ua_output = ua_test2_logs.copy()
    ua_output["score"] = ua_scores
    ua_output["prediction"] = ua_prediction
    ua_output.to_csv(
        OUTPUT_DIR
        / f"uncertainty_seed{seed}_test2_predictions.csv",
        index=False,
    )

    del ua_model
    K.clear_session()

    print(
        f"Processing seed {seed}: "
        "MV-UA-MTL-LSTM-AE"
    )

    with open(
        MV_SCALERS[seed],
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

    mv_model = load_model(
        MV_MODELS[seed],
        compile=False,
    )

    _, mv_test1_logs = mv_scores(
        mv_model,
        test1,
        obstacle_mean,
        obstacle_std,
    )

    mv_test2_windows, mv_test2_logs = mv_scores(
        mv_model,
        test2,
        obstacle_mean,
        obstacle_std,
    )

    mv_calibration = select_calibration(
        mv_test1_logs,
        "unsafe",
        [
            "safety_mean",
            "safety_max",
            "safety_p90",
            "safety_p95",
            "safety_top5mean",
        ],
    )

    mv_scores_selected = mv_test2_logs[
        mv_calibration["aggregation"]
    ].to_numpy(dtype=float)

    mv_true = mv_test2_logs[
        "unsafe"
    ].astype(int).to_numpy()

    mv_prediction = (
        mv_scores_selected
        >= mv_calibration["threshold"]
    ).astype(int)

    unsafe_results[seed] = {
        "y_true": mv_true,
        "scores": mv_scores_selected,
        "prediction": mv_prediction,
        "logs": mv_test2_logs,
        "aggregation": mv_calibration["aggregation"],
        "threshold": mv_calibration["threshold"],
        "f1": f1_score(
            mv_true,
            mv_prediction,
            zero_division=0,
        ),
    }

    unsafe_window_results[seed] = (
        mv_test2_windows.copy()
    )

    mv_output = mv_test2_logs.copy()
    mv_output["score"] = mv_scores_selected
    mv_output["prediction"] = mv_prediction
    mv_output.to_csv(
        OUTPUT_DIR
        / f"unsafe_seed{seed}_test2_predictions.csv",
        index=False,
    )

    summary_rows.extend([
        {
            "Seed": seed,
            "Task": "Uncertainty Detection",
            "Aggregation": ua_calibration[
                "aggregation"
            ],
            "Threshold": ua_calibration[
                "threshold"
            ],
            "F1-score": uncertainty_results[
                seed
            ]["f1"],
        },
        {
            "Seed": seed,
            "Task": "Unsafe-State Detection",
            "Aggregation": mv_calibration[
                "aggregation"
            ],
            "Threshold": mv_calibration[
                "threshold"
            ],
            "F1-score": unsafe_results[
                seed
            ]["f1"],
        },
    ])

    del mv_model
    K.clear_session()


summary = pd.DataFrame(summary_rows)
summary.to_csv(
    OUTPUT_DIR / "visual_results_summary.csv",
    index=False,
)


def representative_seed(results):
    values = {
        seed: result["f1"]
        for seed, result in results.items()
    }

    mean_value = np.mean(
        list(values.values())
    )

    return min(
        values,
        key=lambda seed: abs(
            values[seed] - mean_value
        ),
    )


uncertainty_representative = representative_seed(
    uncertainty_results
)

unsafe_representative = representative_seed(
    unsafe_results
)

print(
    "Representative uncertainty seed:",
    uncertainty_representative,
)

print(
    "Representative unsafe seed:",
    unsafe_representative,
)


# Confusion matrices
result = uncertainty_results[
    uncertainty_representative
]

create_confusion_matrix(
    result["y_true"],
    result["prediction"],
    (
        "Uncertainty Detection Confusion Matrix "
        f"(Representative Seed {uncertainty_representative})"
    ),
    "confusion_matrix_uncertainty",
)

result = unsafe_results[
    unsafe_representative
]

create_confusion_matrix(
    result["y_true"],
    result["prediction"],
    (
        "Unsafe-State Detection Confusion Matrix "
        f"(Representative Seed {unsafe_representative})"
    ),
    "confusion_matrix_unsafe_state",
)


# Three-seed ROC curves
create_roc_curve(
    uncertainty_results,
    "Three-Seed ROC Curves: Uncertainty Detection",
    "roc_curves_uncertainty_three_seeds",
)

create_roc_curve(
    unsafe_results,
    "Three-Seed ROC Curves: Unsafe-State Detection",
    "roc_curves_unsafe_three_seeds",
)


# Three-seed Precision–Recall curves
create_pr_curve(
    uncertainty_results,
    (
        "Three-Seed Precision–Recall Curves: "
        "Uncertainty Detection"
    ),
    "pr_curves_uncertainty_three_seeds",
)

create_pr_curve(
    unsafe_results,
    (
        "Three-Seed Precision–Recall Curves: "
        "Unsafe-State Detection"
    ),
    "pr_curves_unsafe_three_seeds",
)


# Corrected qualitative unsafe-state timeline
unsafe_seed_result = unsafe_results[
    unsafe_representative
]

unsafe_logs = unsafe_seed_result[
    "logs"
].copy()

unsafe_logs["score"] = unsafe_seed_result[
    "scores"
]

unsafe_logs["prediction"] = unsafe_seed_result[
    "prediction"
]

true_positive_logs = unsafe_logs[
    (unsafe_logs["unsafe"] == 1)
    & (unsafe_logs["prediction"] == 1)
    & (unsafe_logs["risky_windows"] > 0)
].copy()

if true_positive_logs.empty:
    true_positive_logs = unsafe_logs[
        unsafe_logs["unsafe"] == 1
    ].copy()

selected_log = true_positive_logs.sort_values(
    "score",
    ascending=False,
).iloc[0]

selected_folder = selected_log["log_folder"]
selected_name = selected_log["log_name"]

selected_windows = unsafe_window_results[
    unsafe_representative
]

selected_windows = selected_windows[
    (
        selected_windows["log_folder"]
        == selected_folder
    )
    & (
        selected_windows["log_name"]
        == selected_name
    )
].copy()

selected_windows = selected_windows.reset_index(
    drop=True
)

selected_windows["window_index"] = np.arange(
    len(selected_windows)
)

selected_windows.to_csv(
    OUTPUT_DIR
    / "qualitative_true_unsafe_test2_log.csv",
    index=False,
)

fig, ax = plt.subplots(
    figsize=(11, 5.5)
)

ax.plot(
    selected_windows["window_index"],
    selected_windows["safety_probability"],
    linewidth=2,
    label="Predicted unsafe probability",
)

risky_mask = selected_windows[
    "win_risky"
].astype(int).to_numpy()

ax.fill_between(
    selected_windows["window_index"],
    0,
    1,
    where=risky_mask == 1,
    alpha=0.20,
    transform=ax.get_xaxis_transform(),
    label="Ground-truth risky window",
)

aggregation_name = unsafe_seed_result[
    "aggregation"
]

aggregation_score = float(
    selected_log[aggregation_name]
)

threshold = float(
    unsafe_seed_result["threshold"]
)

information = (
    f"Ground truth: Unsafe\n"
    f"Prediction: Unsafe\n"
    f"Log aggregation: {aggregation_name}\n"
    f"Log score: {aggregation_score:.4f}\n"
    f"Decision threshold: {threshold:.4f}"
)

ax.text(
    0.985,
    0.96,
    information,
    transform=ax.transAxes,
    ha="right",
    va="top",
    bbox={
        "boxstyle": "round",
        "alpha": 0.85,
    },
)

ax.set_xlabel("Temporal Window Index")
ax.set_ylabel("Predicted Unsafe Probability")
ax.set_ylim(0, 1.03)
ax.set_title(
    "Qualitative Unsafe-State Prediction "
    "for a True Unsafe Test2 Flight Log"
)
ax.grid(alpha=0.25)
ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "qualitative_true_unsafe_timeline.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    OUTPUT_DIR
    / "qualitative_true_unsafe_timeline.pdf",
    bbox_inches="tight",
)

plt.close(fig)


print("\nFinal visual results completed: OK")
print("Output folder:", OUTPUT_DIR)

for path in sorted(
    OUTPUT_DIR.glob("*.png")
):
    print("Created:", path)
