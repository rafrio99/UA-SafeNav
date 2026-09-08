import json
from pathlib import Path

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


OUTPUT_DIR = Path("results/final_seed_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128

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

TEMPORAL_FEATURES = [
    "x_zero",
    "y_zero",
    "z_zero",
    "r_zero",
]


def top5_mean(values):
    values = np.asarray(values, dtype=float)
    k = min(5, len(values))
    return float(np.mean(np.sort(values)[-k:]))


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            average="binary",
            zero_division=0,
        )
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    try:
        auc = roc_auc_score(y_true, scores)
    except ValueError:
        auc = np.nan

    return {
        "Precision": float(precision),
        "Recall": float(recall),
        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "F1-score": float(f1),
        "AUC": float(auc),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def calibrate(data, target, score_columns):
    y_true = data[target].astype(int).to_numpy()
    rows = []

    for column in score_columns:
        scores = data[column].to_numpy(dtype=float)

        precision, recall, thresholds = (
            precision_recall_curve(y_true, scores)
        )

        if len(thresholds) == 0:
            continue

        f1_values = (
            2 * precision[:-1] * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        best_index = int(np.argmax(f1_values))
        threshold = float(thresholds[best_index])

        rows.append({
            "Aggregation": column,
            "Threshold": threshold,
            **calculate_metrics(
                y_true,
                scores,
                threshold,
            ),
        })

    results = pd.DataFrame(rows)

    return results.sort_values(
        ["F1-score", "Accuracy", "Precision"],
        ascending=False,
    ).reset_index(drop=True)


def evaluate_dataset(
    data,
    target,
    aggregation,
    threshold,
):
    return calculate_metrics(
        data[target].astype(int).to_numpy(),
        data[aggregation].to_numpy(dtype=float),
        threshold,
    )


def ua_log_scores(model, data):
    sequence = np.asarray(
        data["r_zero"].tolist(),
        dtype=np.float32,
    ).reshape(-1, 25, 1)

    prediction = model.predict(
        sequence,
        batch_size=BATCH_SIZE,
        verbose=0,
    )

    if isinstance(prediction, dict):
        reconstruction = prediction[
            list(prediction.keys())[0]
        ]
    elif isinstance(prediction, list):
        reconstruction = prediction[0]
    else:
        reconstruction = prediction

    error = np.mean(
        np.square(sequence - reconstruction),
        axis=(1, 2),
    )

    frame = pd.DataFrame({
        "log_folder": data["log_folder"],
        "log_name": data["log_name"],
        "uncertain": data["uncertain"].astype(int),
        "reconstruction_error": error,
    })

    return (
        frame.groupby(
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
                lambda x: np.percentile(x, 90),
            ),
            reconstruction_p95=(
                "reconstruction_error",
                lambda x: np.percentile(x, 95),
            ),
            reconstruction_top5mean=(
                "reconstruction_error",
                top5_mean,
            ),
        )
    )


def mv_log_scores(
    model,
    data,
    obstacle_mean,
    obstacle_std,
):
    channels = [
        np.asarray(
            data[column].tolist(),
            dtype=np.float32,
        )
        for column in TEMPORAL_FEATURES
    ]

    temporal = np.stack(channels, axis=-1)

    obstacle = (
        data["obstacle-distance"]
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
        safety = prediction["safety_output"]
    else:
        output_map = dict(
            zip(model.output_names, prediction)
        )
        safety = output_map["safety_output"]

    safety = np.asarray(safety).reshape(-1)

    frame = pd.DataFrame({
        "log_folder": data["log_folder"],
        "log_name": data["log_name"],
        "unsafe": data["unsafe"].astype(int),
        "safety_probability": safety,
    })

    return (
        frame.groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            unsafe=("unsafe", "max"),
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
                top5_mean,
            ),
        )
    )


for path in [
    *UA_MODELS.values(),
    *MV_MODELS.values(),
    *MV_SCALERS.values(),
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


print("Loading Test1 and Test2 datasets...")

test1 = CNNModel.extract_dataset(
    "datasets/test1_dataset.csv"
).copy()

test2 = CNNModel.extract_dataset(
    "datasets/test2_dataset.csv"
).copy()

all_rows = []
calibration_rows = []

for seed in [42, 52, 62]:
    print(f"\n===== SEED {seed}: UA-LSTM-AE =====")

    ua_model = load_model(
        UA_MODELS[seed],
        compile=False,
    )

    ua_test1 = ua_log_scores(ua_model, test1)
    ua_test2 = ua_log_scores(ua_model, test2)

    ua_calibration = calibrate(
        ua_test1,
        "uncertain",
        [
            "reconstruction_mean",
            "reconstruction_max",
            "reconstruction_p90",
            "reconstruction_p95",
            "reconstruction_top5mean",
        ],
    )

    ua_best = ua_calibration.iloc[0]

    for _, row in ua_calibration.iterrows():
        calibration_rows.append({
            "Seed": seed,
            "Task": "Uncertainty Detection",
            **row.to_dict(),
        })

    for dataset_name, dataset in [
        ("Test1-Calibration", ua_test1),
        ("Test2-Evaluation", ua_test2),
    ]:
        metrics = evaluate_dataset(
            dataset,
            "uncertain",
            ua_best["Aggregation"],
            float(ua_best["Threshold"]),
        )

        all_rows.append({
            "Seed": seed,
            "Model": "UA-LSTM-AE",
            "Dataset": dataset_name,
            "Task": "Uncertainty Detection",
            "Aggregation": ua_best["Aggregation"],
            "Threshold": float(
                ua_best["Threshold"]
            ),
            **metrics,
        })

    del ua_model

    print(f"===== SEED {seed}: MV-UA-MTL-LSTM-AE =====")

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

    mv_test1 = mv_log_scores(
        mv_model,
        test1,
        obstacle_mean,
        obstacle_std,
    )

    mv_test2 = mv_log_scores(
        mv_model,
        test2,
        obstacle_mean,
        obstacle_std,
    )

    mv_calibration = calibrate(
        mv_test1,
        "unsafe",
        [
            "safety_mean",
            "safety_max",
            "safety_p90",
            "safety_p95",
            "safety_top5mean",
        ],
    )

    mv_best = mv_calibration.iloc[0]

    for _, row in mv_calibration.iterrows():
        calibration_rows.append({
            "Seed": seed,
            "Task": "Unsafe-State Detection",
            **row.to_dict(),
        })

    for dataset_name, dataset in [
        ("Test1-Calibration", mv_test1),
        ("Test2-Evaluation", mv_test2),
    ]:
        metrics = evaluate_dataset(
            dataset,
            "unsafe",
            mv_best["Aggregation"],
            float(mv_best["Threshold"]),
        )

        all_rows.append({
            "Seed": seed,
            "Model": "MV-UA-MTL-LSTM-AE",
            "Dataset": dataset_name,
            "Task": "Unsafe-State Detection",
            "Aggregation": mv_best["Aggregation"],
            "Threshold": float(
                mv_best["Threshold"]
            ),
            **metrics,
        })

    del mv_model


per_seed = pd.DataFrame(all_rows)

per_seed.to_csv(
    OUTPUT_DIR / "three_seed_metrics.csv",
    index=False,
)

pd.DataFrame(calibration_rows).to_csv(
    OUTPUT_DIR / "three_seed_calibration_details.csv",
    index=False,
)

test2_results = per_seed[
    per_seed["Dataset"] == "Test2-Evaluation"
].copy()

metric_columns = [
    "Precision",
    "Recall",
    "Accuracy",
    "F1-score",
    "AUC",
]

summary_rows = []

for (model, task), group in test2_results.groupby(
    ["Model", "Task"]
):
    row = {
        "Model": model,
        "Task": task,
        "Number_of_Seeds": len(group),
    }

    for metric in metric_columns:
        row[f"{metric}_Mean"] = float(
            group[metric].mean()
        )
        row[f"{metric}_SD"] = float(
            group[metric].std(ddof=1)
        )
        row[f"{metric}_Mean_SD"] = (
            f"{group[metric].mean():.4f} ± "
            f"{group[metric].std(ddof=1):.4f}"
        )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUTPUT_DIR / "three_seed_mean_std_summary.csv",
    index=False,
)

print("\n===== THREE-SEED TEST2 RESULTS =====")
print(
    test2_results[
        [
            "Seed",
            "Model",
            "Task",
            "Precision",
            "Recall",
            "Accuracy",
            "F1-score",
            "AUC",
        ]
    ].to_string(index=False)
)

print("\n===== MEAN ± STANDARD DEVIATION =====")
print(
    summary[
        [
            "Model",
            "Task",
            "Precision_Mean_SD",
            "Recall_Mean_SD",
            "Accuracy_Mean_SD",
            "F1-score_Mean_SD",
            "AUC_Mean_SD",
        ]
    ].to_string(index=False)
)

print("\nThree-seed evaluation completed: OK")
print(
    "Saved:",
    OUTPUT_DIR / "three_seed_mean_std_summary.csv",
)
