import argparse
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]

OFFICIAL_REPO = (
    ROOT
    / "reviewer2_revision"
    / "baselines"
    / "TimeSeriesLibrary_official"
)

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
    / "timesnet"
)

MODEL_DIR = (
    ROOT
    / "reviewer2_revision"
    / "baselines"
    / "timesnet_uasafenav"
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


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_timesnet():
    repo = str(OFFICIAL_REPO)

    if repo not in sys.path:
        sys.path.insert(0, repo)

    from models.TimesNet import Model

    return Model


def build_model(device):
    Model = load_timesnet()

    cfg = SimpleNamespace(
        task_name="classification",
        seq_len=25,
        label_len=0,
        pred_len=0,
        top_k=3,
        num_kernels=6,
        enc_in=5,
        c_out=2,
        d_model=32,
        embed="timeF",
        freq="h",
        dropout=0.1,
        e_layers=2,
        d_ff=64,
        num_class=2,
    )

    return Model(cfg).to(device)


def load_processed(split):
    path = PROCESSED_DIR / f"{split}_processed.pkl"

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_pickle(path)


def prepare_train_validation(train_df, seed):
    log_table = (
        train_df
        .groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            log_risky=("win_risky", "max")
        )
    )

    train_logs, val_logs = train_test_split(
        log_table,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
        stratify=log_table["log_risky"],
    )

    train_data = train_df.merge(
        train_logs[
            ["log_folder", "log_name"]
        ],
        on=["log_folder", "log_name"],
        how="inner",
    )

    val_data = train_df.merge(
        val_logs[
            ["log_folder", "log_name"]
        ],
        on=["log_folder", "log_name"],
        how="inner",
    )

    return train_data, val_data


def fit_obstacle_scaler(train_data):
    values = (
        train_data[OBSTACLE_FEATURE]
        .to_numpy(dtype=np.float32)
    )

    mean = float(np.mean(values))
    std = float(np.std(values))

    if std < 1e-8:
        std = 1.0

    return mean, std


def build_input_tensor(
    df,
    obstacle_mean,
    obstacle_std,
):
    channels = []

    for column in TEMPORAL_FEATURES:
        arr = np.asarray(
            df[column].tolist(),
            dtype=np.float32,
        )

        if (
            arr.ndim != 2
            or arr.shape[1] != 25
        ):
            raise ValueError(
                f"Unexpected {column} shape: "
                f"{arr.shape}"
            )

        channels.append(arr)

    temporal = np.stack(
        channels,
        axis=-1,
    )

    obstacle = (
        df[OBSTACLE_FEATURE]
        .to_numpy(dtype=np.float32)
    )

    obstacle = (
        obstacle - obstacle_mean
    ) / obstacle_std

    obstacle = np.repeat(
        obstacle[:, None, None],
        25,
        axis=1,
    )

    x = np.concatenate(
        [temporal, obstacle],
        axis=-1,
    )

    if x.shape[1:] != (25, 5):
        raise ValueError(
            f"Unexpected input shape: {x.shape}"
        )

    return x


def labels_array(df):
    return (
        df["win_risky"]
        .astype(int)
        .to_numpy(dtype=np.int64)
    )


def make_loader(
    x,
    y,
    batch_size,
    shuffle,
):
    x_tensor = torch.tensor(
        x,
        dtype=torch.float32,
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.long,
    )

    dataset = TensorDataset(
        x_tensor,
        y_tensor,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


def run_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    training,
):
    if training:
        model.train()
    else:
        model.eval()

    losses = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        mask = torch.ones(
            x.shape[0],
            x.shape[1],
            dtype=torch.float32,
            device=device,
        )

        if training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(
            training
        ):
            logits = model(
                x,
                mask,
                None,
                None,
            )

            loss = criterion(
                logits,
                y,
            )

            if training:
                loss.backward()
                optimizer.step()

        losses.append(
            float(
                loss.detach().cpu()
            )
        )

    return float(
        np.mean(losses)
    )


def train_model(
    train_x,
    train_y,
    val_x,
    val_y,
    seed,
    max_epochs,
    batch_size,
    lr,
    patience,
    device,
):
    set_seed(seed)

    model = build_model(device)

    # Official Time-Series-Library classification setup:
    # Adam + CrossEntropyLoss.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
    )

    criterion = nn.CrossEntropyLoss()

    train_loader = make_loader(
        train_x,
        train_y,
        batch_size,
        True,
    )

    val_loader = make_loader(
        val_x,
        val_y,
        batch_size,
        False,
    )

    best_val = np.inf
    best_state = None
    wait = 0
    history = []

    for epoch in range(
        1,
        max_epochs + 1,
    ):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            True,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            None,
            criterion,
            device,
            False,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        print(
            f"Seed {seed} | "
            f"Epoch {epoch:03d} | "
            f"train={train_loss:.8f} | "
            f"val={val_loss:.8f}"
        )

        if val_loss < best_val - 1e-10:
            best_val = val_loss
            best_state = copy.deepcopy(
                model.state_dict()
            )
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            print(
                f"Early stopping at epoch "
                f"{epoch}"
            )
            break

    if best_state is None:
        raise RuntimeError(
            "No valid TimesNet checkpoint."
        )

    model.load_state_dict(
        best_state
    )

    pd.DataFrame(
        history
    ).to_csv(
        OUTPUT_DIR
        / f"seed{seed}_training_history.csv",
        index=False,
    )

    return (
        model,
        best_state,
        best_val,
        len(history),
    )


@torch.no_grad()
def window_scores(
    model,
    df,
    obstacle_mean,
    obstacle_std,
    batch_size,
    device,
):
    model.eval()

    x = build_input_tensor(
        df,
        obstacle_mean,
        obstacle_std,
    )

    dummy_y = np.zeros(
        len(x),
        dtype=np.int64,
    )

    loader = make_loader(
        x,
        dummy_y,
        batch_size,
        False,
    )

    scores = []

    for batch_x, _ in loader:
        batch_x = batch_x.to(device)

        mask = torch.ones(
            batch_x.shape[0],
            25,
            dtype=torch.float32,
            device=device,
        )

        logits = model(
            batch_x,
            mask,
            None,
            None,
        )

        probability = torch.softmax(
            logits,
            dim=-1,
        )[:, 1]

        scores.extend(
            probability
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

    if len(scores) != len(df):
        raise RuntimeError(
            "Window score count mismatch."
        )

    out = df[
        [
            "log_folder",
            "log_name",
            "win_risky",
        ]
    ].copy()

    out["window_score"] = np.asarray(
        scores,
        dtype=float,
    )

    return out


def top5_mean(values):
    arr = np.asarray(
        values,
        dtype=float,
    )

    k = min(
        5,
        len(arr),
    )

    return float(
        np.mean(
            np.partition(
                arr,
                -k,
            )[-k:]
        )
    )


def aggregate_scores(window_df):
    logs = (
        window_df
        .groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            unsafe=("win_risky", "max"),
            score_mean=("window_score", "mean"),
            score_max=("window_score", "max"),
            score_p90=(
                "window_score",
                lambda x:
                np.percentile(x, 90),
            ),
            score_p95=(
                "window_score",
                lambda x:
                np.percentile(x, 95),
            ),
            score_top5mean=(
                "window_score",
                top5_mean,
            ),
        )
    )

    logs["unsafe"] = (
        logs["unsafe"]
        .astype(int)
    )

    return logs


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
    columns = [
        "score_mean",
        "score_max",
        "score_p90",
        "score_p95",
        "score_top5mean",
    ]

    y_true = (
        test1_logs["unsafe"]
        .astype(int)
        .to_numpy()
    )

    rows = []

    for column in columns:
        scores = (
            test1_logs[column]
            .to_numpy(dtype=float)
        )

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
            np.argmax(
                f1_values
            )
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

    result = pd.DataFrame(rows)

    return result.sort_values(
        [
            "F1-score",
            "Accuracy",
            "Precision",
        ],
        ascending=False,
    ).reset_index(drop=True)


def evaluate_fixed(
    logs,
    aggregation,
    threshold,
):
    y_true = (
        logs["unsafe"]
        .astype(int)
        .to_numpy()
    )

    scores = (
        logs[aggregation]
        .to_numpy(dtype=float)
    )

    return calculate_metrics(
        y_true,
        scores,
        threshold,
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required."
        )

    device = torch.device("cuda:0")

    print("Device:", device)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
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

    train_data, val_data = (
        prepare_train_validation(
            train_df,
            args.seed,
        )
    )

    obstacle_mean, obstacle_std = (
        fit_obstacle_scaler(
            train_data
        )
    )

    train_x = build_input_tensor(
        train_data,
        obstacle_mean,
        obstacle_std,
    )

    val_x = build_input_tensor(
        val_data,
        obstacle_mean,
        obstacle_std,
    )

    train_y = labels_array(
        train_data
    )
    val_y = labels_array(
        val_data
    )

    print(
        "Training windows:",
        len(train_x),
    )
    print(
        "Validation windows:",
        len(val_x),
    )
    print(
        "Obstacle mean:",
        obstacle_mean,
    )
    print(
        "Obstacle std:",
        obstacle_std,
    )

    (
        model,
        best_state,
        best_val,
        epochs,
    ) = train_model(
        train_x,
        train_y,
        val_x,
        val_y,
        args.seed,
        args.max_epochs,
        args.batch_size,
        args.lr,
        args.patience,
        device,
    )

    torch.save(
        {
            "seed": args.seed,
            "state_dict": best_state,
            "best_val_loss": best_val,
            "epochs": epochs,
            "obstacle_mean": obstacle_mean,
            "obstacle_std": obstacle_std,
            "window_length": 25,
            "input_features": (
                TEMPORAL_FEATURES
                + [OBSTACLE_FEATURE]
            ),
        },
        MODEL_DIR
        / f"timesnet_seed{args.seed}.pt",
    )

    test1_windows = window_scores(
        model,
        test1_df,
        obstacle_mean,
        obstacle_std,
        args.batch_size,
        device,
    )

    test2_windows = window_scores(
        model,
        test2_df,
        obstacle_mean,
        obstacle_std,
        args.batch_size,
        device,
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

    if calibration.empty:
        raise RuntimeError(
            "No valid calibration result."
        )

    best = calibration.iloc[0]

    aggregation = str(
        best["Aggregation"]
    )
    threshold = float(
        best["Threshold"]
    )

    metrics = evaluate_fixed(
        test2_logs,
        aggregation,
        threshold,
    )

    calibration.to_csv(
        OUTPUT_DIR
        / f"seed{args.seed}_test1_calibration.csv",
        index=False,
    )

    test1_logs.to_csv(
        OUTPUT_DIR
        / f"seed{args.seed}_test1_log_scores.csv",
        index=False,
    )

    test2_logs.to_csv(
        OUTPUT_DIR
        / f"seed{args.seed}_test2_log_scores.csv",
        index=False,
    )

    result = {
        "Model": "TimesNet",
        "Task": "Unsafe-State Detection",
        "Seed": args.seed,
        "Aggregation": aggregation,
        "Threshold": threshold,
        "Best_Validation_Loss": float(
            best_val
        ),
        "Epochs": int(epochs),
        **metrics,
    }

    pd.DataFrame(
        [result]
    ).to_csv(
        OUTPUT_DIR
        / f"seed{args.seed}_test2_metrics.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR
        / f"seed{args.seed}_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        "\n===== TIMESNET TEST2 RESULT ====="
    )

    for key, value in result.items():
        print(f"{key}: {value}")

    print(
        "\nTIMESNET UA-SAFENAV RUN COMPLETE"
    )


if __name__ == "__main__":
    main()
