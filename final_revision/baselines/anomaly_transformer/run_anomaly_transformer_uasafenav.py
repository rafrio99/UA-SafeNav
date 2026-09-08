import argparse
import copy
import json
import random
import sys
from pathlib import Path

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
    / "AnomalyTransformer_official"
)

# Reuse the exact preprocessing cache created from the
# submitted UA-SafeNav pipeline.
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
    / "anomaly_transformer"
)

MODEL_DIR = (
    ROOT
    / "reviewer2_revision"
    / "baselines"
    / "anomaly_transformer_uasafenav"
    / "models"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model_class():
    repo = str(OFFICIAL_REPO)

    if repo not in sys.path:
        sys.path.insert(0, repo)

    from model.AnomalyTransformer import AnomalyTransformer

    return AnomalyTransformer


def build_model(device):
    AnomalyTransformer = load_model_class()

    model = AnomalyTransformer(
        win_size=25,
        enc_in=1,
        c_out=1,
        d_model=512,
        n_heads=8,
        e_layers=3,
        d_ff=512,
        dropout=0.0,
        activation="gelu",
        output_attention=True,
    )

    return model.to(device)


def load_processed(split):
    path = PROCESSED_DIR / f"{split}_processed.pkl"

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_pickle(path)


def prepare_nominal_train_split(train_df, seed):
    # Same nominal criterion used by submitted UA-LSTM-AE.
    nominal = train_df[
        train_df["win_dist_0_10"] > 3
    ].copy()

    unique_logs = (
        nominal[
            ["log_folder", "log_name"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    train_logs, val_logs = train_test_split(
        unique_logs,
        test_size=0.20,
        random_state=seed,
        shuffle=True,
    )

    train_data = nominal.merge(
        train_logs,
        on=["log_folder", "log_name"],
        how="inner",
    )

    val_data = nominal.merge(
        val_logs,
        on=["log_folder", "log_name"],
        how="inner",
    )

    return train_data, val_data


def sequence_array(df):
    x = np.asarray(
        df["r_zero"].tolist(),
        dtype=np.float32,
    )

    if x.ndim != 2 or x.shape[1] != 25:
        raise ValueError(
            f"Unexpected r_zero shape: {x.shape}"
        )

    return x[..., np.newaxis]


def make_loader(x, batch_size, shuffle):
    tensor = torch.tensor(
        x,
        dtype=torch.float32,
    )

    dataset = TensorDataset(tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


# Exact KL expression from the official solver.py.
def my_kl_loss(p, q):
    res = p * (
        torch.log(p + 0.0001)
        - torch.log(q + 0.0001)
    )

    return torch.mean(
        torch.sum(res, dim=-1),
        dim=1,
    )


def normalize_prior(prior, win_size):
    return (
        prior
        / torch.unsqueeze(
            torch.sum(
                prior,
                dim=-1
            ),
            dim=-1,
        ).repeat(
            1,
            1,
            1,
            win_size,
        )
    )


def association_losses(series, prior, win_size):
    series_loss = 0.0
    prior_loss = 0.0

    for u in range(len(prior)):
        normalized_prior = normalize_prior(
            prior[u],
            win_size,
        )

        # Same minimax association-discrepancy structure
        # as the official Anomaly Transformer solver.
        series_loss = (
            series_loss
            + torch.mean(
                my_kl_loss(
                    series[u],
                    normalized_prior.detach(),
                )
            )
            + torch.mean(
                my_kl_loss(
                    normalized_prior.detach(),
                    series[u],
                )
            )
        )

        prior_loss = (
            prior_loss
            + torch.mean(
                my_kl_loss(
                    normalized_prior,
                    series[u].detach(),
                )
            )
            + torch.mean(
                my_kl_loss(
                    series[u].detach(),
                    normalized_prior,
                )
            )
        )

    series_loss = series_loss / len(prior)
    prior_loss = prior_loss / len(prior)

    return series_loss, prior_loss


def run_train_epoch(
    model,
    loader,
    optimizer,
    device,
    k,
):
    model.train()

    criterion = nn.MSELoss()

    loss1_values = []
    loss2_values = []
    rec_values = []

    for (batch,) in loader:
        batch = batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        output, series, prior, _ = model(batch)

        series_loss, prior_loss = (
            association_losses(
                series,
                prior,
                25,
            )
        )

        rec_loss = criterion(
            output,
            batch,
        )

        loss1 = (
            rec_loss
            - k * series_loss
        )

        loss2 = (
            rec_loss
            + k * prior_loss
        )

        # Official minimax strategy.
        loss1.backward(
            retain_graph=True
        )

        loss2.backward()

        optimizer.step()

        loss1_values.append(
            float(
                loss1.detach().cpu()
            )
        )

        loss2_values.append(
            float(
                loss2.detach().cpu()
            )
        )

        rec_values.append(
            float(
                rec_loss.detach().cpu()
            )
        )

    return (
        float(
            np.mean(loss1_values)
        ),
        float(
            np.mean(loss2_values)
        ),
        float(
            np.mean(rec_values)
        ),
    )


@torch.no_grad()
def run_validation(
    model,
    loader,
    device,
    k,
):
    model.eval()

    criterion = nn.MSELoss()

    loss1_values = []
    loss2_values = []
    rec_values = []

    for (batch,) in loader:
        batch = batch.to(device)

        output, series, prior, _ = model(
            batch
        )

        series_loss, prior_loss = (
            association_losses(
                series,
                prior,
                25,
            )
        )

        rec_loss = criterion(
            output,
            batch,
        )

        loss1 = (
            rec_loss
            - k * series_loss
        )

        loss2 = (
            rec_loss
            + k * prior_loss
        )

        loss1_values.append(
            float(
                loss1.detach().cpu()
            )
        )

        loss2_values.append(
            float(
                loss2.detach().cpu()
            )
        )

        rec_values.append(
            float(
                rec_loss.detach().cpu()
            )
        )

    return (
        float(
            np.mean(loss1_values)
        ),
        float(
            np.mean(loss2_values)
        ),
        float(
            np.mean(rec_values)
        ),
    )


def adjust_learning_rate(
    optimizer,
    epoch,
    initial_lr,
):
    # Same schedule used in the official solver.
    lr = initial_lr * (
        0.5 ** ((epoch - 1) // 1)
    )

    for group in optimizer.param_groups:
        group["lr"] = lr

    return lr


def train_model(
    train_x,
    val_x,
    seed,
    max_epochs,
    batch_size,
    learning_rate,
    patience,
    k,
    device,
):
    set_seed(seed)

    model = build_model(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    train_loader = make_loader(
        train_x,
        batch_size,
        shuffle=True,
    )

    val_loader = make_loader(
        val_x,
        batch_size,
        shuffle=False,
    )

    best_val_rec = np.inf
    best_state = None
    wait = 0

    history = []

    for epoch in range(
        1,
        max_epochs + 1,
    ):
        current_lr = (
            adjust_learning_rate(
                optimizer,
                epoch,
                learning_rate,
            )
        )

        (
            train_loss1,
            train_loss2,
            train_rec,
        ) = run_train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            k,
        )

        (
            val_loss1,
            val_loss2,
            val_rec,
        ) = run_validation(
            model,
            val_loader,
            device,
            k,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss1": train_loss1,
                "train_loss2": train_loss2,
                "train_rec_loss": train_rec,
                "val_loss1": val_loss1,
                "val_loss2": val_loss2,
                "val_rec_loss": val_rec,
                "lr": current_lr,
            }
        )

        print(
            f"Seed {seed} | "
            f"Epoch {epoch:03d} | "
            f"train_rec={train_rec:.8f} | "
            f"val_rec={val_rec:.8f} | "
            f"L1={val_loss1:.8f} | "
            f"L2={val_loss2:.8f}"
        )

        # Validation reconstruction loss is used only
        # for checkpoint selection / early stopping.
        if val_rec < (
            best_val_rec - 1e-10
        ):
            best_val_rec = val_rec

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
            "No valid checkpoint obtained."
        )

    model.load_state_dict(best_state)

    pd.DataFrame(
        history
    ).to_csv(
        OUTPUT_DIR
        / f"seed{seed}_training_history.csv",
        index=False,
    )

    torch.save(
        {
            "seed": seed,
            "state_dict": best_state,
            "best_val_rec_loss": (
                best_val_rec
            ),
            "window_length": 25,
            "input_feature": "r_zero",
            "k": k,
            "learning_rate": (
                learning_rate
            ),
        },
        MODEL_DIR
        / f"anomaly_transformer_seed{seed}.pt",
    )

    return (
        model,
        best_val_rec,
        len(history),
    )


@torch.no_grad()
def window_scores(
    model,
    df,
    batch_size,
    device,
    temperature,
):
    model.eval()

    x = sequence_array(df)

    loader = make_loader(
        x,
        batch_size,
        shuffle=False,
    )

    all_scores = []

    criterion = nn.MSELoss(
        reduction="none"
    )

    for (batch,) in loader:
        batch = batch.to(device)

        output, series, prior, _ = model(
            batch
        )

        # Point-wise reconstruction loss.
        rec_loss = torch.mean(
            criterion(
                batch,
                output,
            ),
            dim=-1,
        )

        series_energy = None
        prior_energy = None

        for u in range(len(prior)):
            normalized_prior = (
                normalize_prior(
                    prior[u],
                    25,
                )
            )

            s = (
                my_kl_loss(
                    series[u],
                    normalized_prior.detach(),
                )
                * temperature
            )

            p = (
                my_kl_loss(
                    normalized_prior,
                    series[u].detach(),
                )
                * temperature
            )

            if series_energy is None:
                series_energy = s
                prior_energy = p
            else:
                series_energy = (
                    series_energy + s
                )

                prior_energy = (
                    prior_energy + p
                )

        # Official association-based anomaly energy.
        metric = torch.softmax(
            -series_energy
            - prior_energy,
            dim=-1,
        )

        point_energy = (
            metric
            * rec_loss
        )

        # UA-SafeNav requires one score per
        # 25-step flight-log window.
        # Mean reduction matches the existing
        # reconstruction-error window scoring.
        score = torch.mean(
            point_energy,
            dim=-1,
        )

        all_scores.extend(
            score.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    if len(all_scores) != len(df):
        raise RuntimeError(
            "Window-score count mismatch."
        )

    out = df[
        [
            "log_folder",
            "log_name",
            "uncertain",
        ]
    ].copy()

    out["window_score"] = (
        np.asarray(
            all_scores,
            dtype=float,
        )
    )

    return out


def top5_mean(values):
    arr = np.asarray(
        values,
        dtype=float,
    )

    if len(arr) == 0:
        return np.nan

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
    result = (
        window_df
        .groupby(
            [
                "log_folder",
                "log_name",
            ],
            as_index=False,
        )
        .agg(
            uncertain=(
                "uncertain",
                "max",
            ),
            score_mean=(
                "window_score",
                "mean",
            ),
            score_max=(
                "window_score",
                "max",
            ),
            score_p90=(
                "window_score",
                lambda x:
                np.percentile(
                    x,
                    90,
                ),
            ),
            score_p95=(
                "window_score",
                lambda x:
                np.percentile(
                    x,
                    95,
                ),
            ),
            score_top5mean=(
                "window_score",
                top5_mean,
            ),
        )
    )

    result["uncertain"] = (
        result["uncertain"]
        .astype(int)
    )

    return result


def calculate_metrics(
    y_true,
    scores,
    threshold,
):
    predictions = (
        scores > threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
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
        "Precision": (
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "Recall": (
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "Accuracy": (
            accuracy_score(
                y_true,
                predictions,
            )
        ),
        "F1-score": (
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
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
        test1_logs["uncertain"]
        .astype(int)
        .to_numpy()
    )

    rows = []

    for column in columns:
        scores = (
            test1_logs[column]
            .to_numpy(dtype=float)
        )

        (
            precision,
            recall,
            thresholds,
        ) = precision_recall_curve(
            y_true,
            scores,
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

        best_index = int(
            np.argmax(
                f1_values
            )
        )

        threshold = float(
            thresholds[
                best_index
            ]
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

    results = pd.DataFrame(
        rows
    )

    return (
        results
        .sort_values(
            [
                "F1-score",
                "Accuracy",
                "Precision",
            ],
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


def evaluate_fixed(
    logs,
    aggregation,
    threshold,
):
    y_true = (
        logs["uncertain"]
        .astype(int)
        .to_numpy()
    )

    scores = (
        logs[aggregation]
        .to_numpy(
            dtype=float
        )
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
        default=100,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--k",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=50.0,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required."
        )

    device = torch.device(
        "cuda:0"
    )

    print(
        "Device:",
        device,
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(
            0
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

    train_data, val_data = (
        prepare_nominal_train_split(
            train_df,
            args.seed,
        )
    )

    train_x = sequence_array(
        train_data
    )

    val_x = sequence_array(
        val_data
    )

    print(
        "Nominal training windows:",
        len(train_x),
    )

    print(
        "Nominal validation windows:",
        len(val_x),
    )

    print(
        "Training logs:",
        train_data[
            [
                "log_folder",
                "log_name",
            ]
        ]
        .drop_duplicates()
        .shape[0],
    )

    print(
        "Validation logs:",
        val_data[
            [
                "log_folder",
                "log_name",
            ]
        ]
        .drop_duplicates()
        .shape[0],
    )

    (
        model,
        best_val,
        epochs,
    ) = train_model(
        train_x=train_x,
        val_x=val_x,
        seed=args.seed,
        max_epochs=(
            args.max_epochs
        ),
        batch_size=(
            args.batch_size
        ),
        learning_rate=args.lr,
        patience=args.patience,
        k=args.k,
        device=device,
    )

    test1_windows = (
        window_scores(
            model,
            test1_df,
            args.batch_size,
            device,
            args.temperature,
        )
    )

    test2_windows = (
        window_scores(
            model,
            test2_df,
            args.batch_size,
            device,
            args.temperature,
        )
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

    test2_metrics = evaluate_fixed(
        test2_logs,
        aggregation,
        threshold,
    )

    calibration.to_csv(
        OUTPUT_DIR
        / (
            f"seed{args.seed}"
            "_test1_calibration.csv"
        ),
        index=False,
    )

    test1_logs.to_csv(
        OUTPUT_DIR
        / (
            f"seed{args.seed}"
            "_test1_log_scores.csv"
        ),
        index=False,
    )

    test2_logs.to_csv(
        OUTPUT_DIR
        / (
            f"seed{args.seed}"
            "_test2_log_scores.csv"
        ),
        index=False,
    )

    result = {
        "Model": (
            "Anomaly Transformer"
        ),
        "Task": (
            "Uncertainty Detection"
        ),
        "Seed": args.seed,
        "Aggregation": aggregation,
        "Threshold": threshold,
        "Best_Validation_Loss": (
            float(best_val)
        ),
        "Epochs": int(epochs),
        **test2_metrics,
    }

    pd.DataFrame(
        [result]
    ).to_csv(
        OUTPUT_DIR
        / (
            f"seed{args.seed}"
            "_test2_metrics.csv"
        ),
        index=False,
    )

    with open(
        OUTPUT_DIR
        / (
            f"seed{args.seed}"
            "_summary.json"
        ),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        "\n===== ANOMALY TRANSFORMER "
        "TEST2 RESULT ====="
    )

    for key, value in result.items():
        print(
            f"{key}: {value}"
        )

    print(
        "\nANOMALY TRANSFORMER "
        "UA-SAFENAV RUN COMPLETE"
    )


if __name__ == "__main__":
    main()
