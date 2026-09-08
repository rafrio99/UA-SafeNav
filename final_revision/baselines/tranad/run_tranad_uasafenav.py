import argparse
import copy
import json
import os
import random
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = ROOT / "reviewer2_revision" / "baselines" / "tranad_uasafenav"
PROCESSED_DIR = BASE_DIR / "processed"
OUTPUT_DIR = ROOT / "reviewer2_revision" / "outputs" / "tranad"
MODEL_DIR = BASE_DIR / "models"

OFFICIAL_REPO = (
    ROOT
    / "reviewer2_revision"
    / "baselines"
    / "TranAD_official"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_official_tranad():
    repo = str(OFFICIAL_REPO)
    if repo not in sys.path:
        sys.path.insert(0, repo)

    # TranAD itself does not use DGL, but official models.py imports it
    # for other architectures.
    if "dgl" not in sys.modules:
        dgl = types.ModuleType("dgl")
        dgl_nn = types.ModuleType("dgl.nn")
        dgl_nn.GATConv = object
        dgl.nn = dgl_nn
        sys.modules["dgl"] = dgl
        sys.modules["dgl.nn"] = dgl_nn

    # Prevent the old TranAD argument parser from consuming this
    # wrapper's command-line arguments during import.
    saved_argv = sys.argv[:]
    sys.argv = [sys.argv[0]]

    try:
        import src.dlutils as dlu

        # Compatibility patches for PyTorch 2.6.
        old_enc = dlu.TransformerEncoderLayer.forward

        def enc_forward_compat(
            self,
            src,
            src_mask=None,
            src_key_padding_mask=None,
            is_causal=False,
        ):
            return old_enc(
                self,
                src,
                src_mask,
                src_key_padding_mask,
            )

        old_dec = dlu.TransformerDecoderLayer.forward

        def dec_forward_compat(
            self,
            tgt,
            memory,
            tgt_mask=None,
            memory_mask=None,
            tgt_key_padding_mask=None,
            memory_key_padding_mask=None,
            tgt_is_causal=False,
            memory_is_causal=False,
        ):
            return old_dec(
                self,
                tgt,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
            )

        dlu.TransformerEncoderLayer.forward = enc_forward_compat
        dlu.TransformerDecoderLayer.forward = dec_forward_compat

        from src.models import TranAD
        from src.dlutils import PositionalEncoding

    finally:
        sys.argv = saved_argv

    return TranAD, PositionalEncoding


def build_model(device):
    TranAD, PositionalEncoding = load_official_tranad()

    model = TranAD(1)

    # Adapt only the temporal-window length to the UA-SafeNav
    # experimental protocol.
    model.n_window = 25
    model.n = model.n_feats * model.n_window
    model.pos_encoder = PositionalEncoding(
        2 * model.n_feats,
        0.1,
        model.n_window,
    )

    return model.double().to(device)


def load_processed(split):
    return pd.read_pickle(
        PROCESSED_DIR / f"{split}_processed.pkl"
    )


def prepare_nominal_train_split(train_df, seed):
    # Same nominal criterion used by submitted UA-LSTM-AE.
    nominal = train_df[
        train_df["win_dist_0_10"] > 3
    ].copy()

    logs = (
        nominal[["log_folder", "log_name"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    train_logs, val_logs = train_test_split(
        logs,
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
        dtype=np.float64,
    )

    if x.ndim != 2 or x.shape[1] != 25:
        raise ValueError(
            f"Unexpected r_zero shape: {x.shape}"
        )

    return x[..., np.newaxis]


def make_loader(x, batch_size, shuffle):
    tensor = torch.tensor(
        x,
        dtype=torch.float64,
    )

    dataset = TensorDataset(tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


def tranad_batch(model, batch, device):
    # Input batch: [B, 25, 1]
    batch = batch.to(device)

    # TranAD expects [window, batch, features].
    window = batch.permute(1, 0, 2)

    # Official TranAD predicts the current/final point from the
    # temporal window.
    target = window[-1:, :, :]

    x1, x2 = model(window, target)

    return target, x1, x2


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch,
    training,
):
    mse = nn.MSELoss(reduction="none")

    if training:
        model.train()
    else:
        model.eval()

    epoch_losses = []

    for (batch,) in loader:
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            target, x1, x2 = tranad_batch(
                model,
                batch,
                device,
            )

            n = epoch + 1

            loss_elements = (
                (1.0 / n) * mse(x1, target)
                + (1.0 - 1.0 / n) * mse(x2, target)
            )

            loss = loss_elements.mean()

            if training:
                loss.backward()
                optimizer.step()

        epoch_losses.append(float(loss.detach().cpu()))

    return float(np.mean(epoch_losses))


def train_model(
    train_x,
    val_x,
    seed,
    max_epochs,
    batch_size,
    lr,
    patience,
    device,
):
    set_seed(seed)

    model = build_model(device)

    train_loader = make_loader(
        train_x,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = make_loader(
        val_x,
        batch_size=batch_size,
        shuffle=False,
    )

    # AdamW + StepLR follows the official TranAD training setup.
    # LR=1e-3 is the UA-SafeNav adaptation setting.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=5,
        gamma=0.9,
    )

    best_val = np.inf
    best_state = None
    wait = 0
    history = []

    for epoch in range(max_epochs):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
            training=True,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            None,
            device,
            epoch,
            training=False,
        )

        scheduler.step()

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        print(
            f"Seed {seed} | "
            f"Epoch {epoch + 1:03d} | "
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
                f"{epoch + 1}"
            )
            break

    if best_state is None:
        raise RuntimeError(
            "No valid model state was obtained."
        )

    model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR
        / f"seed{seed}_training_history.csv",
        index=False,
    )

    torch.save(
        {
            "seed": seed,
            "state_dict": best_state,
            "best_val_loss": best_val,
            "window_length": 25,
            "input_feature": "r_zero",
            "learning_rate": lr,
        },
        MODEL_DIR / f"tranad_seed{seed}.pt",
    )

    return model, best_val, len(history)


@torch.no_grad()
def window_scores(
    model,
    df,
    batch_size,
    device,
):
    model.eval()

    x = sequence_array(df)

    loader = make_loader(
        x,
        batch_size=batch_size,
        shuffle=False,
    )

    scores = []

    for (batch,) in loader:
        target, _, x2 = tranad_batch(
            model,
            batch,
            device,
        )

        # Official inference uses the second-phase output.
        err = torch.mean(
            (x2 - target) ** 2,
            dim=(0, 2),
        )

        scores.extend(
            err.detach().cpu().numpy().tolist()
        )

    if len(scores) != len(df):
        raise RuntimeError(
            "Score count does not match dataframe."
        )

    out = df[
        ["log_folder", "log_name", "uncertain"]
    ].copy()

    out["window_score"] = np.asarray(
        scores,
        dtype=float,
    )

    return out


def top5_mean(values):
    arr = np.asarray(values, dtype=float)

    if len(arr) == 0:
        return np.nan

    k = min(5, len(arr))

    return float(
        np.mean(
            np.partition(arr, -k)[-k:]
        )
    )


def aggregate_scores(window_df):
    grouped = (
        window_df
        .groupby(
            ["log_folder", "log_name"],
            as_index=False,
        )
        .agg(
            uncertain=("uncertain", "max"),
            score_mean=("window_score", "mean"),
            score_max=("window_score", "max"),
            score_p90=(
                "window_score",
                lambda x: np.percentile(x, 90),
            ),
            score_p95=(
                "window_score",
                lambda x: np.percentile(x, 95),
            ),
            score_top5mean=(
                "window_score",
                top5_mean,
            ),
        )
    )

    grouped["uncertain"] = (
        grouped["uncertain"].astype(int)
    )

    return grouped


def metric_dict(y_true, scores, threshold):
    pred = (scores > threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1],
    ).ravel()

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
        "AUC": auc,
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
            2.0
            * precision[:-1]
            * recall[:-1]
            / (
                precision[:-1]
                + recall[:-1]
                + 1e-12
            )
        )

        idx = int(np.argmax(f1_values))
        threshold = float(thresholds[idx])

        rows.append(
            {
                "Aggregation": column,
                "Threshold": threshold,
                **metric_dict(
                    y_true,
                    scores,
                    threshold,
                ),
            }
        )

    result = pd.DataFrame(rows)

    return result.sort_values(
        ["F1-score", "Accuracy", "Precision"],
        ascending=False,
    ).reset_index(drop=True)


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

    scores = logs[
        aggregation
    ].to_numpy(dtype=float)

    return metric_dict(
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
        default=1e-3,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=12,
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for this run."
        )

    device = torch.device("cuda:0")

    print("Device:", device)
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    train_df = load_processed("train")
    test1_df = load_processed("test1")
    test2_df = load_processed("test2")

    train_data, val_data = (
        prepare_nominal_train_split(
            train_df,
            args.seed,
        )
    )

    train_x = sequence_array(train_data)
    val_x = sequence_array(val_data)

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
            ["log_folder", "log_name"]
        ].drop_duplicates().shape[0],
    )
    print(
        "Validation logs:",
        val_data[
            ["log_folder", "log_name"]
        ].drop_duplicates().shape[0],
    )

    model, best_val, epochs = train_model(
        train_x=train_x,
        val_x=val_x,
        seed=args.seed,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        device=device,
    )

    test1_windows = window_scores(
        model,
        test1_df,
        args.batch_size,
        device,
    )

    test2_windows = window_scores(
        model,
        test2_df,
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
            "Calibration returned no valid result."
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
        "Model": "TranAD",
        "Task": "Uncertainty Detection",
        "Seed": args.seed,
        "Aggregation": aggregation,
        "Threshold": threshold,
        "Best_Validation_Loss": float(best_val),
        "Epochs": int(epochs),
        **test2_metrics,
    }

    pd.DataFrame([result]).to_csv(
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

    print("\n===== TRANAD TEST2 RESULT =====")
    for key, value in result.items():
        print(f"{key}: {value}")

    print(
        "\nTRANAD UA-SAFENAV RUN COMPLETE"
    )


if __name__ == "__main__":
    main()
