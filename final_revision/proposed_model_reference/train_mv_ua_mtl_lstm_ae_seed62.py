import json
import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from proposed_model.mv_ua_mtl_lstm_ae import (
    build_mv_ua_mtl_lstm_ae,
)
from superialist.model import CNNModel


SEED = 62
BATCH_SIZE = 128
MAX_EPOCHS = 100

TEMPORAL_FEATURES = [
    "x_zero",
    "y_zero",
    "z_zero",
    "r_zero",
]

OBSTACLE_FEATURE = "obstacle-distance"

MODEL_DIR = "models/final_seed_runs/mv_ua_mtl_lstm_ae_seed62"
RESULT_DIR = "results/final_seed_runs/mv_ua_mtl_lstm_ae_seed62"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("Detected GPUs:", tf.config.list_physical_devices("GPU"))

# Load processed training data.
data = CNNModel.extract_dataset(
    "datasets/train_dataset.csv"
).copy()

required_columns = {
    "log_folder",
    "log_name",
    "win_risky",
    OBSTACLE_FEATURE,
    *TEMPORAL_FEATURES,
}

missing_columns = required_columns.difference(data.columns)

if missing_columns:
    raise KeyError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

data["win_risky"] = data["win_risky"].astype(int)

# Create one label for each complete flight log.
log_table = (
    data.groupby(
        ["log_folder", "log_name"],
        as_index=False,
    )
    .agg(log_risky=("win_risky", "max"))
)

# Leakage-free complete-log split.
train_logs, validation_logs = train_test_split(
    log_table,
    test_size=0.20,
    random_state=SEED,
    shuffle=True,
    stratify=log_table["log_risky"],
)

train_data = data.merge(
    train_logs[["log_folder", "log_name"]],
    on=["log_folder", "log_name"],
    how="inner",
)

validation_data = data.merge(
    validation_logs[["log_folder", "log_name"]],
    on=["log_folder", "log_name"],
    how="inner",
)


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
            f"Unexpected temporal shape: {tensor.shape}"
        )

    return tensor


X_train_temporal = build_temporal_tensor(train_data)
X_validation_temporal = build_temporal_tensor(
    validation_data
)

X_train_obstacle = (
    train_data[OBSTACLE_FEATURE]
    .to_numpy(dtype=np.float32)
    .reshape(-1, 1)
)

X_validation_obstacle = (
    validation_data[OBSTACLE_FEATURE]
    .to_numpy(dtype=np.float32)
    .reshape(-1, 1)
)

# Standardise obstacle distance using training statistics only.
obstacle_mean = float(np.mean(X_train_obstacle))
obstacle_std = float(np.std(X_train_obstacle))

if obstacle_std < 1e-8:
    obstacle_std = 1.0

X_train_obstacle = (
    X_train_obstacle - obstacle_mean
) / obstacle_std

X_validation_obstacle = (
    X_validation_obstacle - obstacle_mean
) / obstacle_std

y_train_flat = (
    train_data["win_risky"]
    .to_numpy(dtype=np.float32)
)

y_validation_flat = (
    validation_data["win_risky"]
    .to_numpy(dtype=np.float32)
)

y_train = y_train_flat.reshape(-1, 1)
y_validation = y_validation_flat.reshape(-1, 1)

# Reconstruction is learned from nominal windows only.
reconstruction_train_weights = (
    y_train_flat == 0
).astype(np.float32)

reconstruction_validation_weights = (
    y_validation_flat == 0
).astype(np.float32)

# Focal loss already handles class imbalance.
safety_train_weights = np.ones(
    len(y_train_flat),
    dtype=np.float32,
)

safety_validation_weights = np.ones(
    len(y_validation_flat),
    dtype=np.float32,
)

print("Total flight logs:", len(log_table))
print("Training logs:", len(train_logs))
print("Validation logs:", len(validation_logs))
print("Training temporal tensor:", X_train_temporal.shape)
print(
    "Validation temporal tensor:",
    X_validation_temporal.shape,
)
print("Training obstacle tensor:", X_train_obstacle.shape)
print(
    "Validation obstacle tensor:",
    X_validation_obstacle.shape,
)
print(
    "Training nominal windows:",
    int(np.sum(y_train_flat == 0)),
)
print(
    "Training risky windows:",
    int(np.sum(y_train_flat == 1)),
)
print("Obstacle mean:", obstacle_mean)
print("Obstacle standard deviation:", obstacle_std)

train_logs.to_csv(
    f"{RESULT_DIR}/training_logs.csv",
    index=False,
)

validation_logs.to_csv(
    f"{RESULT_DIR}/validation_logs.csv",
    index=False,
)

with open(
    f"{RESULT_DIR}/feature_scaler.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        {
            "temporal_features": TEMPORAL_FEATURES,
            "obstacle_feature": OBSTACLE_FEATURE,
            "obstacle_mean": obstacle_mean,
            "obstacle_std": obstacle_std,
        },
        file,
        indent=4,
    )

model = build_mv_ua_mtl_lstm_ae(
    sequence_length=25,
    temporal_features=4,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
    safety_loss_weight=0.50,
)

callbacks = [
    ModelCheckpoint(
        filepath=(
            f"{MODEL_DIR}/best_mv_ua_mtl_lstm_ae.h5"
        ),
        monitor="val_safety_output_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_safety_output_auc",
        mode="max",
        patience=12,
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
    CSVLogger(
        f"{RESULT_DIR}/training_history.csv",
        append=False,
    ),
]

history = model.fit(
    {
        "temporal_sequence": X_train_temporal,
        "obstacle_distance": X_train_obstacle,
    },
    {
        "reconstruction_output": X_train_temporal,
        "safety_output": y_train,
    },
    sample_weight={
        "reconstruction_output":
            reconstruction_train_weights,
        "safety_output":
            safety_train_weights,
    },
    validation_data=(
        {
            "temporal_sequence":
                X_validation_temporal,
            "obstacle_distance":
                X_validation_obstacle,
        },
        {
            "reconstruction_output":
                X_validation_temporal,
            "safety_output":
                y_validation,
        },
        {
            "reconstruction_output":
                reconstruction_validation_weights,
            "safety_output":
                safety_validation_weights,
        },
    ),
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=callbacks,
    verbose=1,
)

model.save(
    f"{MODEL_DIR}/final_mv_ua_mtl_lstm_ae.h5"
)

auc_key = "val_safety_output_auc"

if auc_key not in history.history:
    raise KeyError(
        f"{auc_key} was not recorded. "
        f"Available keys: {list(history.history.keys())}"
    )

validation_auc = history.history[auc_key]

summary = {
    "epochs_completed": int(
        len(history.history["loss"])
    ),
    "best_epoch": int(
        np.argmax(validation_auc) + 1
    ),
    "best_validation_safety_auc": float(
        np.max(validation_auc)
    ),
    "best_validation_loss": float(
        np.min(history.history["val_loss"])
    ),
    "training_logs": int(len(train_logs)),
    "validation_logs": int(len(validation_logs)),
    "training_windows": int(len(y_train)),
    "validation_windows": int(len(y_validation)),
    "safety_loss_weight": 0.50,
    "obstacle_mean": obstacle_mean,
    "obstacle_std": obstacle_std,
}

with open(
    f"{RESULT_DIR}/training_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)

print("\nMV-UA-MTL-LSTM-AE training completed: OK")
print("Epochs completed:", summary["epochs_completed"])
print("Best epoch:", summary["best_epoch"])
print(
    "Best validation safety AUC:",
    summary["best_validation_safety_auc"],
)
print(
    "Best validation loss:",
    summary["best_validation_loss"],
)
print(
    "Best model:",
    f"{MODEL_DIR}/best_mv_ua_mtl_lstm_ae.h5",
)
print(
    "Training summary:",
    f"{RESULT_DIR}/training_summary.json",
)
