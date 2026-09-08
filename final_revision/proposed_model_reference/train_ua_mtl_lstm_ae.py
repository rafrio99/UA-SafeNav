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

from proposed_model.ua_mtl_lstm_ae import build_ua_mtl_lstm_ae
from superialist.model import CNNModel


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 100

MODEL_DIR = "models/ua_mtl_lstm_ae"
RESULT_DIR = "results/ua_mtl_lstm_ae"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("Detected GPUs:", tf.config.list_physical_devices("GPU"))

# Load the processed UAV training dataset.
data = CNNModel.extract_dataset(
    "datasets/train_dataset.csv"
).copy()

required_columns = {
    "log_folder",
    "log_name",
    "r_zero",
    "win_risky",
}

missing_columns = required_columns.difference(data.columns)

if missing_columns:
    raise KeyError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

data["win_risky"] = data["win_risky"].astype(int)

# Create complete-flight-log labels for leakage-free splitting.
log_table = (
    data.groupby(
        ["log_folder", "log_name"],
        as_index=False,
    )
    .agg(log_risky=("win_risky", "max"))
)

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

X_train = np.asarray(
    train_data["r_zero"].tolist(),
    dtype=np.float32,
)[..., np.newaxis]

X_validation = np.asarray(
    validation_data["r_zero"].tolist(),
    dtype=np.float32,
)[..., np.newaxis]

y_train_flat = train_data[
    "win_risky"
].to_numpy(dtype=np.float32)

y_validation_flat = validation_data[
    "win_risky"
].to_numpy(dtype=np.float32)

y_train = y_train_flat.reshape(-1, 1)
y_validation = y_validation_flat.reshape(-1, 1)

# Calculate class weights using training data only.
negative_count = int(np.sum(y_train_flat == 0))
positive_count = int(np.sum(y_train_flat == 1))
total_count = int(len(y_train_flat))

if negative_count == 0 or positive_count == 0:
    raise ValueError(
        "Both safe and risky training samples are required."
    )

negative_weight = total_count / (2.0 * negative_count)
positive_weight = total_count / (2.0 * positive_count)

safety_train_weights = np.where(
    y_train_flat == 1,
    positive_weight,
    negative_weight,
).astype(np.float32)

# Reconstruction loss is applied only to nominal windows.
reconstruction_train_weights = (
    y_train_flat == 0
).astype(np.float32)

reconstruction_validation_weights = (
    y_validation_flat == 0
).astype(np.float32)

safety_validation_weights = np.ones(
    len(y_validation_flat),
    dtype=np.float32,
)

print("Total flight logs:", len(log_table))
print("Training logs:", len(train_logs))
print("Validation logs:", len(validation_logs))
print("Training tensor:", X_train.shape)
print("Validation tensor:", X_validation.shape)
print("Training nominal windows:", negative_count)
print("Training risky windows:", positive_count)
print("Negative class weight:", negative_weight)
print("Positive class weight:", positive_weight)

train_logs.to_csv(
    f"{RESULT_DIR}/training_logs.csv",
    index=False,
)

validation_logs.to_csv(
    f"{RESULT_DIR}/validation_logs.csv",
    index=False,
)

model = build_ua_mtl_lstm_ae(
    sequence_length=25,
    n_features=1,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
    safety_loss_weight=0.25,
)

callbacks = [
    ModelCheckpoint(
        filepath=f"{MODEL_DIR}/best_ua_mtl_lstm_ae.h5",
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
    X_train,
    {
        "reconstruction_output": X_train,
        "safety_output": y_train,
    },
    sample_weight={
        "reconstruction_output": reconstruction_train_weights,
        "safety_output": safety_train_weights,
    },
    validation_data=(
        X_validation,
        {
            "reconstruction_output": X_validation,
            "safety_output": y_validation,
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
    f"{MODEL_DIR}/final_ua_mtl_lstm_ae.h5"
)

auc_key = "val_safety_output_auc"

if auc_key not in history.history:
    raise KeyError(
        f"Metric {auc_key} was not recorded. "
        f"Available keys: {list(history.history.keys())}"
    )

validation_auc_history = history.history[auc_key]
best_epoch = int(np.argmax(validation_auc_history) + 1)

summary = {
    "epochs_completed": int(
        len(history.history["loss"])
    ),
    "best_epoch": best_epoch,
    "best_validation_auc": float(
        max(validation_auc_history)
    ),
    "best_validation_loss": float(
        min(history.history["val_loss"])
    ),
    "training_logs": int(len(train_logs)),
    "validation_logs": int(len(validation_logs)),
    "training_windows": int(len(X_train)),
    "validation_windows": int(len(X_validation)),
    "negative_class_weight": float(negative_weight),
    "positive_class_weight": float(positive_weight),
    "safety_loss_weight": 0.25,
}

with open(
    f"{RESULT_DIR}/training_summary.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(summary, file, indent=4)

print("\nUA-MTL-LSTM-AE training completed: OK")
print("Epochs completed:", summary["epochs_completed"])
print("Best epoch:", summary["best_epoch"])
print(
    "Best validation safety AUC:",
    summary["best_validation_auc"],
)
print(
    "Best validation loss:",
    summary["best_validation_loss"],
)
print(
    "Best model:",
    f"{MODEL_DIR}/best_ua_mtl_lstm_ae.h5",
)
print(
    "Training history:",
    f"{RESULT_DIR}/training_history.csv",
)
print(
    "Training summary:",
    f"{RESULT_DIR}/training_summary.json",
)
