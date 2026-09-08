import json
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from proposed_model.ua_lstm_ae import build_ua_lstm_ae
from superialist.model import CNNModel


SEED = 52
BATCH_SIZE = 256
MAX_EPOCHS = 100

MODEL_DIR = "models/final_seed_runs/ua_lstm_ae_logsplit_seed52"
RESULT_DIR = "results/final_seed_runs/ua_lstm_ae_logsplit_seed52"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

print("Detected GPUs:", tf.config.list_physical_devices("GPU"))

# Load and preprocess the original training dataset.
data = CNNModel.extract_dataset("datasets/train_dataset.csv")

# Keep only nominal/safe sequences, following the baseline protocol.
nominal_data = data[data["win_dist_0_10"] > 3].copy()

# Split complete flight logs, not individual windows.
unique_logs = nominal_data[
    ["log_folder", "log_name"]
].drop_duplicates().reset_index(drop=True)

train_logs, validation_logs = train_test_split(
    unique_logs,
    test_size=0.20,
    random_state=SEED,
    shuffle=True,
)

train_data = nominal_data.merge(
    train_logs,
    on=["log_folder", "log_name"],
    how="inner",
)

validation_data = nominal_data.merge(
    validation_logs,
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

print("Total nominal logs:", len(unique_logs))
print("Training logs:", len(train_logs))
print("Validation logs:", len(validation_logs))
print("Training tensor:", X_train.shape)
print("Validation tensor:", X_validation.shape)

train_logs.to_csv(
    f"{RESULT_DIR}/training_logs.csv",
    index=False,
)

validation_logs.to_csv(
    f"{RESULT_DIR}/validation_logs.csv",
    index=False,
)

model = build_ua_lstm_ae(
    sequence_length=25,
    n_features=1,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
)

callbacks = [
    ModelCheckpoint(
        filepath=f"{MODEL_DIR}/best_ua_lstm_ae_logsplit.h5",
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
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
    X_train,
    validation_data=(X_validation, X_validation),
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=callbacks,
    verbose=1,
)

model.save(f"{MODEL_DIR}/final_ua_lstm_ae_logsplit.h5")

# Calculate validation reconstruction error for every window.
validation_reconstruction = model.predict(
    X_validation,
    batch_size=BATCH_SIZE,
    verbose=0,
)

window_errors = np.mean(
    np.square(X_validation - validation_reconstruction),
    axis=(1, 2),
)

validation_error_data = validation_data[
    ["log_folder", "log_name"]
].copy()

validation_error_data["window_reconstruction_error"] = window_errors

# Aggregate at complete flight-log level.
log_errors = (
    validation_error_data.groupby(
        ["log_folder", "log_name"],
        as_index=False,
    )
    .agg(
        maximum_reconstruction_error=(
            "window_reconstruction_error",
            "max",
        ),
        mean_reconstruction_error=(
            "window_reconstruction_error",
            "mean",
        ),
        window_count=(
            "window_reconstruction_error",
            "size",
        ),
    )
)

maximum_errors = log_errors[
    "maximum_reconstruction_error"
].to_numpy()

thresholds = {
    "log_max_percentile_90": float(
        np.percentile(maximum_errors, 90)
    ),
    "log_max_percentile_95": float(
        np.percentile(maximum_errors, 95)
    ),
    "log_max_percentile_97_5": float(
        np.percentile(maximum_errors, 97.5)
    ),
    "log_max_percentile_99": float(
        np.percentile(maximum_errors, 99)
    ),
    "best_validation_loss": float(
        min(history.history["val_loss"])
    ),
    "epochs_completed": int(
        len(history.history["loss"])
    ),
    "total_nominal_logs": int(len(unique_logs)),
    "training_logs": int(len(train_logs)),
    "validation_logs": int(len(validation_logs)),
    "training_sequences": int(len(X_train)),
    "validation_sequences": int(len(X_validation)),
}

validation_error_data.to_csv(
    f"{RESULT_DIR}/validation_window_errors.csv",
    index=False,
)

log_errors.to_csv(
    f"{RESULT_DIR}/validation_log_errors.csv",
    index=False,
)

with open(
    f"{RESULT_DIR}/log_level_thresholds.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(thresholds, file, indent=4)

print("\nLog-split UA-LSTM-AE training completed: OK")
print("Epochs completed:", thresholds["epochs_completed"])
print("Best validation loss:", thresholds["best_validation_loss"])
print(
    "95th-percentile log threshold:",
    thresholds["log_max_percentile_95"],
)
print(
    "Best model:",
    f"{MODEL_DIR}/best_ua_lstm_ae_logsplit.h5",
)
print(
    "Threshold file:",
    f"{RESULT_DIR}/log_level_thresholds.json",
)
