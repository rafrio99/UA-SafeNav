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


SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 100

MODEL_DIR = "models/ua_lstm_ae"
RESULT_DIR = "results/ua_lstm_ae"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print("Detected GPUs:", gpus)

# Load and preprocess the original training dataset.
data = CNNModel.extract_dataset("datasets/train_dataset.csv")

# Follow the baseline protocol: train only with nominal/safe sequences.
nominal_data = data[data["win_dist_0_10"] > 3].copy()

X = np.asarray(
    nominal_data["r_zero"].tolist(),
    dtype=np.float32,
)[..., np.newaxis]

X_train, X_val = train_test_split(
    X,
    test_size=0.20,
    random_state=SEED,
    shuffle=True,
)

print("Full nominal tensor:", X.shape)
print("Training tensor:", X_train.shape)
print("Validation tensor:", X_val.shape)

model = build_ua_lstm_ae(
    sequence_length=25,
    n_features=1,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
)

callbacks = [
    ModelCheckpoint(
        filepath=f"{MODEL_DIR}/best_ua_lstm_ae.keras",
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
    validation_data=(X_val, X_val),
    epochs=MAX_EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=callbacks,
    verbose=1,
)

model.save(f"{MODEL_DIR}/final_ua_lstm_ae.keras")

# Calculate validation reconstruction errors for threshold selection.
val_reconstruction = model.predict(
    X_val,
    batch_size=BATCH_SIZE,
    verbose=0,
)

val_errors = np.mean(
    np.square(X_val - val_reconstruction),
    axis=(1, 2),
)

np.save(
    f"{RESULT_DIR}/validation_reconstruction_errors.npy",
    val_errors,
)

thresholds = {
    "percentile_95": float(np.percentile(val_errors, 95)),
    "percentile_97_5": float(np.percentile(val_errors, 97.5)),
    "percentile_99": float(np.percentile(val_errors, 99)),
    "mean": float(np.mean(val_errors)),
    "standard_deviation": float(np.std(val_errors)),
    "best_validation_loss": float(min(history.history["val_loss"])),
    "epochs_completed": int(len(history.history["loss"])),
    "training_sequences": int(len(X_train)),
    "validation_sequences": int(len(X_val)),
}

with open(
    f"{RESULT_DIR}/validation_thresholds.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(thresholds, file, indent=4)

pd.DataFrame(
    {
        "validation_reconstruction_error": val_errors,
    }
).to_csv(
    f"{RESULT_DIR}/validation_reconstruction_errors.csv",
    index=False,
)

print("\nUA-LSTM-AE training completed: OK")
print("Epochs completed:", thresholds["epochs_completed"])
print("Best validation loss:", thresholds["best_validation_loss"])
print("95th-percentile threshold:", thresholds["percentile_95"])
print("Best model:", f"{MODEL_DIR}/best_ua_lstm_ae.keras")
print("Training history:", f"{RESULT_DIR}/training_history.csv")
print("Threshold file:", f"{RESULT_DIR}/validation_thresholds.json")
