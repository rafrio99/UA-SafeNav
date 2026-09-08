import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    RepeatVector,
    TimeDistributed,
    Dense,
    Dropout,
)
from tensorflow.keras.optimizers import Adam


def build_ua_mtl_lstm_ae(
    sequence_length=25,
    n_features=1,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
    safety_loss_weight=0.50,
):
    """Build the Uncertainty-Aware Multi-Task LSTM Autoencoder."""

    inputs = Input(
        shape=(sequence_length, n_features),
        name="uav_sequence",
    )

    # Shared temporal encoder
    encoded = LSTM(
        64,
        return_sequences=True,
        name="encoder_lstm_1",
    )(inputs)

    encoded = Dropout(
        dropout_rate,
        name="encoder_dropout_1",
    )(encoded)

    latent = LSTM(
        latent_dim,
        return_sequences=False,
        name="latent_vector",
    )(encoded)

    latent_regularized = Dropout(
        dropout_rate,
        name="latent_dropout",
    )(latent)

    # Reconstruction head
    decoded = RepeatVector(
        sequence_length,
        name="repeat_latent_vector",
    )(latent_regularized)

    decoded = LSTM(
        latent_dim,
        return_sequences=True,
        name="decoder_lstm_1",
    )(decoded)

    decoded = Dropout(
        dropout_rate,
        name="decoder_dropout_1",
    )(decoded)

    decoded = LSTM(
        64,
        return_sequences=True,
        name="decoder_lstm_2",
    )(decoded)

    reconstruction_output = TimeDistributed(
        Dense(n_features),
        name="reconstruction_output",
    )(decoded)

    # Supervised risk-window safety head
    safety = Dense(
        32,
        activation="relu",
        name="safety_dense",
    )(latent_regularized)

    safety = Dropout(
        dropout_rate,
        name="safety_dropout",
    )(safety)

    safety_output = Dense(
        1,
        activation="sigmoid",
        name="safety_output",
    )(safety)

    model = Model(
        inputs=inputs,
        outputs={
            "reconstruction_output": reconstruction_output,
            "safety_output": safety_output,
        },
        name="UA_MTL_LSTM_AE",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss={
            "reconstruction_output": "mse",
            "safety_output": "binary_crossentropy",
        },
        loss_weights={
            "reconstruction_output": 1.0,
            "safety_output": safety_loss_weight,
        },
        metrics={
            "safety_output": [
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ]
        },
    )

    return model


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)

    model = build_ua_mtl_lstm_ae()
    model.summary()

    print("UA-MTL-LSTM-AE architecture created: OK")
    print("Input shape:", model.input_shape)
    print("Output shapes:", model.output_shape)
    print("Parameters:", model.count_params())
