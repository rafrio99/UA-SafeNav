import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Add,
    Bidirectional,
    Concatenate,
    Dense,
    Dropout,
    Input,
    LSTM,
    LayerNormalization,
    MultiHeadAttention,
    RepeatVector,
    TimeDistributed,
)
from tensorflow.keras.optimizers import Adam


def binary_focal_loss(alpha=0.75, gamma=2.0):
    """Binary focal loss for imbalanced risky-window classification."""

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon(),
        )

        positive_loss = (
            -alpha
            * tf.pow(1.0 - y_pred, gamma)
            * y_true
            * tf.math.log(y_pred)
        )

        negative_loss = (
            -(1.0 - alpha)
            * tf.pow(y_pred, gamma)
            * (1.0 - y_true)
            * tf.math.log(1.0 - y_pred)
        )

        return tf.reduce_mean(positive_loss + negative_loss)

    return loss


def build_mv_ua_mtl_lstm_ae(
    sequence_length=25,
    temporal_features=4,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
    safety_loss_weight=0.40,
):
    """
    Multivariate Uncertainty-Aware Multi-Task LSTM Autoencoder.

    Temporal input:
        x_zero, y_zero, z_zero, r_zero

    Context input:
        obstacle-distance
    """

    temporal_input = Input(
        shape=(sequence_length, temporal_features),
        name="temporal_sequence",
    )

    obstacle_input = Input(
        shape=(1,),
        name="obstacle_distance",
    )

    # Multivariate temporal encoder
    encoded = Bidirectional(
        LSTM(
            64,
            return_sequences=True,
        ),
        name="bidirectional_encoder",
    )(temporal_input)

    encoded = Dropout(
        dropout_rate,
        name="encoder_dropout",
    )(encoded)

    # Self-attention highlights important risky time steps
    attention_output = MultiHeadAttention(
        num_heads=4,
        key_dim=32,
        dropout=dropout_rate,
        name="temporal_self_attention",
    )(
        query=encoded,
        value=encoded,
        key=encoded,
    )

    encoded = Add(
        name="attention_residual",
    )([encoded, attention_output])

    encoded = LayerNormalization(
        name="attention_normalisation",
    )(encoded)

    latent = LSTM(
        latent_dim,
        return_sequences=False,
        name="temporal_latent_vector",
    )(encoded)

    latent = Dropout(
        dropout_rate,
        name="latent_dropout",
    )(latent)

    # Obstacle-distance context branch
    obstacle_context = Dense(
        16,
        activation="relu",
        name="obstacle_dense_1",
    )(obstacle_input)

    obstacle_context = Dense(
        8,
        activation="relu",
        name="obstacle_dense_2",
    )(obstacle_context)

    fused_context = Concatenate(
        name="temporal_obstacle_fusion",
    )([latent, obstacle_context])

    # Reconstruction branch
    decoded = RepeatVector(
        sequence_length,
        name="repeat_latent_vector",
    )(latent)

    decoded = LSTM(
        32,
        return_sequences=True,
        name="decoder_lstm_1",
    )(decoded)

    decoded = Dropout(
        dropout_rate,
        name="decoder_dropout",
    )(decoded)

    decoded = LSTM(
        64,
        return_sequences=True,
        name="decoder_lstm_2",
    )(decoded)

    reconstruction_output = TimeDistributed(
        Dense(temporal_features),
        name="reconstruction_output",
    )(decoded)

    # Unsafe-state/risky-window classification branch
    safety = Dense(
        64,
        activation="relu",
        name="safety_dense_1",
    )(fused_context)

    safety = Dropout(
        dropout_rate,
        name="safety_dropout_1",
    )(safety)

    safety = Dense(
        32,
        activation="relu",
        name="safety_dense_2",
    )(safety)

    safety = Dropout(
        dropout_rate,
        name="safety_dropout_2",
    )(safety)

    safety_output = Dense(
        1,
        activation="sigmoid",
        name="safety_output",
    )(safety)

    model = Model(
        inputs={
            "temporal_sequence": temporal_input,
            "obstacle_distance": obstacle_input,
        },
        outputs={
            "reconstruction_output": reconstruction_output,
            "safety_output": safety_output,
        },
        name="MV_UA_MTL_LSTM_AE",
    )

    model.compile(
        optimizer=Adam(
            learning_rate=learning_rate,
            clipnorm=1.0,
        ),
        loss={
            "reconstruction_output": "mse",
            "safety_output": binary_focal_loss(
                alpha=0.75,
                gamma=2.0,
            ),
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
            ],
        },
    )

    return model


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)

    model = build_mv_ua_mtl_lstm_ae()
    model.summary()

    print("\nMV-UA-MTL-LSTM-AE architecture created: OK")
    print("Input shapes:", model.input_shape)
    print("Output shapes:", model.output_shape)
    print("Parameters:", model.count_params())
