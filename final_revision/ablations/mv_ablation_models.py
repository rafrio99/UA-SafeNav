import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Bidirectional,
    Dropout,
    MultiHeadAttention,
    Add,
    LayerNormalization,
    Dense,
    Concatenate,
    RepeatVector,
    TimeDistributed,
)
from tensorflow.keras.optimizers import Adam


def binary_focal_loss(alpha=0.75, gamma=2.0):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(
            tf.cast(y_pred, tf.float32),
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon(),
        )

        pt = tf.where(
            tf.equal(y_true, 1.0),
            y_pred,
            1.0 - y_pred,
        )

        alpha_t = tf.where(
            tf.equal(y_true, 1.0),
            alpha,
            1.0 - alpha,
        )

        return tf.reduce_mean(
            -alpha_t
            * tf.pow(1.0 - pt, gamma)
            * tf.math.log(pt)
        )

    return loss


def build_mv_ablation(
    variant,
    sequence_length=25,
    temporal_features=4,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
    safety_loss_weight=0.40,
):
    temporal_input = Input(
        shape=(sequence_length, temporal_features),
        name="temporal_sequence",
    )

    use_obstacle = variant != "no_obstacle"
    use_reconstruction = variant != "no_reconstruction"

    if use_obstacle:
        obstacle_input = Input(
            shape=(1,),
            name="obstacle_distance",
        )

    # A1: remove bidirectionality only.
    if variant == "no_bidirectional":
        encoded = LSTM(
            64,
            return_sequences=True,
            name="unidirectional_encoder",
        )(temporal_input)
    else:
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

    # A2: remove temporal self-attention block only.
    if variant == "no_attention":
        attention_encoded = encoded
    else:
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

        attention_encoded = Add(
            name="attention_residual",
        )(
            [encoded, attention_output]
        )

        attention_encoded = LayerNormalization(
            name="attention_normalisation",
        )(attention_encoded)

    latent = LSTM(
        latent_dim,
        return_sequences=False,
        name="temporal_latent_vector",
    )(attention_encoded)

    latent = Dropout(
        dropout_rate,
        name="latent_dropout",
    )(latent)

    # Obstacle-context branch.
    if use_obstacle:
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
        )(
            [latent, obstacle_context]
        )
    else:
        # A4: remove obstacle-distance feature only.
        fused_context = latent

    # Safety classification branch.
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

    inputs = {
        "temporal_sequence": temporal_input,
    }

    if use_obstacle:
        inputs["obstacle_distance"] = obstacle_input

    # A3: remove reconstruction decoder / multi-task objective.
    if not use_reconstruction:
        model = Model(
            inputs=inputs,
            outputs=safety_output,
            name=f"MV_UA_{variant}",
        )

        model.compile(
            optimizer=Adam(
                learning_rate=learning_rate,
                clipnorm=1.0,
            ),
            loss=binary_focal_loss(
                alpha=0.75,
                gamma=2.0,
            ),
            metrics=[
                tf.keras.metrics.AUC(name="auc"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ],
        )

        return model

    # Reconstruction branch retained for all other ablations.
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

    model = Model(
        inputs=inputs,
        outputs={
            "reconstruction_output": reconstruction_output,
            "safety_output": safety_output,
        },
        name=f"MV_UA_{variant}",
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
            ]
        },
    )

    return model
