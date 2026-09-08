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


def build_ua_lstm_ae(
    sequence_length=25,
    n_features=1,
    latent_dim=32,
    dropout_rate=0.20,
    learning_rate=0.001,
):
    inputs = Input(
        shape=(sequence_length, n_features),
        name="uav_sequence",
    )

    x = LSTM(64, return_sequences=True, name="encoder_lstm_1")(inputs)
    x = Dropout(dropout_rate, name="encoder_dropout_1")(x)

    x = LSTM(latent_dim, return_sequences=False, name="latent_lstm")(x)
    x = Dropout(dropout_rate, name="latent_dropout")(x)

    x = RepeatVector(sequence_length, name="repeat_latent_vector")(x)

    x = LSTM(latent_dim, return_sequences=True, name="decoder_lstm_1")(x)
    x = Dropout(dropout_rate, name="decoder_dropout_1")(x)

    x = LSTM(64, return_sequences=True, name="decoder_lstm_2")(x)

    outputs = TimeDistributed(
        Dense(n_features),
        name="reconstructed_sequence",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="UA_LSTM_AE")

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
    )

    return model


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)

    model = build_ua_lstm_ae()
    model.summary()

    print("UA-LSTM-AE architecture created: OK")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Parameters:", model.count_params())
