"""
model_lstm.py
─────────────
Bidirectional LSTM that treats MFCC features as a time sequence.
Input: (batch, 130, 120)  →  130 time steps, 120 features per step
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from config import NUM_CLASSES, LEARNING_RATE


def build_lstm(input_shape=(130, 120), num_classes=NUM_CLASSES):

    inp = layers.Input(shape=input_shape, name="sequence_input")

    # Normalize input
    x = layers.LayerNormalization()(inp)

    # BiLSTM Block 1
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4))
    )(x)
    x = layers.Dropout(0.30)(x)

    # BiLSTM Block 2
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True,
                    kernel_regularizer=regularizers.l2(1e-4))
    )(x)
    x = layers.Dropout(0.30)(x)

    # BiLSTM Block 3
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=False,
                    kernel_regularizer=regularizers.l2(1e-4))
    )(x)
    x = layers.Dropout(0.30)(x)

    # Classifier
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    out = layers.Dense(num_classes, activation="softmax",
                       name="emotion_output")(x)

    model = models.Model(inputs=inp, outputs=out, name="SER_BiLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_lstm().summary()
