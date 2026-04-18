import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from config import MAX_LEN, NUM_CLASSES, LEARNING_RATE

def build_cnn(input_shape=(120, 130, 1), num_classes=NUM_CLASSES):
    inp = layers.Input(shape=input_shape, name="feature_input")
    x = layers.Conv2D(32,  (3,3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(64,  (3,3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Conv2D(128, (3,3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Conv2D(256, (3,3), padding="same", activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.40)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    out = layers.Dense(num_classes, activation="softmax", name="emotion_output")(x)
    model = models.Model(inputs=inp, outputs=out, name="SER_CNN_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
