"""TensorFlow/Keras model builders equivalent to the PyTorch zoo (optional dependency)."""

import numpy as np


def _tf():
    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError(
            "TensorFlow is not installed. Install the 'tensorflow' extra: "
            "pip install 'complex-thinking[tensorflow]'"
        ) from error
    return tf


def build_dense_classifier(
    in_features: int = 2,
    num_classes: int = 2,
    hidden_sizes: tuple[int, ...] = (64, 64),
) -> "object":
    tf = _tf()
    layers = [tf.keras.layers.Input(shape=(in_features,))]
    for size in hidden_sizes:
        layers.append(tf.keras.layers.Dense(size, activation="gelu"))
    layers.append(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_classifier(num_classes: int = 2, width: int = 8, length: int = 16):
    tf = _tf()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(length, 1)),
            tf.keras.layers.Conv1D(width, 3, padding="same", activation="gelu"),
            tf.keras.layers.Conv1D(width, 3, padding="same", activation="gelu"),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def fit_keras_model(model, x: np.ndarray, y: np.ndarray, epochs: int = 50, seed: int = 0) -> dict:
    tf = _tf()
    tf.keras.utils.set_random_seed(seed)
    history = model.fit(x, y, epochs=epochs, batch_size=len(x), verbose=0)
    return {"loss_history": [float(v) for v in history.history["loss"]]}


def evaluate_keras_model(model, x: np.ndarray, y: np.ndarray) -> dict:
    probabilities = model.predict(x, verbose=0)
    predictions = probabilities.argmax(axis=-1)
    accuracy = float((predictions == y).mean())
    epsilon = 1e-12
    nll = float(-np.mean(np.log(probabilities[np.arange(len(y)), y] + epsilon)))
    return {"accuracy": accuracy, "nll": nll}


def keras_parameter_count(model) -> int:
    return int(model.count_params())
