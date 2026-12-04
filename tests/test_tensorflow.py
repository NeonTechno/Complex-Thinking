"""Integration tests for TensorFlow/Keras models. Skipped if TF is missing."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from complex_thinking.classical_ml.tensorflow_models import (
    build_cnn_classifier,
    build_dense_classifier,
    evaluate_keras_model,
    fit_keras_model,
    keras_parameter_count,
)
from complex_thinking.data import get_dataset


def test_keras_dense_trains_on_two_moons():
    x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=300)
    x_train_np = x_train.numpy().astype("float32")
    x_test_np = x_test.numpy().astype("float32")
    model = build_dense_classifier(in_features=x_train_np.shape[1])
    history = fit_keras_model(model, x_train_np, y_train.numpy(), epochs=5, seed=0)
    assert len(history["loss_history"]) == 5
    metrics = evaluate_keras_model(model, x_test_np, y_test.numpy())
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert keras_parameter_count(model) > 0


def test_keras_cnn_forward_shape():
    model = build_cnn_classifier(length=2)
    x = np.random.default_rng(0).uniform(-1, 1, size=(8, 2, 1)).astype("float32")
    logits = model(x, training=False).numpy()
    assert logits.shape == (8, 2)
    assert np.isfinite(logits).all()
