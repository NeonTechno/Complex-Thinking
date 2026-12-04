"""Tests for the classical ML model zoo and unified adapter interface."""

import numpy as np
import pytest
import torch

from complex_thinking.benchmarks.runner import evaluate_adapter
from complex_thinking.classical_ml.torch_models import (
    CNNClassifier,
    SequenceClassifier,
    TorchDenseClassifier,
    count_torch_parameters,
    fit_torch_model,
    predict_logits,
)
from complex_thinking.classical_ml.unified import ADAPTER_SPECS, make_adapter


def _toy_data(n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 4)).astype(np.float32)
    y = ((x[:, 0] * x[:, 1]) > 0).astype(np.int64)
    return x, y


def test_dense_classifier_forward_and_grad():
    model = TorchDenseClassifier(in_features=4)
    x = torch.randn(10, 4)
    logits = model(x)
    assert logits.shape == (10, 2)
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(10, dtype=torch.long))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_cnn_and_sequence_shapes():
    cnn = CNNClassifier(length=16)
    out = cnn(torch.randn(5, 1, 16))
    assert out.shape == (5, 2)
    rnn = SequenceClassifier(input_size=1, cell="lstm")
    out = rnn(torch.randn(5, 16, 1))
    assert out.shape == (5, 2)
    gru = SequenceClassifier(input_size=1, cell="gru")
    assert gru(torch.randn(3, 16, 1)).shape == (3, 2)


def test_count_parameters_positive():
    model = TorchDenseClassifier(in_features=4)
    assert count_torch_parameters(model) > 0


def test_fit_torch_model_improves_training_loss():
    x, y = _toy_data()
    model = TorchDenseClassifier(in_features=4)
    history = fit_torch_model(model, torch.tensor(x), torch.tensor(y), epochs=30, seed=0)
    assert len(history["loss_history"]) == 30
    assert history["loss_history"][-1] < history["loss_history"][0]
    logits = predict_logits(model, torch.tensor(x))
    assert logits.shape == (len(x), 2)
    assert np.isfinite(logits).all()


def test_all_adapters_train_and_evaluate():
    x, y = _toy_data()
    for spec in ADAPTER_SPECS:
        adapter = make_adapter(spec, epochs=3)
        info = adapter.fit(x, y, seed=0)
        assert isinstance(info, dict)
        metrics = evaluate_adapter(adapter, x, y)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert np.isfinite(metrics["nll"])
        assert adapter.parameter_count() >= 0


def test_adapters_are_reproducible_per_seed():
    x, y = _toy_data(n=60, seed=3)
    accuracies = []
    for seed in (0, 1):
        adapter = make_adapter("torch_dense", epochs=10)
        adapter.fit(x, y, seed=seed)
        accuracies.append(evaluate_adapter(adapter, x, y)["accuracy"])
    adapter_a = make_adapter("torch_dense", epochs=10)
    adapter_a.fit(x, y, seed=0)
    assert evaluate_adapter(adapter_a, x, y)["accuracy"] == accuracies[0]


def test_sklearn_adapter_parameter_count():
    pytest.importorskip("sklearn")
    x, y = _toy_data()
    adapter = make_adapter("sklearn_mlp")
    adapter.fit(x, y, seed=0)
    assert adapter.parameter_count() > 0
