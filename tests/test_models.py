import torch

from complex_thinking.metrics import classification_metrics
from complex_thinking.models import ComplexMLP, RealMLP, count_parameters


def test_models_return_two_class_logits():
    x = torch.randn(16, 2)
    assert RealMLP()(x).shape == (16, 2)
    assert ComplexMLP()(x).shape == (16, 2)


def test_complex_model_has_finite_gradients():
    model = ComplexMLP(width=8)
    x = torch.randn(12, 2)
    targets = torch.randint(0, 2, (12,))
    loss = torch.nn.functional.cross_entropy(model(x), targets)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_parameter_count_is_positive():
    assert count_parameters(RealMLP()) > 0
    assert count_parameters(ComplexMLP()) > 0


def test_metrics_are_finite_and_bounded():
    logits = torch.tensor([[3.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    targets = torch.tensor([0, 1, 1])
    result = classification_metrics(logits, targets)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["nll"] >= 0.0
    assert 0.0 <= result["ece"] <= 1.0


def test_training_smoke_run():
    from complex_thinking.experiment import run_one

    result = run_one(
        model_name="complex",
        seed=7,
        epochs=2,
        width=4,
        n_samples=80,
        train_noise=0.1,
        test_noise=0.2,
    )
    assert result["model"] == "complex"
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["parameters"] > 0
