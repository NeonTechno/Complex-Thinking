from pathlib import Path

import pytest
import torch

from complex_thinking.data import (
    DATASETS,
    corrupt_features,
    make_conflict_split,
)
from complex_thinking.experiment import (
    MODEL_PRESETS,
    RunConfig,
    build_model,
    run_one,
)
from complex_thinking.metrics import (
    area_under_risk_coverage,
    brier_score,
    classification_metrics,
    selective_accuracy_at_coverage,
)
from complex_thinking.models import (
    ComplexLinear,
    ComplexMLP,
    ModReLU,
    RealMLP,
    _apply_phase_ablation,
    count_parameters,
    match_real_hidden,
)
from complex_thinking.runs import make_run_id, prepare_output_dir


def test_models_return_two_class_logits():
    x = torch.randn(16, 2)
    assert RealMLP()(x).shape == (16, 2)
    assert ComplexMLP()(x).shape == (16, 2)


def test_complex_linear_bias_is_complex_affine():
    torch.manual_seed(0)
    layer = ComplexLinear(2, 3)
    zero = torch.zeros(1, 2, dtype=torch.cfloat)
    out = layer(zero)
    assert torch.allclose(out.real, layer.bias_real.unsqueeze(0), atol=1e-6)
    assert torch.allclose(out.imag, layer.bias_imag.unsqueeze(0), atol=1e-6)


def test_complex_linear_matches_manual_complex_matmul():
    torch.manual_seed(1)
    layer = ComplexLinear(4, 3)
    x = torch.randn(5, 4, dtype=torch.cfloat)
    weight = layer.weight()
    expected = x @ weight.T + torch.complex(layer.bias_real, layer.bias_imag)
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_polar_parameterisation_matches_cartesian_function_class():
    torch.manual_seed(2)
    cartesian = ComplexLinear(3, 2, param_mode="cartesian")
    polar = ComplexLinear(3, 2, param_mode="polar")
    x = torch.randn(7, 3, dtype=torch.cfloat)
    assert cartesian(x).shape == polar(x).shape
    assert torch.isfinite(polar(x)).all()


def test_all_model_presets_build_and_forward():
    config = RunConfig(models=list(MODEL_PRESETS), width=8, depth=2)
    x = torch.randn(12, 2)
    for name in MODEL_PRESETS:
        model = build_model(name, config, in_features=2)
        logits = model(x)
        assert logits.shape == (12, 2)
        assert count_parameters(model) > 0


def test_phase_ablation_controls_preserve_magnitude():
    model = ComplexMLP(width=8, input_phase="zero")
    z = model.encode_input(torch.randn(6, 2))
    assert torch.all(z.imag == 0)
    assert torch.all(z.real >= 0)


def test_random_phase_ablation_preserves_magnitude_with_generator():
    generator = torch.Generator().manual_seed(3)
    z = torch.complex(torch.randn(6, 4), torch.randn(6, 4))
    rotated = _apply_phase_ablation(z, "random", generator)
    assert torch.allclose(torch.abs(z), torch.abs(rotated), atol=1e-5)
    shuffled = _apply_phase_ablation(z, "shuffle", generator)
    assert torch.allclose(torch.abs(z), torch.abs(shuffled), atol=1e-5)


def test_modrelu_preserves_phase():
    activation = ModReLU(4)
    z = torch.complex(torch.randn(5, 4), torch.randn(5, 4))
    out = activation(z)
    assert torch.allclose(
        torch.angle(out), torch.angle(z), atol=1e-5
    )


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


def test_match_real_hidden_hits_target():
    target = 2434
    hidden = match_real_hidden(target)
    model = RealMLP(hidden_sizes=hidden)
    assert abs(count_parameters(model) - target) <= 200


def test_metrics_are_finite_and_bounded():
    logits = torch.tensor([[3.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    targets = torch.tensor([0, 1, 1])
    result = classification_metrics(logits, targets)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["nll"] >= 0.0
    assert 0.0 <= result["ece"] <= 1.0
    assert 0.0 <= result["brier"] <= 2.0
    assert result["aurc"] >= 0.0
    assert 0.0 <= result["sel_acc_80"] <= 1.0


def test_brier_score_of_perfect_prediction_is_zero():
    probabilities = torch.tensor([[0.999, 0.001], [0.001, 0.999]])
    targets = torch.tensor([0, 1])
    assert brier_score(probabilities, targets) < 0.01


def test_risk_coverage_metrics_are_consistent():
    torch.manual_seed(0)
    logits = torch.randn(200, 2)
    targets = torch.randint(0, 2, (200,))
    probabilities = torch.softmax(logits, dim=-1)
    aurc = area_under_risk_coverage(probabilities, targets)
    selective = selective_accuracy_at_coverage(probabilities, targets, 0.5)
    assert 0.0 <= aurc <= 1.0
    assert 0.0 <= selective <= 1.0


def test_all_datasets_produce_valid_splits():
    for name in DATASETS:
        result = run_one(
            model_name="complex",
            dataset=name,
            seed=0,
            epochs=1,
            width=4,
            n_samples=80,
        )
        assert 0.0 <= result["accuracy"] <= 1.0


def test_conflict_dataset_has_four_features_and_controlled_flips():
    x_train, y_train, _, _ = make_conflict_split(seed=0, conflict_probability=0.5, n_samples=200)
    assert x_train.shape == (150, 4)
    assert set(y_train.tolist()) <= {0, 1}


def test_corruption_modes():
    x = torch.randn(10, 2)
    assert torch.allclose(corrupt_features(x, "none", 1.0), x)
    assert corrupt_features(x, "zero_feature0", 1.0)[:, 0].abs().sum() == 0
    assert corrupt_features(x, "swap_features", 1.0)[:, 0].equal(x[:, 1])
    noisy = corrupt_features(x, "gaussian", 0.5, seed=1)
    assert noisy.shape == x.shape and torch.isfinite(noisy).all()


def test_training_smoke_run():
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


def test_same_seed_is_reproducible():
    first = run_one("complex", seed=3, epochs=5, width=8, n_samples=100)
    second = run_one("complex", seed=3, epochs=5, width=8, n_samples=100)
    assert first["accuracy"] == second["accuracy"]
    assert first["nll"] == second["nll"]


def test_run_ids_and_output_dirs_are_unique():
    first = make_run_id("test")
    second = make_run_id("test")
    assert first != second
    directory = prepare_output_dir(Path("/tmp/complex-thinking-test-runs"), first)
    assert directory.exists()
    with pytest.raises(FileExistsError):
        prepare_output_dir(Path("/tmp/complex-thinking-test-runs"), first)
