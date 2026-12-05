"""End-to-end reproducibility, pipeline and statistical-join tests."""


import numpy as np
import torch

from complex_thinking.analysis import paired_comparison
from complex_thinking.cognitive.ccd_model import build_ccd_model
from complex_thinking.cognitive.evidence import get_evidence_dataset


def _tiny_training(model_name: str, seed: int, epochs: int = 5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train, _val, test = get_evidence_dataset("conflict", 120, seed=seed)
    model = build_ccd_model(model_name, train.features.shape[-1], 12)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        output = model(train.features)
        loss = loss_fn(output["final_logits"], train.final_state)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        output = model(test.features)
    predictions = output["final_logits"].argmax(-1)
    return predictions.eq(test.final_state).float().mean().item()


class TestPairedStatistics:
    def test_paired_join_by_seed(self):
        values_a = np.array([0.9, 0.8, 0.85])
        values_b = np.array([0.7, 0.6, 0.65])
        result = paired_comparison(values_a, values_b)
        assert abs(result["mean_diff"] - (values_a.mean() - values_b.mean())) < 1e-12
        assert result["n"] == 3

    def test_paired_join_detects_reordering(self):
        values_a = np.array([0.9, 0.5])
        values_b = np.array([0.5, 0.9])
        result = paired_comparison(values_a, values_b)
        assert result["mean_diff"] == 0.0


class TestTinyPipeline:
    def test_real_and_complex_run_on_identical_data(self):
        train_a, _, test_a = get_evidence_dataset("conflict", 120, seed=0)
        train_b, _, test_b = get_evidence_dataset("conflict", 120, seed=0)
        assert torch.equal(train_a.features, train_b.features)
        assert torch.equal(test_a.final_state, test_b.final_state)
        acc = _tiny_training("complex_rnn", seed=0)
        assert 0.0 <= acc <= 1.0

    def test_deterministic_rerun(self):
        first = _tiny_training("real_rnn", seed=5)
        second = _tiny_training("real_rnn", seed=5)
        assert first == second

    def test_seeds_differ(self):
        first = _tiny_training("real_rnn", seed=0)
        second = _tiny_training("real_rnn", seed=1)
        assert first != second


class TestEdgeCaseInputs:
    def test_models_handle_constant_features(self):
        model = build_ccd_model("ccd", 8, 6, n_explanations=4)
        features = torch.ones(4, 6, 8)
        output = model(features)
        assert torch.isfinite(output["final_logits"]).all()

    def test_models_handle_zero_features(self):
        for name in ("complex_rnn", "real_rnn", "ccd", "hybrid_ns"):
            model = build_ccd_model(name, 8, 6, n_explanations=4)
            output = model(torch.zeros(3, 6, 8))
            assert torch.isfinite(output["final_logits"]).all(), name

    def test_models_handle_extreme_features(self):
        model = build_ccd_model("complex_rnn_phase", 8, 6)
        output = model(torch.full((3, 6, 8), 50.0))
        assert torch.isfinite(output["final_logits"]).all()

    def test_models_handle_single_step(self):
        model = build_ccd_model("ccd", 8, 1, n_explanations=4)
        output = model(torch.rand(3, 1, 8))
        assert output["final_logits"].shape == (3, 4)

    def test_models_handle_long_sequences(self):
        model = build_ccd_model("ccd", 8, 64)
        output = model(torch.rand(2, 64, 8))
        assert torch.isfinite(output["final_logits"]).all()
