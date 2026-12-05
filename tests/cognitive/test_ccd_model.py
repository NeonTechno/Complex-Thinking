"""Tests for the integrated CCD model, its registry and ablation controls."""

import torch

from complex_thinking.cognitive.ccd_model import (
    MODEL_REGISTRY,
    build_ccd_model,
)
from complex_thinking.models import count_parameters as count_real_parameters


class TestRegistry:
    def test_all_models_build_and_forward(self):
        for name in MODEL_REGISTRY:
            model = build_ccd_model(name, 8, 12, n_explanations=4)
            output = model(torch.rand(3, 12, 8))
            assert output["final_logits"].shape == (3, 4), name
            assert output["step_logits"].shape == (3, 12, 4), name

    def test_unknown_model_raises(self):
        try:
            build_ccd_model("nonexistent", 8, 12)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")

    def test_ablation_configs_differ_from_full_ccd(self):
        full = MODEL_REGISTRY["ccd"]
        for name in (
            "ccd_no_phase",
            "ccd_no_magnitude",
            "ccd_no_belief",
            "ccd_no_contradiction",
            "ccd_no_imagination",
            "ccd_no_revision",
            "ccd_no_recurrence",
        ):
            variant = MODEL_REGISTRY[name]
            assert vars(variant) != vars(full), name


class TestForward:
    def test_symbolic_components_exposed(self):
        model = build_ccd_model("ccd", 8, 10)
        output = model(torch.rand(2, 10, 8))
        for key in ("belief_state_final", "s_pos", "s_neg", "conflict"):
            assert key in output
        assert output["s_pos"].shape == (2, 10)

    def test_gating_changes_logits(self):
        torch.manual_seed(0)
        features = torch.rand(4, 10, 8)
        gated = build_ccd_model("ccd", 8, 10)
        ungated = build_ccd_model("ccd_no_revision", 8, 10)
        with torch.no_grad():
            out_gated = gated(features)
            out_ungated = ungated(features)
        assert not torch.allclose(out_gated["final_logits"], out_ungated["final_logits"])

    def test_imagination_head_only_when_configured(self):
        with_imagination = build_ccd_model("ccd", 8, 10, n_explanations=4)
        output = with_imagination(torch.rand(2, 10, 8))
        assert "imagination_logits" in output
        assert output["imagination_logits"].shape == (2, 4)
        without = build_ccd_model("complex_rnn", 8, 10, n_explanations=4)
        assert "imagination_logits" not in without(torch.rand(2, 10, 8))

    def test_force_imagination(self):
        model = build_ccd_model("real_rnn", 8, 10, n_explanations=4, force_imagination=True)
        assert "imagination_logits" in model(torch.rand(2, 10, 8))

    def test_shuffled_provenance_changes_features(self):
        torch.manual_seed(0)
        features = torch.rand(2, 6, 8)
        model = build_ccd_model("ccd_shuffled_provenance", 8, 6)
        prepared = model._prepare_features(features)
        assert not torch.allclose(prepared[..., 4:], features[..., 4:])
        assert torch.allclose(
            prepared[..., 4:].sort(dim=-1).values, features[..., 4:].sort(dim=-1).values
        )
        plain = build_ccd_model("ccd", 8, 6)
        assert torch.allclose(plain._prepare_features(features), features)


class TestParameterMatching:
    def test_real_rnn_matched_close_to_complex_rnn(self):
        complex_model = build_ccd_model("complex_rnn", 8, 12)
        real_matched = build_ccd_model("real_rnn_matched", 8, 12)
        gap = abs(
            count_real_parameters(complex_model) - count_real_parameters(real_matched)
        )
        assert gap / count_real_parameters(complex_model) < 0.1

    def test_hybrid_ns_matched_close_to_ccd(self):
        ccd = build_ccd_model("ccd", 8, 12, n_explanations=4)
        hybrid = build_ccd_model("hybrid_ns_matched", 8, 12, n_explanations=4)
        gap = abs(count_real_parameters(ccd) - count_real_parameters(hybrid))
        assert gap / count_real_parameters(ccd) < 0.15

    def test_counts_are_real_scalars(self):
        model = build_ccd_model("complex_rnn", 8, 12)
        manual = 0
        for parameter in model.parameters():
            multiplier = 2 if torch.is_complex(parameter) else 1
            manual += parameter.numel() * multiplier
        assert count_real_parameters(model) == manual


class TestReproducibility:
    def test_same_seed_same_training_trajectory(self):
        from complex_thinking.cognitive.ccd_model import build_ccd_model as build

        losses = []
        for _ in range(2):
            torch.manual_seed(123)
            model = build("complex_rnn", 8, 6)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
            features = torch.rand(8, 6, 8)
            labels = torch.randint(0, 4, (8,))
            loss_fn = torch.nn.CrossEntropyLoss()
            loss = None
            for _ in range(5):
                loss = loss_fn(model(features)["final_logits"], labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
        assert losses[0] == losses[1]

    def test_no_nan_after_training(self):
        torch.manual_seed(0)
        model = build_ccd_model("ccd", 8, 6, n_explanations=4)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        features = torch.rand(8, 6, 8)
        loss_fn = torch.nn.CrossEntropyLoss()
        for _ in range(10):
            output = model(features)
            loss = (
                loss_fn(output["final_logits"], torch.randint(0, 4, (8,)))
                + loss_fn(output["imagination_logits"], torch.randint(0, 4, (8,)))
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        for parameter in model.parameters():
            assert torch.isfinite(parameter).all()
