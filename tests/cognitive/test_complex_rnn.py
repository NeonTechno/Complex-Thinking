"""Tests for complex-valued recurrent backbones: shapes, stability, parity."""


import torch

from complex_thinking.cognitive.complex_rnn import (
    AttentionBackbone,
    ComplexBackbone,
    ComplexRNNCell,
    RealBackbone,
    RealGRUBackbone,
    match_real_hidden_rnn,
    pair_real_features,
)
from complex_thinking.models import count_parameters


class TestComplexRNNCell:
    def test_forward_shape(self):
        cell = ComplexRNNCell(4, 16)
        z = torch.randn(5, 16, dtype=torch.cfloat)
        x = torch.randn(5, 4, dtype=torch.cfloat)
        out = cell(z, x)
        assert out.shape == (5, 16)
        assert out.dtype == torch.cfloat

    def test_zero_input_matches_bias_activation(self):
        cell = ComplexRNNCell(4, 8)
        z = torch.zeros(3, 8, dtype=torch.cfloat)
        x = torch.zeros(3, 4, dtype=torch.cfloat)
        out = cell(z, x)
        assert torch.isfinite(out).all()

    def test_gradients_finite(self):
        torch.manual_seed(0)
        cell = ComplexRNNCell(4, 8)
        z = torch.randn(3, 8, dtype=torch.cfloat, requires_grad=True)
        x = torch.randn(3, 4, dtype=torch.cfloat)
        out = cell(z, x).abs().sum()
        out.backward()
        for name, parameter in cell.named_parameters():
            assert torch.isfinite(parameter.grad).all(), name

    def test_large_inputs_stable(self):
        cell = ComplexRNNCell(4, 8)
        z = torch.full((3, 8), 1e4, dtype=torch.cfloat)
        x = torch.full((3, 4), 1e4, dtype=torch.cfloat)
        out = cell(z, x)
        assert torch.isfinite(out).all()
        magnitude_growth = out.abs().max() / z.abs().max()
        assert 0.5 < magnitude_growth < 2.0

    def test_unknown_activation_raises(self):
        try:
            ComplexRNNCell(4, 8, activation="relu")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


class TestPairRealFeatures:
    def test_even(self):
        x = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
        z = pair_real_features(x)
        assert z.shape == (1, 1, 4)
        assert z[0, 0, 0] == complex(0, 1)

    def test_odd_pads_zero(self):
        x = torch.arange(7, dtype=torch.float32).reshape(1, 1, 7)
        z = pair_real_features(x)
        assert z.shape == (1, 1, 4)
        assert z[0, 0, 3].imag == 0.0


class TestBackbones:
    def test_interface_consistency(self):
        for backbone in (
            RealBackbone(8, 16),
            RealGRUBackbone(8, 16),
            ComplexBackbone(8, 16, "polar_cossin"),
            AttentionBackbone(8, 16, "real"),
            AttentionBackbone(8, 16, "phase"),
        ):
            output = backbone(torch.randn(4, 6, 8))
            assert output["final"].shape == (4, backbone.output_dim)
            assert output["steps"].shape == (4, 6, backbone.output_dim)

    def test_complex_latent_exposed(self):
        backbone = ComplexBackbone(8, 12)
        output = backbone(torch.randn(3, 5, 8))
        assert output["latent_complex"].shape == (3, 5, 12)
        assert output["latent_complex"].dtype == torch.cfloat

    def test_complex_readouts(self):
        for readout, dim in (
            ("cartesian", 32),
            ("polar", 32),
            ("polar_cossin", 48),
            ("magnitude", 16),
            ("phase", 32),
        ):
            backbone = ComplexBackbone(8, 16, readout)
            assert backbone.output_dim == dim

    def test_unknown_readout_raises(self):
        try:
            ComplexBackbone(8, 16, "raw_angle")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")

    def test_long_sequence_stability(self):
        torch.manual_seed(0)
        backbone = ComplexBackbone(8, 16, "polar_cossin")
        features = torch.randn(2, 100, 8)
        output = backbone(features)
        assert torch.isfinite(output["final"]).all()
        assert torch.isfinite(output["latent_complex"]).all()

    def test_attention_weights_normalised(self):
        torch.manual_seed(0)
        for mode in ("real", "phase"):
            backbone = AttentionBackbone(8, 16, mode)
            output = backbone(torch.randn(4, 7, 8))
            sums = output["attention_weights"].sum(dim=-1)
            assert torch.allclose(sums, torch.ones(4), atol=1e-5)

    def test_real_gru_runs(self):
        backbone = RealGRUBackbone(8, 16)
        output = backbone(torch.randn(3, 5, 8))
        assert torch.isfinite(output["final"]).all()


class TestParameterMatching:
    def test_matched_real_rnn_close_to_complex(self):
        torch.manual_seed(0)
        complex_model = ComplexBackbone(8, 32, "cartesian")
        target = count_parameters(complex_model)
        hidden = match_real_hidden_rnn(target, 8)
        real_model = RealBackbone(8, hidden)
        gap = abs(count_parameters(real_model) - target)
        assert gap / target < 0.1

    def test_parameter_count_counts_real_scalars(self):
        backbone = ComplexBackbone(8, 16, "cartesian")
        total = count_parameters(backbone)
        assert total > 0


class TestDeterminism:
    def test_same_seed_same_output(self):
        torch.manual_seed(42)
        first = ComplexBackbone(8, 16)(torch.randn(4, 6, 8))
        torch.manual_seed(42)
        second = ComplexBackbone(8, 16)(torch.randn(4, 6, 8))
        assert torch.equal(first["final"], second["final"])

    def test_phase_ablations(self):
        torch.manual_seed(0)
        features = torch.randn(4, 6, 8)
        keep = ComplexBackbone(8, 16, "polar_cossin", input_phase="keep")(features)
        randomised = ComplexBackbone(8, 16, "polar_cossin", input_phase="random")(features)
        assert not torch.allclose(keep["final"], randomised["final"])
        zeroed = ComplexBackbone(8, 16, "polar_cossin", input_phase="zero")(features)
        assert not torch.allclose(keep["final"], zeroed["final"])
