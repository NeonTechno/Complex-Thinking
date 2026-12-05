"""Recurrent backbones for Experiment G: real, complex and pooled variants.

All backbones consume the same raw evidence features [B, T, F] and expose the
same interface: ``forward(features) -> dict`` with
``final`` [B, H_out] (real features at the last step) and
``steps`` [B, T, H_out] (real features at every step).
Complex backbones additionally expose ``latent_complex`` [B, T, H] for
phase-trajectory analysis.
"""

import math

import torch
from torch import nn

from complex_thinking.models import ComplexLinear, ModReLU, complex_to_features, feature_dim

ACTIVATIONS = {"modrelu": ModReLU, "tanh_complex": None}


class ComplexRNNCell(nn.Module):
    """z[t+1] = activation(W z[t] + U x[t] + b) with complex weights."""

    def __init__(self, input_pairs: int, hidden: int, activation: str = "modrelu") -> None:
        super().__init__()
        if activation not in ("modrelu", "split_relu"):
            raise ValueError(f"Unknown complex activation: {activation}")
        self.hidden = hidden
        self.state_linear = ComplexLinear(hidden, hidden)
        self.input_linear = ComplexLinear(input_pairs, hidden)
        self.bias_real = nn.Parameter(torch.zeros(hidden))
        self.bias_imag = nn.Parameter(torch.zeros(hidden))
        if activation == "modrelu":
            self.activation: nn.Module = ModReLU(hidden)
        else:
            from complex_thinking.models import SplitReLU

            self.activation = SplitReLU()

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        pre = self.state_linear(z) + self.input_linear(x)
        pre = torch.complex(pre.real + self.bias_real, pre.imag + self.bias_imag)
        return self.activation(pre)


def pair_real_features(x: torch.Tensor) -> torch.Tensor:
    """Group the last dimension into complex pairs; pads with a zero if odd."""
    if x.shape[-1] % 2 != 0:
        x = torch.cat((x, torch.zeros(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)), dim=-1)
    return torch.complex(x[..., 0::2], x[..., 1::2])


class RealBackbone(nn.Module):
    """Real-valued RNN over evidence features (nn.RNN with manual scan output)."""

    def __init__(self, in_features: int, hidden: int = 32, readout: str = "identity") -> None:
        super().__init__()
        self.hidden = hidden
        self.cell = nn.RNNCell(in_features, hidden)
        self.readout = readout

    @property
    def output_dim(self) -> int:
        return self.hidden if self.readout == "identity" else 2 * self.hidden

    def forward(self, features: torch.Tensor) -> dict:
        batch, steps, _ = features.shape
        h = torch.zeros(batch, self.hidden, dtype=features.dtype, device=features.device)
        outputs = []
        for t in range(steps):
            h = torch.tanh(self.cell(features[:, t], h))
            outputs.append(h)
        return {
            "final": h,
            "steps": torch.stack(outputs, dim=1),
            "hidden_real": h,
        }


class RealGRUBackbone(nn.Module):
    """Gated real baseline (GRU): tests whether gated real recurrence closes
    memory gaps that the vanilla tanh RNN cannot."""

    def __init__(self, in_features: int, hidden: int = 32, readout: str = "identity") -> None:
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(in_features, hidden)
        self.readout = readout

    @property
    def output_dim(self) -> int:
        return self.hidden

    def forward(self, features: torch.Tensor) -> dict:
        batch, steps, _ = features.shape
        h = torch.zeros(batch, self.hidden, dtype=features.dtype, device=features.device)
        outputs = []
        for t in range(steps):
            h = self.cell(features[:, t], h)
            outputs.append(h)
        return {"final": h, "steps": torch.stack(outputs, dim=1), "hidden_real": h}


class RealBackboneNoMemory(nn.Module):
    """Memoryless real baseline: per-step linear + tanh, no recurrent state."""

    def __init__(self, in_features: int, hidden: int = 32, readout: str = "identity") -> None:
        super().__init__()
        self.hidden = hidden
        self.layer = nn.Linear(in_features, hidden)
        self.readout = readout

    @property
    def output_dim(self) -> int:
        return self.hidden if self.readout == "identity" else 2 * self.hidden

    def forward(self, features: torch.Tensor) -> dict:
        steps = torch.tanh(self.layer(features))
        return {"final": steps[:, -1], "steps": steps, "hidden_real": steps[:, -1]}


class ComplexBackbone(nn.Module):
    """Complex-valued RNN over paired evidence features.

    Readout encodings follow the repo convention (``complex_to_features``):
    cartesian, polar (log|z|, theta), polar_cossin (log|z|, cos, sin),
    magnitude (log|z| only, phase-ablated) and phase (cos, sin only).
    """

    def __init__(
        self,
        in_features: int,
        hidden: int = 32,
        readout: str = "polar_cossin",
        activation: str = "modrelu",
        input_phase: str = "keep",
    ) -> None:
        super().__init__()
        if readout not in ("cartesian", "polar", "polar_cossin", "magnitude", "phase"):
            raise ValueError(f"Unknown complex readout: {readout}")
        if input_phase not in ("keep", "random", "zero"):
            raise ValueError(f"Unknown input_phase: {input_phase}")
        self.hidden = hidden
        self.readout = readout
        self.input_phase = input_phase
        in_pairs = (in_features + 1) // 2
        self.cell = ComplexRNNCell(in_pairs, hidden, activation=activation)

    @property
    def output_dim(self) -> int:
        return feature_dim(self.readout, self.hidden)

    def _apply_input_phase(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_phase == "keep":
            return x
        magnitude = torch.abs(x)
        if self.input_phase == "zero":
            return magnitude.to(torch.cfloat)
        phase = torch.rand_like(x.real) * 2 * math.pi
        return magnitude * torch.exp(1j * phase).to(torch.cfloat)

    def forward(self, features: torch.Tensor) -> dict:
        batch, steps, _ = features.shape
        x_all = pair_real_features(features)
        z = torch.zeros(batch, self.hidden, dtype=torch.cfloat, device=features.device)
        outputs = []
        latents = []
        for t in range(steps):
            z = self.cell(z, self._apply_input_phase(x_all[:, t]))
            outputs.append(complex_to_features(z, self.readout))
            latents.append(z)
        latent = torch.stack(latents, dim=1)
        return {
            "final": outputs[-1],
            "steps": torch.stack(outputs, dim=1),
            "latent_complex": latent,
        }


def pooled_mlp_backbone(in_features: int, hidden: int = 32, seq_len: int = 24) -> nn.Module:
    """Feed-forward control: mean-pool the evidence features, then an MLP.

    Exposes the backbone interface; ``steps`` repeats the pooled features.
    """

    class _Pooled(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, hidden)
            )
            self.output_dim = hidden

        def forward(self, features: torch.Tensor) -> dict:
            pooled = features.mean(dim=1)
            h = self.network(pooled)
            steps = h.unsqueeze(1).expand(-1, features.shape[1], -1)
            return {"final": h, "steps": steps, "hidden_real": h}

    return _Pooled()


class AttentionBackbone(nn.Module):
    """Real RNN with attention pooling over per-step hidden states.

    ``mode="real"``: standard scaled dot-product attention with a learned query.
    ``mode="phase"``: complex phase-aware attention; per-step relevance is
    computed from the complex inner product between a learned complex query and
    the complex hidden state, i.e. |<q, z_t>|^2, then normalised with softmax.
    """

    def __init__(self, in_features: int, hidden: int = 32, mode: str = "real") -> None:
        super().__init__()
        if mode not in ("real", "phase"):
            raise ValueError(f"Unknown attention mode: {mode}")
        self.hidden = hidden
        self.mode = mode
        self.rnn = RealBackbone(in_features, hidden, readout="identity")
        self.query = nn.Parameter(torch.randn(hidden) * 0.02)
        if mode == "phase":
            self.query_imag = nn.Parameter(torch.randn(hidden) * 0.02)
        self.value_proj = nn.Linear(hidden, 2 * hidden)

    @property
    def output_dim(self) -> int:
        return 2 * self.hidden

    def forward(self, features: torch.Tensor) -> dict:
        base = self.rnn(features)
        steps = base["steps"]  # [B, T, H]
        flat = steps.reshape(-1, self.hidden)
        projected = self.value_proj(flat).reshape(*steps.shape[:-1], 2 * self.hidden)
        if self.mode == "real":
            scores = torch.einsum("bth,h->bt", steps, self.query) / math.sqrt(self.hidden)
            weights = torch.softmax(scores, dim=-1)
            pooled = torch.einsum("bt,bth->bh", weights, projected)
            context = pooled
        else:
            complex_steps = torch.complex(steps, torch.zeros_like(steps))
            query = torch.complex(self.query, self.query_imag)
            scores = complex_steps.matmul(query).abs().pow(2) / math.sqrt(self.hidden)
            weights = torch.softmax(scores, dim=-1)
            pooled = torch.einsum("bt,bth->bh", weights, projected)
            context = pooled
        return {
            "final": context,
            "steps": projected,
            "attention_weights": weights,
            "hidden_real": base["hidden_real"],
        }


def count_backbone_parameters(backbone: nn.Module) -> int:
    from complex_thinking.models import count_parameters

    return count_parameters(backbone)


def match_real_hidden_rnn(target_parameters: int, in_features: int) -> int:
    """Search a real-RNN hidden size whose scalar parameter count is closest."""
    best, best_gap = 8, float("inf")
    for hidden in range(4, 129):
        gap = abs(count_backbone_parameters(RealBackbone(in_features, hidden)) - target_parameters)
        if gap < best_gap:
            best_gap, best = gap, hidden
    return best
