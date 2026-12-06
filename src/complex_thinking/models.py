"""Real-valued and complex-valued neural network baselines."""

import math

import torch
from torch import nn


class ComplexLinear(nn.Module):
    """Complex affine layer z -> W z + b with real-valued parameters.

    The weight is stored as separate real and imaginary parts so that all
    optimiser state remains real. ``param_mode="polar"`` instead stores a
    magnitude and a phase per entry and reconstructs W = m * exp(i theta) on
    every forward pass.
    """

    def __init__(self, in_features: int, out_features: int, param_mode: str = "cartesian") -> None:
        super().__init__()
        if param_mode not in ("cartesian", "polar"):
            raise ValueError(f"Unknown param_mode: {param_mode}")
        self.param_mode = param_mode
        if param_mode == "cartesian":
            self.real = nn.Linear(in_features, out_features, bias=False)
            self.imag = nn.Linear(in_features, out_features, bias=False)
        else:
            scale = 1.0 / math.sqrt(in_features)
            self.weight_magnitude = nn.Parameter(
                torch.empty(out_features, in_features).uniform_(0.0, scale)
            )
            self.weight_phase = nn.Parameter(
                torch.empty(out_features, in_features).uniform_(-math.pi, math.pi)
            )
        self.bias_real = nn.Parameter(torch.zeros(out_features))
        self.bias_imag = nn.Parameter(torch.zeros(out_features))

    def weight(self) -> torch.Tensor:
        if self.param_mode == "cartesian":
            return torch.complex(self.real.weight, self.imag.weight)
        return torch.polar(self.weight_magnitude, self.weight_phase)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("ComplexLinear expects a complex-valued input tensor.")
        weight = self.weight()
        real = torch.nn.functional.linear(x.real, weight.real, self.bias_real) - (
            torch.nn.functional.linear(x.imag, weight.imag)
        )
        imag = torch.nn.functional.linear(x.imag, weight.real) + (
            torch.nn.functional.linear(x.real, weight.imag, self.bias_imag)
        )
        return torch.complex(real, imag)


class ModReLU(nn.Module):
    """Magnitude thresholding that preserves the input phase."""

    def __init__(self, features: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        scale = torch.relu(magnitude + self.bias) / (magnitude + self.eps)
        return z * scale


class Cardioid(nn.Module):
    """Cardioid activation: phase preserved, magnitude mapped to (1 + cos r) / 2."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(z)
        unit = z / (magnitude + self.eps)
        return unit * (1.0 + torch.cos(magnitude)) / 2.0


class SplitReLU(nn.Module):
    """Elementwise ReLU applied independently to real and imaginary parts."""

    def __init__(self, features: int = 0, eps: float = 1e-8) -> None:
        super().__init__()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(torch.relu(z.real), torch.relu(z.imag))


ACTIVATIONS = {"modrelu": ModReLU, "cardioid": Cardioid, "split_relu": SplitReLU}

FEATURE_ENCODINGS = ("cartesian", "polar", "polar_cossin", "magnitude", "phase")
INPUT_ENCODINGS = ("cartesian", "polar", "magnitude")
PHASE_ABLATIONS = ("keep", "zero", "random", "shuffle")


def _apply_phase_ablation(
    z: torch.Tensor, mode: str, generator: torch.Generator | None = None
) -> torch.Tensor:
    if mode == "keep":
        return z
    magnitude = torch.abs(z)
    if mode == "zero":
        return magnitude.to(torch.cfloat)
    if mode == "random":
        batch = z.shape[0]
        phase = torch.rand(batch, 1, generator=generator, device=z.device) * 2 * math.pi
        return magnitude * torch.exp(1j * phase).to(torch.cfloat)
    if mode == "shuffle":
        phase = torch.angle(z)
        permuted = phase[torch.randperm(phase.shape[0], generator=generator)]
        return magnitude * torch.exp(1j * permuted).to(torch.cfloat)
    raise ValueError(f"Unknown phase ablation: {mode}")


def complex_to_features(z: torch.Tensor, encoding: str) -> torch.Tensor:
    if encoding == "cartesian":
        return torch.cat((z.real, z.imag), dim=-1)
    if encoding == "polar":
        return torch.cat((torch.log1p(torch.abs(z)), torch.angle(z)), dim=-1)
    if encoding == "polar_cossin":
        return torch.cat(
            (
                torch.log1p(torch.abs(z)),
                torch.cos(torch.angle(z)),
                torch.sin(torch.angle(z)),
            ),
            dim=-1,
        )
    if encoding == "magnitude":
        return torch.log1p(torch.abs(z))
    if encoding == "phase":
        angle = torch.angle(z)
        return torch.cat((torch.cos(angle), torch.sin(angle)), dim=-1)
    raise ValueError(f"Unknown feature encoding: {encoding}")


def feature_dim(encoding: str, width: int) -> int:
    return {
        "cartesian": 2 * width,
        "polar": 2 * width,
        "polar_cossin": 3 * width,
        "magnitude": width,
        "phase": 2 * width,
    }[encoding]


class ComplexMLP(nn.Module):
    """Complex-valued MLP for real-valued inputs grouped into complex pairs.

    ``in_features`` real inputs are grouped into ``in_features // 2`` complex
    numbers. Input encoding, phase ablations, complex activation, hidden
    parameterisation and readout encoding are all configurable so that
    phase-ablated controls share the architecture and training budget.
    """

    def __init__(
        self,
        width: int = 32,
        num_classes: int = 2,
        in_features: int = 2,
        depth: int = 2,
        input_encoding: str = "cartesian",
        input_phase: str = "keep",
        feature_encoding: str = "cartesian",
        activation: str = "modrelu",
        param_mode: str = "cartesian",
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError("in_features must be even to form complex pairs.")
        if input_encoding not in INPUT_ENCODINGS:
            raise ValueError(f"Unknown input_encoding: {input_encoding}")
        if input_phase not in PHASE_ABLATIONS:
            raise ValueError(f"Unknown input_phase: {input_phase}")
        if feature_encoding not in FEATURE_ENCODINGS:
            raise ValueError(f"Unknown feature_encoding: {feature_encoding}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        self.input_encoding = input_encoding
        self.input_phase = input_phase
        self.feature_encoding = feature_encoding
        self.in_features = in_features

        n_complex = in_features // 2
        layers: list[nn.Module] = []
        current = n_complex
        for _ in range(depth):
            layers.append(ComplexLinear(current, width, param_mode=param_mode))
            layers.append(ACTIVATIONS[activation](width))
            current = width
        self.layers = nn.Sequential(*layers)
        self.classifier = nn.Linear(feature_dim(feature_encoding, width), num_classes)

    def encode_input(
        self, x: torch.Tensor, phase_generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if self.input_encoding == "cartesian":
            z = torch.complex(x[:, 0::2], x[:, 1::2])
        elif self.input_encoding == "polar":
            real, imag = x[:, 0::2], x[:, 1::2]
            z = torch.polar(torch.sqrt(real * real + imag * imag + 1e-12), torch.atan2(imag, real))
        elif self.input_encoding == "magnitude":
            real, imag = x[:, 0::2], x[:, 1::2]
            z = torch.sqrt(real * real + imag * imag + 1e-12).to(torch.cfloat)
        else:
            raise ValueError(f"Unknown input_encoding: {self.input_encoding}")
        return _apply_phase_ablation(z, self.input_phase, phase_generator)

    def forward(
        self, x: torch.Tensor, phase_generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"Expected input with shape [batch, {self.in_features}].")
        z = self.encode_input(x, phase_generator)
        z = self.layers(z)
        features = complex_to_features(z, self.feature_encoding)
        return self.classifier(features)


class PolarFeatureMLP(nn.Module):
    """Real MLP on explicit polar features (log r, cos theta, sin theta) per pair.

    This is the critical control for Experiment H: it receives exactly the
    same per-pair information that the complex model's phase-and-magnitude
    readout exposes (``polar_cossin``), but performs no complex-valued
    arithmetic. in_features real inputs are grouped into in_features // 2
    pairs, each contributing three real features, so the effective input
    dimension is 3 * in_features // 2. With the "phase_only" variant only
    (cos theta, sin theta) are kept, matching the complex phase-only model's
    readout input.
    """

    def __init__(
        self,
        width: int = 32,
        num_classes: int = 2,
        in_features: int = 2,
        depth: int = 2,
        variant: str = "polar_cossin",
    ) -> None:
        super().__init__()
        if variant not in ("polar_cossin", "phase_only", "magnitude_only"):
            raise ValueError(f"Unknown polar variant: {variant}")
        if in_features % 2 != 0:
            raise ValueError("in_features must be even to form complex pairs.")
        self.in_features = in_features
        self.variant = variant
        per_pair = {"polar_cossin": 3, "phase_only": 2, "magnitude_only": 1}[variant]
        hidden: list[nn.Module] = []
        current = per_pair * (in_features // 2)
        for _ in range(depth):
            hidden.append(nn.Linear(current, 2 * width))
            hidden.append(nn.GELU())
            current = 2 * width
        hidden.append(nn.Linear(current, num_classes))
        self.network = nn.Sequential(*hidden)

    def polar_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"Expected input with shape [batch, {self.in_features}].")
        a, b = x[:, 0::2], x[:, 1::2]
        r = torch.sqrt(a * a + b * b + 1e-12)
        theta = torch.atan2(b, a)
        if self.variant == "polar_cossin":
            return torch.cat(
                (torch.log1p(r), torch.cos(theta), torch.sin(theta)), dim=-1
            )
        if self.variant == "phase_only":
            return torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1)
        return torch.log1p(r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.polar_features(x))


class LearnedPairingMLP(nn.Module):
    """Learned feature pairing: real linear projection, then complex formation.

    A trainable real linear layer mixes the raw input features into 2K
    channels that are subsequently interpreted as K complex numbers by a
    ComplexMLP. Unlike index-based pairings this lets the network choose its
    own pairing at the cost of 2 * in_features * K additional parameters,
    which must be accounted for in any fairness comparison.
    """

    def __init__(
        self,
        width: int = 32,
        num_classes: int = 2,
        in_features: int = 2,
        depth: int = 2,
        n_complex: int | None = None,
        **complex_kwargs: object,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError("in_features must be even to form complex pairs.")
        self.in_features = in_features
        self.n_complex = n_complex if n_complex is not None else in_features // 2
        self.projection = nn.Linear(in_features, 2 * self.n_complex)
        self.complex_mlp = ComplexMLP(
            width=width,
            num_classes=num_classes,
            in_features=2 * self.n_complex,
            depth=depth,
            **complex_kwargs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"Expected input with shape [batch, {self.in_features}].")
        return self.complex_mlp(self.projection(x))


class GroupAveragedRealMLP(nn.Module):
    """Rotation-invariant control: average a real MLP's logits over rotations.

    forward(x) = (1/K) * sum_k RealMLP(R(k * 2*pi/K) x). The output is exactly
    invariant to rotations of the input by any multiple of 2*pi/K, and
    approximately invariant to arbitrary rotations for large K. This is an
    architecture-level invariance control for the phase-geometry experiments:
    it achieves invariance by brute-force group averaging at K times the
    compute, not by learning. Under anisotropic scaling or translation the
    averaging no longer commutes with the transform, which the experiments
    make visible.
    """

    def __init__(
        self,
        width: int = 32,
        num_classes: int = 2,
        in_features: int = 2,
        group_size: int = 8,
        hidden_sizes: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if group_size < 1:
            raise ValueError("group_size must be >= 1.")
        self.group_size = group_size
        self.in_features = in_features
        self.network = RealMLP(
            width=width,
            num_classes=num_classes,
            in_features=in_features,
            hidden_sizes=hidden_sizes,
        )
        angles = [2 * math.pi * k / group_size for k in range(group_size)]
        rotations = []
        for angle in angles:
            rotations.append(
                torch.tensor(
                    [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
                    dtype=torch.float32,
                )
            )
        self.register_buffer("rotations", torch.stack(rotations))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(f"Expected input with shape [batch, {self.in_features}].")
        rotated = torch.einsum("kab,nb->nka", self.rotations.to(x.dtype), x[:, :2])
        rotated = rotated.permute(1, 0, 2)
        rest = x[:, 2:].unsqueeze(0).expand(self.group_size, x.shape[0], -1)
        inputs = torch.cat((rotated, rest), dim=-1) if rest.shape[-1] else rotated
        logits = self.network(inputs.reshape(-1, self.in_features))
        return logits.reshape(self.group_size, x.shape[0], -1).mean(dim=0)


class RealMLP(nn.Module):
    """Real-valued MLP baseline with configurable hidden layer sizes."""

    def __init__(
        self,
        width: int = 32,
        num_classes: int = 2,
        in_features: int = 2,
        hidden_sizes: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        hidden = hidden_sizes if hidden_sizes is not None else (2 * width, 2 * width)
        layers: list[nn.Module] = []
        current = in_features
        for size in hidden:
            layers.append(nn.Linear(current, size))
            layers.append(nn.GELU())
            current = size
        layers.append(nn.Linear(current, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable real scalar parameters (complex tensors count as two)."""
    total = 0
    for parameter in model.parameters():
        multiplier = 2 if torch.is_complex(parameter) else 1
        total += parameter.numel() * multiplier
    return total


def match_real_hidden(
    target_parameters: int,
    in_features: int = 2,
    num_classes: int = 2,
    num_hidden: int = 2,
) -> tuple[int, ...]:
    """Search hidden widths so a RealMLP has close to ``target_parameters`` scalars."""
    best: tuple[int, ...] | None = None
    best_gap = float("inf")
    for first in range(4, 257):
        sizes = (first, first)
        model = RealMLP(in_features=in_features, num_classes=num_classes, hidden_sizes=sizes)
        gap = abs(count_parameters(model) - target_parameters)
        if gap < best_gap:
            best_gap = gap
            best = sizes
    return best if best is not None else (2 * 32, 2 * 32)
