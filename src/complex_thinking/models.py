"""Real-valued and complex-valued neural network baselines."""

import torch
from torch import nn


class ComplexLinear(nn.Module):
    """A complex affine layer implemented with real-valued parameters."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.real = nn.Linear(in_features, out_features)
        self.imag = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("ComplexLinear expects a complex-valued input tensor.")
        real = self.real(x.real) - self.imag(x.imag)
        imag = self.real(x.imag) + self.imag(x.real)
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


class ComplexMLP(nn.Module):
    """Two-dimensional real input mapped into a complex latent representation."""

    def __init__(self, width: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.layer1 = ComplexLinear(1, width)
        self.activation1 = ModReLU(width)
        self.layer2 = ComplexLinear(width, width)
        self.activation2 = ModReLU(width)
        self.classifier = nn.Linear(2 * width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Expected input with shape [batch, 2].")
        z = torch.complex(x[:, :1], x[:, 1:2])
        z = self.activation1(self.layer1(z))
        z = self.activation2(self.layer2(z))
        features = torch.cat((z.real, z.imag), dim=-1)
        return self.classifier(features)


class RealMLP(nn.Module):
    """Real-valued baseline with a 2*width hidden representation."""

    def __init__(self, width: int = 32, num_classes: int = 2) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable real scalar parameters (complex tensors count as two)."""
    total = 0
    for parameter in model.parameters():
        multiplier = 2 if torch.is_complex(parameter) else 1
        total += parameter.numel() * multiplier
    return total
