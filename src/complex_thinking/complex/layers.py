"""Complex-valued convolutional layers implemented with real-valued parameters."""

import torch
from torch import nn


class _ComplexConv(nn.Module):
    def __init__(self, conv_factory, in_channels: int, out_channels: int, **kwargs) -> None:
        super().__init__()
        self.real = conv_factory(in_channels, out_channels, **kwargs)
        self.imag = conv_factory(in_channels, out_channels, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(x):
            raise TypeError("Complex convolution expects a complex-valued tensor.")
        real = self.real(x.real) - self.imag(x.imag)
        imag = self.real(x.imag) + self.imag(x.real)
        return torch.complex(real, imag)


def ComplexConv1d(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
) -> _ComplexConv:
    return _ComplexConv(
        nn.Conv1d, in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
    )


def ComplexConv2d(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
) -> _ComplexConv:
    return _ComplexConv(
        nn.Conv2d, in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding
    )
