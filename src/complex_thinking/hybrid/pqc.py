"""Hybrid quantum-classical learning.

A vectorised state-vector simulator for parameterised quantum circuits with
exact parameter-shift gradients exposed as a torch autograd function. The
simulator is verified against Cirq in the test suite; all results are
classical simulations and demonstrate nothing about physical quantum devices.
"""

import numpy as np
import torch
from torch import nn


def _apply_ry(state: np.ndarray, theta: np.ndarray, n_qubits: int, k: int) -> None:
    """Apply Ry(theta) to qubit k for a batch of state vectors (in place)."""
    tensor = state.reshape(state.shape[0], 2**k, 2, 2 ** (n_qubits - 1 - k))
    theta = np.atleast_1d(theta)
    cos = np.cos(theta / 2)[:, None, None]
    sin = np.sin(theta / 2)[:, None, None]
    a = tensor[:, :, 0, :].copy()
    b = tensor[:, :, 1, :].copy()
    tensor[:, :, 0, :] = cos * a - sin * b
    tensor[:, :, 1, :] = sin * a + cos * b


def _apply_rz(state: np.ndarray, theta: np.ndarray, n_qubits: int, k: int) -> None:
    tensor = state.reshape(state.shape[0], 2**k, 2, 2 ** (n_qubits - 1 - k))
    theta = np.atleast_1d(theta)
    phase_plus = np.exp(-0.5j * theta)[:, None, None]
    phase_minus = np.exp(0.5j * theta)[:, None, None]
    tensor[:, :, 0, :] *= phase_plus
    tensor[:, :, 1, :] *= phase_minus


def _apply_cnot(state: np.ndarray, n_qubits: int, control: int, target: int) -> None:
    tensor = state.reshape(state.shape[0], 2**n_qubits)
    control_bit = 1 << (n_qubits - 1 - control)
    target_bit = 1 << (n_qubits - 1 - target)
    idx = np.arange(2**n_qubits)
    swap_mask = (idx & control_bit) != 0
    flipped = idx ^ target_bit
    source = np.where(swap_mask, flipped, idx)
    state[:] = tensor[:, source]


def pqc_expectations(
    theta: np.ndarray,
    features: np.ndarray,
    n_qubits: int,
    n_layers: int,
) -> np.ndarray:
    """Evaluate <Z_k> for a data-re-uploading hardware-efficient ansatz.

    theta: [n_layers, n_qubits, 2] rotation parameters.
    features: [batch, n_features] real features, cycled across qubits/layers.
    Returns [batch, n_qubits].
    """
    batch = features.shape[0]
    state = np.zeros((batch, 2**n_qubits), dtype=complex)
    state[:, 0] = 1.0
    n_feat = features.shape[1]
    for layer in range(n_layers):
        for k in range(n_qubits):
            value = features[:, (layer * n_qubits + k) % n_feat]
            _apply_ry(state, np.pi * value, n_qubits, k)
            _apply_rz(state, theta[layer, k, 1], n_qubits, k)
            _apply_ry(state, theta[layer, k, 0], n_qubits, k)
        for control in range(n_qubits - 1):
            _apply_cnot(state, n_qubits, control, control + 1)
    probs = np.abs(state) ** 2
    idx = np.arange(2**n_qubits)
    expectations = np.empty((batch, n_qubits))
    for k in range(n_qubits):
        bit = 1 << (n_qubits - 1 - k)
        parity = np.where(idx & bit, -1.0, 1.0)
        expectations[:, k] = probs @ parity
    return expectations


def pqc_parameter_shift(
    theta: np.ndarray,
    features: np.ndarray,
    n_qubits: int,
    n_layers: int,
    upstream: np.ndarray,
) -> np.ndarray:
    """Exact parameter-shift gradients of sum(upstream * expectations) w.r.t. theta."""
    gradients = np.zeros_like(theta)
    for layer in range(n_layers):
        for k in range(n_qubits):
            for r in range(2):
                plus = theta.copy()
                minus = theta.copy()
                plus[layer, k, r] += np.pi / 2
                minus[layer, k, r] -= np.pi / 2
                e_plus = pqc_expectations(plus, features, n_qubits, n_layers)
                e_minus = pqc_expectations(minus, features, n_qubits, n_layers)
                gradients[layer, k, r] = float(
                    np.sum(upstream * (e_plus - e_minus)) / 2
                )
    return gradients


class _PQCExpectation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta: torch.Tensor, features: torch.Tensor, n_qubits: int, n_layers: int):
        theta_np = theta.detach().numpy().reshape(n_layers, n_qubits, 2)
        features_np = features.detach().numpy()
        expectations = pqc_expectations(theta_np, features_np, n_qubits, n_layers)
        ctx.save_for_backward(theta, features)
        ctx.n_qubits = n_qubits
        ctx.n_layers = n_layers
        return torch.tensor(expectations, dtype=theta.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        theta, features = ctx.saved_tensors
        theta_np = theta.detach().numpy().reshape(ctx.n_layers, ctx.n_qubits, 2)
        upstream = grad_output.detach().numpy()
        gradients = pqc_parameter_shift(
            theta_np, features.detach().numpy(), ctx.n_qubits, ctx.n_layers, upstream
        )
        return (
            torch.tensor(gradients.reshape(-1), dtype=theta.dtype),
            None,
            None,
            None,
        )


class HybridQuantumClassifier(nn.Module):
    """Parameterised quantum circuit feature map + torch linear readout.

    Quantum parameters are trained through exact parameter-shift gradients;
    the classical readout is trained by ordinary backpropagation. Everything
    runs as a classical state-vector simulation.
    """

    def __init__(self, n_qubits: int = 4, n_layers: int = 2, num_classes: int = 2) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.theta = nn.Parameter(torch.zeros(n_layers * n_qubits * 2))
        nn.init.uniform_(self.theta, -0.1, 0.1)
        self.readout = nn.Linear(n_qubits, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expectations = _PQCExpectation.apply(
            self.theta, x, self.n_qubits, self.n_layers
        )
        return self.readout(expectations)

    def parameter_count(self) -> dict[str, int]:
        return {
            "quantum_parameters": int(self.theta.numel()),
            "classical_parameters": sum(p.numel() for p in self.readout.parameters()),
        }


def fit_hybrid_classifier(
    model: HybridQuantumClassifier,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 30,
    learning_rate: float = 0.05,
    batch_size: int = 256,
    seed: int = 0,
) -> list[float]:
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    n = x_train.shape[0]
    for _ in range(epochs):
        permutation = torch.randperm(n, generator=generator)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            batch = permutation[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.numel()
        history.append(epoch_loss / n)
    return history
