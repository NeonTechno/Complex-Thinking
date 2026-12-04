"""PyTorch model zoo: dense, convolutional and recurrent classifiers."""

import time

import numpy as np
import torch
from torch import nn


class TorchDenseClassifier(nn.Module):
    def __init__(
        self,
        in_features: int = 2,
        num_classes: int = 2,
        hidden_sizes: tuple[int, ...] = (64, 64),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = in_features
        for size in hidden_sizes:
            block: list[nn.Module] = [nn.Linear(current, size), nn.GELU()]
            if dropout > 0:
                block.append(nn.Dropout(dropout))
            layers.extend(block)
            current = size
        layers.append(nn.Linear(current, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CNNClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        width: int = 8,
        length: int = 16,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(width, num_classes)
        self.length = length
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, None, :]
        logits = self.features(x).squeeze(-1)
        return self.classifier(logits)


class SequenceClassifier(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 16,
        num_layers: int = 1,
        num_classes: int = 2,
        cell: str = "lstm",
    ) -> None:
        super().__init__()
        if cell == "lstm":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        elif cell == "gru":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        else:
            raise ValueError(f"Unknown cell: {cell}")
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x[:, :, None]
        output, _ = self.rnn(x)
        return self.classifier(output[:, -1, :])


def count_torch_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def fit_torch_model(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int | None = None,
    seed: int = 0,
) -> dict:
    """Train with full-batch or mini-batch Adam; returns history and timing."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    n = x_train.shape[0]
    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        if batch_size is None or batch_size >= n:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train), y_train)
            loss.backward()
            optimizer.step()
            history.append(float(loss.item()))
        else:
            permutation = torch.randperm(n)
            epoch_loss = 0.0
            for start_idx in range(0, n, batch_size):
                batch = permutation[start_idx : start_idx + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch.numel()
            history.append(epoch_loss / n)
    model.eval()
    return {
        "loss_history": history,
        "training_seconds": time.perf_counter() - start,
        "parameters": count_torch_parameters(model),
    }


def predict_logits(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(x).numpy()
