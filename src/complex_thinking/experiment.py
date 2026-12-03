"""Training and evaluation routines."""

import random
import time

import numpy as np
import torch
from torch import nn

from complex_thinking.data import make_moons_split
from complex_thinking.metrics import classification_metrics
from complex_thinking.models import ComplexMLP, RealMLP, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one(
    model_name: str,
    seed: int,
    epochs: int = 50,
    width: int = 32,
    learning_rate: float = 1e-3,
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
) -> dict[str, float | int | str]:
    set_seed(seed)
    x_train, y_train, x_test, y_test = make_moons_split(
        seed, train_noise, test_noise, n_samples
    )
    model: nn.Module
    if model_name == "real":
        model = RealMLP(width=width)
    elif model_name == "complex":
        model = ComplexMLP(width=width)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()
    training_seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        logits = model(x_test)
        metrics = classification_metrics(logits, y_test)

    return {
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "width": width,
        "learning_rate": learning_rate,
        "train_noise": train_noise,
        "test_noise": test_noise,
        "n_samples": n_samples,
        "parameters": count_parameters(model),
        "training_seconds": training_seconds,
        **metrics,
    }
