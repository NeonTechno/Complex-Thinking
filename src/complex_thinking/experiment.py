"""Training and evaluation routines."""

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from complex_thinking.data import corrupt_features, get_dataset
from complex_thinking.metrics import classification_metrics
from complex_thinking.models import (
    ComplexMLP,
    GroupAveragedRealMLP,
    LearnedPairingMLP,
    PolarFeatureMLP,
    RealMLP,
    count_parameters,
    match_real_hidden,
)

MODEL_PRESETS: dict[str, dict] = {
    "real": {"kind": "real"},
    "complex": {"kind": "complex"},
    "complex_phase": {"kind": "complex", "feature_encoding": "polar_cossin"},
    "complex_phase_polar": {"kind": "complex", "feature_encoding": "polar"},
    "complex_phase_only": {"kind": "complex", "feature_encoding": "phase"},
    "complex_no_phase": {"kind": "complex", "feature_encoding": "magnitude"},
    "complex_input_magnitude": {"kind": "complex", "input_encoding": "magnitude"},
    "complex_input_zero_phase": {"kind": "complex", "input_phase": "zero"},
    "complex_input_random_phase": {"kind": "complex", "input_phase": "random"},
    "complex_input_shuffle_phase": {"kind": "complex", "input_phase": "shuffle"},
    "complex_polar_input": {"kind": "complex", "input_encoding": "polar"},
    "complex_cardioid": {"kind": "complex", "activation": "cardioid"},
    "complex_split_relu": {"kind": "complex", "activation": "split_relu"},
    "complex_polar_weights": {"kind": "complex", "param_mode": "polar"},
    "real_matched": {"kind": "real", "param_match": True},
    "real_group_avg": {"kind": "real_group_avg", "group_size": 8},
    "real_polar": {"kind": "real_polar", "variant": "polar_cossin"},
    "real_polar_matched": {"kind": "real_polar", "variant": "polar_cossin", "param_match": True},
    "real_polar_phase_only": {"kind": "real_polar", "variant": "phase_only"},
    "real_polar_magnitude_only": {"kind": "real_polar", "variant": "magnitude_only"},
    "complex_learned_pairing": {"kind": "learned_pairing"},
}


@dataclass
class RunConfig:
    """Full specification of one experiment run."""

    models: list[str] = field(default_factory=lambda: ["real", "complex"])
    dataset: str = "two_moons"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 50
    width: int = 32
    depth: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int | None = None
    train_noise: float = 0.15
    test_noise: float = 0.35
    n_samples: int = 2400
    conflict_probability: float = 0.4
    model_kwargs: dict[str, dict] = field(default_factory=dict)
    save_checkpoints: bool = False

    def dataset_kwargs(self) -> dict:
        if self.dataset == "conflict":
            return {
                "train_noise": self.train_noise,
                "test_noise": self.test_noise,
                "n_samples": self.n_samples,
                "conflict_probability": self.conflict_probability,
            }
        if self.dataset == "blobs_shift":
            return {
                "train_noise": self.train_noise,
                "n_samples": self.n_samples,
            }
        return {
            "train_noise": self.train_noise,
            "test_noise": self.test_noise,
            "n_samples": self.n_samples,
        }

    def to_dict(self) -> dict:
        return {
            "models": list(self.models),
            "dataset": self.dataset,
            "seeds": list(self.seeds),
            "epochs": self.epochs,
            "width": self.width,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "train_noise": self.train_noise,
            "test_noise": self.test_noise,
            "n_samples": self.n_samples,
            "conflict_probability": self.conflict_probability,
            "model_kwargs": self.model_kwargs,
            "save_checkpoints": self.save_checkpoints,
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_kwargs(model_name: str, config: RunConfig) -> dict:
    preset = dict(MODEL_PRESETS[model_name])
    preset.update(config.model_kwargs.get(model_name, {}))
    return preset


def build_model(
    model_name: str,
    config: RunConfig,
    in_features: int,
    num_classes: int = 2,
) -> nn.Module:
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {sorted(MODEL_PRESETS)}.")
    options = resolve_model_kwargs(model_name, config)
    kind = options.pop("kind")
    param_match = options.pop("param_match", False)
    if kind == "real":
        hidden = options.pop("hidden_sizes", None)
        if hidden is not None:
            hidden = tuple(hidden)
        model = RealMLP(
            width=config.width,
            num_classes=num_classes,
            in_features=in_features,
            hidden_sizes=hidden,
        )
        if param_match:
            complex_options = resolve_model_kwargs("complex", config)
            complex_options.pop("kind")
            complex_probe = ComplexMLP(
                width=config.width,
                num_classes=num_classes,
                in_features=in_features,
                depth=config.depth,
                **complex_options,
            )
            target = count_parameters(complex_probe)
            hidden = match_real_hidden(target, in_features=in_features, num_classes=num_classes)
            model = RealMLP(
                width=config.width,
                num_classes=num_classes,
                in_features=in_features,
                hidden_sizes=hidden,
            )
        return model
    if kind == "real_group_avg":
        group_size = options.pop("group_size", 8)
        return GroupAveragedRealMLP(
            width=config.width,
            num_classes=num_classes,
            in_features=in_features,
            group_size=group_size,
        )
    if kind == "real_polar":
        variant = options.pop("variant", "polar_cossin")
        width = config.width
        if param_match:
            complex_options = resolve_model_kwargs("complex", config)
            complex_options.pop("kind")
            complex_probe = ComplexMLP(
                width=config.width,
                num_classes=num_classes,
                in_features=in_features,
                depth=config.depth,
                **complex_options,
            )
            target = count_parameters(complex_probe)
            best_gap = float("inf")
            for candidate in range(4, 257):
                probe = PolarFeatureMLP(
                    width=candidate,
                    num_classes=num_classes,
                    in_features=in_features,
                    depth=config.depth,
                    variant=variant,
                )
                gap = abs(count_parameters(probe) - target)
                if gap < best_gap:
                    best_gap = gap
                    width = candidate
        return PolarFeatureMLP(
            width=width,
            num_classes=num_classes,
            in_features=in_features,
            depth=config.depth,
            variant=variant,
        )
    if kind == "learned_pairing":
        options.pop("param_match", None)
        return LearnedPairingMLP(
            width=config.width,
            num_classes=num_classes,
            in_features=in_features,
            depth=config.depth,
            **options,
        )
    return ComplexMLP(
        width=config.width,
        num_classes=num_classes,
        in_features=in_features,
        depth=config.depth,
        **options,
    )


def train_model(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    learning_rate: float,
    weight_decay: float = 0.0,
    batch_size: int | None = None,
) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    model.train()
    n = x_train.shape[0]
    for _ in range(epochs):
        if batch_size is None or batch_size >= n:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train), y_train)
            loss.backward()
            optimizer.step()
        else:
            permutation = torch.randperm(n)
            for start_idx in range(0, n, batch_size):
                batch = permutation[start_idx : start_idx + batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
    return time.perf_counter() - start


def run_one(
    model_name: str,
    seed: int,
    epochs: int = 50,
    width: int = 32,
    depth: int = 2,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int | None = None,
    dataset: str = "two_moons",
    train_noise: float = 0.15,
    test_noise: float = 0.35,
    n_samples: int = 2400,
    conflict_probability: float = 0.4,
    model_kwargs: dict | None = None,
    return_model: bool = False,
    return_data: bool = False,
) -> dict:
    config = RunConfig(
        models=[model_name],
        dataset=dataset,
        epochs=epochs,
        width=width,
        depth=depth,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        batch_size=batch_size,
        train_noise=train_noise,
        test_noise=test_noise,
        n_samples=n_samples,
        conflict_probability=conflict_probability,
        model_kwargs=model_kwargs or {},
    )
    return run_config_once(
        config, model_name, seed, return_model=return_model, return_data=return_data
    )


def run_config_once(
    config: RunConfig,
    model_name: str,
    seed: int,
    return_model: bool = False,
    return_data: bool = False,
) -> dict:
    set_seed(seed)
    x_train, y_train, x_test, y_test = get_dataset(config.dataset, seed, **config.dataset_kwargs())
    model = build_model(model_name, config, in_features=x_train.shape[1])
    training_seconds = train_model(
        model,
        x_train,
        y_train,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
    )

    model.eval()
    with torch.no_grad():
        logits = model(x_test)
        metrics = classification_metrics(logits, y_test)

    row: dict = {
        "model": model_name,
        "seed": seed,
        "dataset": config.dataset,
        "epochs": config.epochs,
        "width": config.width,
        "depth": config.depth,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "batch_size": config.batch_size if config.batch_size is not None else 0,
        "train_noise": config.train_noise,
        "test_noise": config.test_noise,
        "n_samples": config.n_samples,
        "conflict_probability": config.conflict_probability,
        "parameters": count_parameters(model),
        "training_seconds": training_seconds,
        **metrics,
    }
    if return_model:
        row["model_object"] = model
    if return_data:
        row["x_train"] = x_train
        row["y_train"] = y_train
        row["x_test"] = x_test
        row["y_test"] = y_test
    return row


def run_corruption_sweep(
    model_name: str,
    seed: int,
    corruption_modes: list[str],
    severities: list[float],
    config: RunConfig,
) -> list[dict]:
    set_seed(seed)
    x_train, y_train, x_test, y_test = get_dataset(config.dataset, seed, **config.dataset_kwargs())
    model = build_model(model_name, config, in_features=x_train.shape[1])
    train_model(
        model,
        x_train,
        y_train,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
    )
    model.eval()
    rows = []
    for mode in corruption_modes:
        for severity in severities:
            with torch.no_grad():
                corrupted = corrupt_features(x_test, mode, severity, seed=seed)
                logits = model(corrupted)
                metrics = classification_metrics(logits, y_test)
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "corruption_mode": mode,
                    "severity": severity,
                    **metrics,
                }
            )
    return rows
