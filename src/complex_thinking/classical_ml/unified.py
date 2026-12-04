"""Unified model adapter interface for cross-framework evaluation."""

from typing import Protocol, runtime_checkable

import numpy as np
import torch

from complex_thinking.classical_ml.torch_models import (
    TorchDenseClassifier,
    count_torch_parameters,
    fit_torch_model,
)


@runtime_checkable
class ModelAdapter(Protocol):
    """Common fit/predict interface so any framework can share benchmarks."""

    name: str

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict: ...

    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...

    def parameter_count(self) -> int: ...


class TorchModelAdapter:
    def __init__(
        self,
        name: str,
        model_factory,
        epochs: int = 100,
        learning_rate: float = 1e-3,
        batch_size: int | None = None,
    ) -> None:
        self.name = name
        self.model_factory = model_factory
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.model = None
        self.info: dict = {}

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
        torch.manual_seed(seed)
        self.model = self.model_factory(in_features=x.shape[1])
        self.info = fit_torch_model(
            self.model,
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            seed=seed,
        )
        return self.info

    def predict_logits(self, x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model(torch.tensor(x, dtype=torch.float32)).numpy()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = torch.tensor(self.predict_logits(x))
        return torch.softmax(logits, dim=-1).numpy()

    def parameter_count(self) -> int:
        return count_torch_parameters(self.model)


class ComplexTorchAdapter(TorchModelAdapter):
    """Adapter for the existing ComplexMLP-family models (models.py)."""

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
        super().fit(x, y, seed=seed)
        from complex_thinking.models import count_parameters

        self.info["parameters"] = count_parameters(self.model)
        return self.info

    def parameter_count(self) -> int:
        from complex_thinking.models import count_parameters

        return count_parameters(self.model)


class HybridQuantumAdapter(TorchModelAdapter):
    """Adapter for the parameter-shift-trained hybrid quantum-classical model."""

    def __init__(self, name: str = "hybrid_pqc", n_qubits: int = 4, n_layers: int = 2, **kwargs) -> None:
        super().__init__(name, None, **kwargs)
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
        from complex_thinking.hybrid import HybridQuantumClassifier, fit_hybrid_classifier

        self.model = HybridQuantumClassifier(n_qubits=self.n_qubits, n_layers=self.n_layers)
        history = fit_hybrid_classifier(
            self.model,
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size or 256,
            seed=seed,
        )
        counts = self.model.parameter_count()
        self.info = {
            "loss_history": history,
            "parameters": counts["quantum_parameters"] + counts["classical_parameters"],
            "quantum_parameters": counts["quantum_parameters"],
        }
        return self.info


class SklearnAdapter:
    def __init__(self, name: str, factory, **kwargs) -> None:
        self.name = name
        self.factory = factory
        self.model = None

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
        self.model = self.factory(random_state=seed)
        self.model.fit(x, y)
        return {}

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)

    def parameter_count(self) -> int:
        coef = getattr(self.model, "coefs_", None)
        if coef is None:
            return 0
        weights = sum(w.size for w in coef)
        biases = sum(b.size for b in getattr(self.model, "intercepts_", []))
        return int(weights + biases)


def make_adapter(spec: str, **kwargs) -> ModelAdapter:
    """Build a named adapter: torch_dense, torch_dense_matched, sklearn_mlp, complex:<preset>, hybrid_pqc."""
    if spec != "hybrid_pqc":
        kwargs.pop("n_qubits", None)
        kwargs.pop("n_layers", None)
    if spec == "torch_dense":
        return TorchModelAdapter(
            "torch_dense",
            lambda in_features: TorchDenseClassifier(in_features=in_features),
            **kwargs,
        )
    if spec == "torch_dense_matched":
        return TorchModelAdapter(
            "torch_dense_matched",
            lambda in_features: TorchDenseClassifier(in_features=in_features, hidden_sizes=(46, 46)),
            **kwargs,
        )
    if spec == "sklearn_mlp":
        from sklearn.neural_network import MLPClassifier

        return SklearnAdapter(
            "sklearn_mlp",
            lambda random_state: MLPClassifier(
                hidden_layer_sizes=(46, 46), max_iter=400, random_state=random_state
            ),
        )
    if spec == "hybrid_pqc":
        return HybridQuantumAdapter(**kwargs)
    if spec.startswith("complex:"):
        from complex_thinking.experiment import MODEL_PRESETS
        from complex_thinking.models import ComplexMLP

        preset = spec.split(":", 1)[1]

        def factory(in_features: int, _preset=preset) -> ComplexMLP:
            options = dict(MODEL_PRESETS[_preset])
            options.pop("kind")
            options.pop("param_match", None)
            return ComplexMLP(in_features=in_features, **options)

        return ComplexTorchAdapter(spec, factory, **kwargs)
    raise ValueError(f"Unknown adapter spec: {spec}")


ADAPTER_SPECS = [
    "torch_dense",
    "torch_dense_matched",
    "sklearn_mlp",
    "hybrid_pqc",
    "complex:complex",
    "complex:complex_phase",
    "complex:complex_no_phase",
    "complex:complex_input_magnitude",
]
