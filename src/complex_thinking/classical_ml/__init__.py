"""Classical and complex ML models in PyTorch, Keras and scikit-learn with a unified interface."""

from complex_thinking.classical_ml.torch_models import (
    CNNClassifier,
    SequenceClassifier,
    TorchDenseClassifier,
    count_torch_parameters,
    fit_torch_model,
)
from complex_thinking.classical_ml.unified import ModelAdapter, make_adapter

__all__ = [
    "CNNClassifier",
    "ModelAdapter",
    "SequenceClassifier",
    "TorchDenseClassifier",
    "count_torch_parameters",
    "fit_torch_model",
    "make_adapter",
]
