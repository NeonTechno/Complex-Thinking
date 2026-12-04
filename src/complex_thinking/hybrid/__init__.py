"""Hybrid quantum-classical machine learning (classical simulation)."""

from complex_thinking.hybrid.pqc import (
    HybridQuantumClassifier,
    fit_hybrid_classifier,
    pqc_expectations,
    pqc_parameter_shift,
)

__all__ = [
    "HybridQuantumClassifier",
    "fit_hybrid_classifier",
    "pqc_expectations",
    "pqc_parameter_shift",
]
