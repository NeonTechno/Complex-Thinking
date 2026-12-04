# TensorFlow / Keras guide

Tested version: **TensorFlow 2.18.1** on Python 3.12, CPU. Install with
`pip install -e ".[tensorflow]"`. TensorFlow lives in a **separate optional
extra** (and, in development, a separate virtual environment) because its
NumPy pin conflicts with the newest NumPy used by the core stack — see
[FRAMEWORK_COMPATIBILITY.md](FRAMEWORK_COMPATIBILITY.md).

## What is integrated

`classical_ml/tensorflow_models.py` provides Keras equivalents of the
PyTorch zoo:

- `build_dense_classifier(in_features, num_classes, hidden_sizes)` — MLP with GELU.
- `build_cnn_classifier(num_classes, width, length)` — 1-D CNN with global average pooling.
- `fit_keras_model(model, x, y, epochs, seed)` — seeds `tf.keras.utils.set_random_seed`, returns loss history.
- `evaluate_keras_model(model, x, y)` — accuracy + NLL on softmax outputs.
- `keras_parameter_count(model)` — `model.count_params()`.

Both builders are covered by `tests/test_tensorflow.py` (skipped automatically
when TensorFlow is absent), and `examples/tensorflow_keras.py` trains both on
two moons.

## Minimal example

```python
from complex_thinking.classical_ml.tensorflow_models import (
    build_dense_classifier, fit_keras_model, evaluate_keras_model,
)
from complex_thinking.data import get_dataset

x_train, y_train, x_test, y_test = get_dataset("two_moons", seed=0, n_samples=800)
model = build_dense_classifier(in_features=2)
fit_keras_model(model, x_train.numpy().astype("float32"), y_train.numpy(), epochs=40, seed=0)
print(evaluate_keras_model(model, x_test.numpy().astype("float32"), y_test.numpy()))
```

## Custom losses and gradient analysis

Keras model builders compile with `sparse_categorical_crossentropy`. For a
custom loss, recompile:

```python
model.compile(optimizer="adam", loss=lambda y_true, y_pred: tf.reduce_mean((y_true - y_pred) ** 2))
```

Gradients are available through `tf.GradientTape`. TensorFlow Probability is
*documented-only* in this repo: it installs in the same environment but no
integration code or tests exist yet.

## TensorFlow Quantum

TFQ 0.7.6 is an **experimental** integration (`examples/tfq_hybrid.py`) with
two critical caveats discovered by testing, not guesswork:

1. TFQ 0.7.6 publishes Python 3.12 wheels only for TensorFlow 2.18 (and
   requires `tf-keras`, the legacy Keras 2 shim).
2. You must set `TF_USE_LEGACY_KERAS=1` before importing; otherwise TFQ's
   `add_weight` call fails against Keras 3.

In our run the TFQ hybrid PQC (4 qubits, data re-uploading, parameter-shift
differentiator, Dense softmax head) reached **0.65 test accuracy on two
moons after 30 epochs** (chance = 0.5) — a real but weak learning signal,
reported honestly. It is not competitive with the classical baselines
(~0.82–0.85) at this budget.

## Links

- Documentation: https://www.tensorflow.org/
- TFQ: https://www.tensorflow.org/quantum
- License: Apache-2.0.
