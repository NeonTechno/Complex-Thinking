# PyTorch guide

PyTorch is the core numerical backend of Complex-Thinking: the complex-valued
research stack (`models.py`) and the classical model zoo are both written
against `torch`. Tested version: **2.15.0** (CPU build); complex tensors have
been supported since 1.5.

## What is integrated

| Component | Location | Notes |
|---|---|---|
| Complex linear/MLP layers | `models.py` | real-parameter split representation, polar option |
| Real MLP | `models.py` (`RealMLP`) | baseline family |
| Dense / CNN / LSTM / GRU zoo | `classical_ml/torch_models.py` | shared `fit_torch_model` with history + timing |
| Hybrid PQC classifier | `hybrid/pqc.py` | quantum front-end, torch autograd via parameter-shift |
| Unified adapters | `classical_ml/unified.py` | `TorchModelAdapter`, `ComplexTorchAdapter`, `HybridQuantumAdapter` |
| Scaling benchmark | `benchmarks/runner.py` | wall-clock + tracemalloc peak memory |

## Complex tensors in one minute

```python
import torch
z = torch.complex(torch.randn(4, 2), torch.randn(4, 2))  # real + imag
z.abs(), z.angle(), z.conj()                             # magnitude, phase, conjugate
(z @ z.conj().mT).real                                   # Gram matrix is real
```

Gradients flow through complex operations; PyTorch uses the convention that
optimisers update one complex parameter as a single unit. Our complex layers
instead store real `real`/`imag` tensors so that weight decay and Adam
statistics stay real-valued — an explicit design choice, documented in
[COMPLEX_COMPUTING.md](COMPLEX_COMPUTING.md).

## Training pipeline

`fit_torch_model(model, x, y, epochs, learning_rate, weight_decay, batch_size, seed)`
seeds `torch.manual_seed`, runs full-batch or mini-batch Adam with
cross-entropy, and returns loss history, wall-clock time and parameter
count. Adapters call it after re-seeding, so identical seeds give identical
results (enforced by `test_run_benchmark_reproducible_for_fixed_seed`).

## Minimal example

```python
from complex_thinking.classical_ml.torch_models import (
    TorchDenseClassifier, fit_torch_model, predict_logits,
)
import torch

model = TorchDenseClassifier(in_features=2)
history = fit_torch_model(model, torch.randn(200, 2), torch.randint(0, 2, (200,)), epochs=50, seed=0)
logits = predict_logits(model, torch.randn(10, 2))
```

## Gradient analysis

`torch.autograd.grad` works on the hybrid model end-to-end: the PQC's
backward pass is implemented as an exact parameter-shift rule (see
[QUANTUM_MACHINE_LEARNING.md](QUANTUM_MACHINE_LEARNING.md)), verified
against finite differences to 1e-5 in `tests/test_hybrid.py`.

## Links

- Documentation: https://pytorch.org/docs/
- Repository: https://github.com/pytorch/pytorch
- License: BSD-3-Clause. No redistribution of PyTorch code occurs in this
  repository; we only import it.
