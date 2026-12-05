"""Shared design elements of Experiment F (phase geometry).

Constants and helpers used by both the experiment driver
(``experiments/run_phase_geometry.py``) and the test suite, kept in the
package so tests do not depend on the ``experiments/`` directory being
importable.
"""

import torch

from complex_thinking.transforms import rotate

ROTATION_GRID = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0]
MIXED_TRAIN_ANGLES = [0.0, 30.0, 90.0, 150.0, 210.0, 270.0, 330.0]
MIXED_HELDOUT_ANGLES = [60.0, 120.0, 180.0, 240.0, 300.0]
SCALE_GRID = [0.5, 0.75, 1.25, 1.5, 2.0]


def make_mixed_orientation_train(
    x_train: torch.Tensor, y_train: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign each training point one rotation angle from MIXED_TRAIN_ANGLES.

    The mixed-orientation training set has exactly the same size as the
    original one, so the training budget is unchanged. Held-out angles in
    MIXED_HELDOUT_ANGLES never appear in training.
    """
    generator = torch.Generator().manual_seed(seed + 20_000)
    choices = torch.tensor(MIXED_TRAIN_ANGLES)
    indices = torch.randint(0, len(choices), (x_train.shape[0],), generator=generator)
    rotated_parts = []
    labels_parts = []
    for index, degrees in enumerate(choices.tolist()):
        mask = indices == index
        if mask.any():
            rotated_parts.append(rotate(x_train[mask], degrees))
            labels_parts.append(y_train[mask])
    x_mixed = torch.cat(rotated_parts, dim=0)
    y_mixed = torch.cat(labels_parts, dim=0)
    permutation = torch.randperm(x_mixed.shape[0], generator=generator)
    return x_mixed[permutation], y_mixed[permutation]
