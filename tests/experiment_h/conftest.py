"""Path bootstrap for the Experiment H tests.

The Experiment H reproducibility tests import driver modules from
``experiments/experiment_h``, which lives outside the installed
``complex_thinking`` package. When pytest is invoked as ``pytest -q``
(the CI invocation) the repository root is not added to ``sys.path``
(unlike ``python -m pytest``), so the import would fail at collection.
This conftest inserts the repository root explicitly.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
