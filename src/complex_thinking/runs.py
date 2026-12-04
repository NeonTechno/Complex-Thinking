"""Run registry: unique run identifiers, output directories and metadata."""

import json
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path


def make_run_id(prefix: str = "run") -> str:
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    token = uuid.uuid4().hex[:6]
    return f"{prefix}-{timestamp}-{token}"


def prepare_output_dir(base: Path, run_id: str | None = None) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        run_id = make_run_id()
    output = base / run_id
    if output.exists():
        raise FileExistsError(
            f"Run directory {output} already exists. Previous results are never overwritten."
        )
    output.mkdir(parents=True)
    return output


def git_commit(repo_path: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=str(repo_path) if repo_path else None,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def environment_metadata() -> dict:
    import numpy
    import sklearn
    import torch

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cuda_available": torch.cuda.is_available(),
        "git_commit": git_commit(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
