"""Experiment H4 - real-world signal validation on the UCR GunPoint dataset.

GunPoint: one human actor's wrist movements; binary classification of
"draw a gun" versus "point at a target" from the actor's waist-level
centroid motion. 50 training series / 150 test series, length 150.
Source: UCR Time Series Archive (Dau et al., 2019, arXiv:1909.09951),
https://timeseriesclassification.com/, distributed for research use.
Local copy obtained from the public GitHub mirror
github.com/ubaidur404786/edge32_gunpoint (data/GunPoint/*.tsv); the loader
verifies file structure rather than trusting the mirror blindly.

The complex representation is the short-time Fourier transform (STFT): each
time-frequency cell is a complex coefficient carrying local amplitude
(magnitude) and local phase alignment. This is a mathematically justified
complexification, not an arbitrary phase transform. Representations compared
at matched training budget:

  raw_real        raw series (150 features), RealMLP
  raw_real_matched parameter-matched RealMLP on raw series
  stft_mag        |STFT| flattened, RealMLP
  stft_mag_matched parameter-matched RealMLP on |STFT|
  stft_complex    (Re, Im) interleaved STFT, ComplexMLP (natural pairing)
  stft_polar      ComplexMLP with polar_cossin readout (phase-and-magnitude)
  stft_phase_only ComplexMLP with phase-only readout
  stft_mag_only   ComplexMLP with zero-phase input (magnitude-only)
  stft_real_polar RealMLP on explicit (log r, cos theta, sin theta) STFT features
  stft_learned    trainable linear projection then complex formation

Each series is z-normalised with training-set statistics only (no leakage).
Class balance and the canonical train/test split are preserved.
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from complex_thinking.analysis import aggregate
from complex_thinking.experiment import (
    MODEL_PRESETS,
    RunConfig,
    build_model,
    set_seed,
    train_model,
)
from complex_thinking.metrics import classification_metrics
from complex_thinking.models import count_parameters
from complex_thinking.runs import environment_metadata, prepare_output_dir, save_json
from complex_thinking.signals import (
    DEFAULT_STFT_HOP,
    DEFAULT_STFT_NPERSEG,
    load_ucr_tsv,
    normalize_train_test,
    stft_complex,
    stft_to_flat_complex,
    stft_to_flat_magnitude,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "ucr" / "GunPoint"

REPRESENTATION_MODELS = {
    "raw_real": ("raw", "real"),
    "raw_real_matched": ("raw", "real_matched"),
    "stft_mag": ("magnitude", "real"),
    "stft_mag_matched": ("magnitude", "real_matched"),
    "stft_complex": ("complex", "complex"),
    "stft_polar": ("complex", "complex_phase"),
    "stft_phase_only": ("complex", "complex_phase_only"),
    "stft_mag_only": ("complex", "complex_input_zero_phase"),
    "stft_real_polar": ("complex", "real_polar"),
    "stft_learned": ("complex", "complex_learned_pairing"),
}


def load_gunpoint() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train, y_train = load_ucr_tsv(DATA_DIR / "GunPoint_TRAIN.tsv")
    x_test, y_test = load_ucr_tsv(DATA_DIR / "GunPoint_TEST.tsv")
    if x_train.shape[0] != 50 or x_test.shape[0] != 150:
        raise ValueError(
            f"Unexpected GunPoint split sizes: {x_train.shape[0]} train / {x_test.shape[0]} test."
        )
    return normalize_train_test(x_train, x_test) + (y_train, y_test)


def representation_inputs(
    x_train: np.ndarray, x_test: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    zxx_train = stft_complex(x_train)
    zxx_test = stft_complex(x_test)
    return {
        "raw": (x_train.astype(np.float32), x_test.astype(np.float32)),
        "magnitude": (stft_to_flat_magnitude(zxx_train), stft_to_flat_magnitude(zxx_test)),
        "complex": (stft_to_flat_complex(zxx_train), stft_to_flat_complex(zxx_test)),
    }


def run_job(payload: dict) -> list[dict]:
    torch.set_num_threads(1)
    seed = payload["seed"]
    config = RunConfig(
        epochs=payload["epochs"],
        width=payload["width"],
        depth=payload["depth"],
        learning_rate=payload["learning_rate"],
        train_noise=0.0,
        test_noise=0.0,
    )
    x_train, x_test, y_train, y_test = load_gunpoint()
    representations = representation_inputs(x_train, x_test)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    rows = []
    for rep_name, (rep, model_name) in REPRESENTATION_MODELS.items():
        x_rep_train, x_rep_test = representations[rep]
        x_train_t = torch.tensor(x_rep_train, dtype=torch.float32)
        x_test_t = torch.tensor(x_rep_test, dtype=torch.float32)
        set_seed(seed)
        model = build_model(model_name, config, in_features=x_train_t.shape[1])
        parameter_count = count_parameters(model)
        if x_train_t.shape[1] % 2 != 0 and model_name not in ("real", "real_matched"):
            raise ValueError(f"Odd feature count for {model_name}")
        training_seconds = train_model(
            model,
            x_train_t,
            y_train_t,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
        )
        model.eval()
        with torch.no_grad():
            logits = model(x_test_t)
            metrics = classification_metrics(logits, y_test_t)
        rows.append(
            {
                "model": rep_name,
                "seed": seed,
                "parameters": parameter_count,
                "training_seconds": round(training_seconds, 4),
                **metrics,
            }
        )
    return rows


def run_h4(args: argparse.Namespace) -> Path:
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    output = prepare_output_dir(REPO_ROOT / "results" / "runs", args.run_id)
    save_json(
        output / "config.json",
        {
            "experiment": "H4_real_world_signals",
            "dataset": "GunPoint (UCR Time Series Archive)",
            "source": "https://timeseriesclassification.com/ ; mirror github.com/ubaidur404786/edge32_gunpoint",
            "licence": "UCR archive: free for research use; cite Dau et al. 2019 (arXiv:1909.09951)",
            "representation_models": {k: list(v) for k, v in REPRESENTATION_MODELS.items()},
            "stft": {"nperseg": DEFAULT_STFT_NPERSEG, "hop": DEFAULT_STFT_HOP},
            "seeds": seeds,
            "epochs": args.epochs,
            "width": args.width,
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "environment": environment_metadata(),
        },
    )
    jobs = [{"seed": seed, "epochs": args.epochs, "width": args.width,
             "depth": args.depth, "learning_rate": args.learning_rate} for seed in seeds]
    fieldnames = [
        "model",
        "seed",
        "parameters",
        "training_seconds",
        "accuracy",
        "nll",
        "ece",
        "brier",
        "aurc",
        "sel_acc_80",
        "mean_confidence",
        "mean_entropy",
    ]
    started = time.perf_counter()
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        completed = 0
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for rows in pool.map(run_job, jobs):
                    writer.writerows(rows)
                    completed += 1
                    print(f"[H4] job {completed}/{len(jobs)} done ({time.perf_counter() - started:.0f}s)", flush=True)
        else:
            for job in jobs:
                writer.writerows(run_job(job))
                completed += 1
                print(f"[H4] job {completed}/{len(jobs)} done", flush=True)

    with (output / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    summaries = aggregate(rows, group_keys=["model"], metrics=["accuracy", "nll", "ece", "brier"])
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        if summaries:
            csv_writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
            csv_writer.writeheader()
            csv_writer.writerows(summaries)
    print(f"[H4] results written to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_h4(args)


if __name__ == "__main__":
    sys.exit(main())
