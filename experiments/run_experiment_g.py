"""Experiment G - Complex Cognitive Dynamics (CCD).

Driver for the belief-representation, contradiction, counterfactual-imagination
and belief-revision experiments. See docs/EXPERIMENT_G.md for the protocol and
results/experiment_g/RESEARCH_REPORT.md for the analysis.

Subcommands:
  smoke      tiny sanity run (1 seed, 3 epochs, 300 samples)
  pilot      3 seeds, all datasets, core models
  main       full 20-seed run, all datasets, core models
  ablations  ablation models on all datasets
  advanced   phase trajectories, memory persistence, geometry, generalisation
  symbolic   belief-engine-only reference rows (no learning)

Every trained row is paired by seed: a given (dataset, seed) generates one
dataset instance shared by all models. Raw rows are written to
results/experiment_g/<run-id>/metrics.csv; existing runs are never overwritten.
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
from torch import nn

from complex_thinking.cognitive.belief import BeliefEngine
from complex_thinking.cognitive.ccd_model import build_ccd_model
from complex_thinking.cognitive.contradiction import (
    conflict_resolution_accuracy,
    contradiction_detection_metrics,
)
from complex_thinking.cognitive.evidence import get_evidence_dataset
from complex_thinking.cognitive.imagination import ImaginationHead, imagination_metrics
from complex_thinking.cognitive.revision import revision_metrics
from complex_thinking.models import count_parameters
from complex_thinking.runs import environment_metadata, make_run_id, prepare_output_dir, save_json

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "experiments" / "experiment_g" / "config.yaml"

DEFAULT_CONFIG = {
    "seeds": list(range(20)),
    "n_samples": 1500,
    "epochs": 300,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "hidden": 32,
    "belief_decay": 0.85,
    "belief_threshold": 1.0,
    "imagination_k": 2,
    "jobs": 5,
    "datasets": {
        "conflict": {"task": "final", "seq_len": 12},
        "temporal": {"task": "seq", "seq_len": 24},
        "counterfactual": {"task": "explanation", "seq_len": 12, "n_explanations": 4},
        "misleading": {"task": "seq", "seq_len": 20},
        "multistep": {"task": "final", "seq_len": 24},
    },
    "core_models": [
        "symbolic_belief_only", "real_mlp", "real_rnn", "real_rnn_matched",
        "real_gru", "real_gru_matched",
        "complex_rnn", "complex_rnn_phase", "complex_belief_rnn", "real_belief_rnn",
        "hybrid_ns", "hybrid_ns_matched", "ccd", "imag_real", "imag_complex",
        "attn_real", "attn_phase",
    ],
    "ablation_models": [
        "ccd", "ccd_no_phase", "ccd_no_magnitude", "ccd_no_belief",
        "ccd_no_contradiction", "ccd_no_imagination", "ccd_no_revision",
        "ccd_no_recurrence", "ccd_random_phase", "ccd_shuffled_provenance",
    ],
    "comparison_pairs": [
        ["complex_rnn", "real_rnn_matched"],
        ["complex_rnn", "real_gru_matched"],
        ["complex_rnn_phase", "real_gru_matched"],
        ["complex_rnn_phase", "real_rnn_matched"],
        ["ccd", "hybrid_ns_matched"],
        ["ccd", "real_rnn_matched"],
        ["complex_belief_rnn", "real_belief_rnn"],
        ["hybrid_ns_matched", "real_rnn_matched"],
        ["imag_complex", "imag_real"],
        ["attn_phase", "attn_real"],
    ],
}


def load_config() -> dict:
    try:
        import yaml

        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        merged = dict(DEFAULT_CONFIG)
        merged.update({k: v for k, v in loaded.items() if v is not None})
        return merged
    except ImportError:
        print(
            "PyYAML not installed; using built-in defaults identical to "
            "experiments/experiment_g/config.yaml",
            file=sys.stderr,
        )
        return dict(DEFAULT_CONFIG)


def _worker_init() -> None:
    torch.set_num_threads(1)


def _dataset_task(config: dict, dataset: str) -> str:
    return config["datasets"][dataset]["task"]


def train_and_eval(job: dict) -> list[dict]:
    """Train one (model, dataset, seed) and return evaluation rows."""
    torch.set_num_threads(1)
    name = job["model"]
    dataset = job["dataset"]
    seed = job["seed"]
    config = job["config"]
    task = config["datasets"][dataset]["task"]
    seq_len = config["datasets"][dataset]["seq_len"]
    n_explanations = config["datasets"][dataset].get("n_explanations", 1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    train, val, test = get_evidence_dataset(dataset, config["n_samples"], seed)

    if name == "symbolic_belief_only":
        return _symbolic_rows(name, dataset, seed, test, task, config)

    model = build_ccd_model(
        name,
        train.features.shape[-1],
        seq_len,
        n_explanations=n_explanations,
        force_imagination=(task == "explanation"),
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    loss_fn = nn.CrossEntropyLoss()

    def batch_loss(split):
        output = model(split.features)
        if task == "final":
            return loss_fn(output["final_logits"], split.final_state)
        if task == "seq":
            return loss_fn(output["step_logits"].reshape(-1, 4), split.step_state.reshape(-1))
        return loss_fn(output["imagination_logits"], split.explanation)

    max_epochs = config["epochs"]
    check_every = 10
    patience_checks = 3
    start = time.perf_counter()
    best_val = float("inf")
    best_state = None
    checks_without_improvement = 0
    epochs_used = 0
    model.train()
    for epoch in range(max_epochs):
        loss = batch_loss(train)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        epochs_used = epoch + 1
        if (epoch + 1) % check_every == 0 or epoch == max_epochs - 1:
            model.eval()
            with torch.no_grad():
                val_loss = batch_loss(val).item()
            model.train()
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                checks_without_improvement = 0
            else:
                checks_without_improvement += 1
                if checks_without_improvement >= patience_checks:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    training_seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        output = model(test.features)
    rows = _eval_rows(
        name, dataset, seed, task, config, test, output,
        count_parameters(model), training_seconds,
    )
    for row in rows:
        row["epochs_used"] = epochs_used
        row["best_val_loss"] = best_val
        row["learning_rate"] = config["learning_rate"]
    return rows


def _base_row(name, dataset, seed, task, params=None, training_seconds=None):
    return {
        "model": name,
        "dataset": dataset,
        "seed": seed,
        "task": task,
        "parameters": params if params is not None else 0,
        "training_seconds": training_seconds if training_seconds is not None else 0.0,
    }


def _eval_rows(name, dataset, seed, task, config, test, output, params, training_seconds):
    row = _base_row(name, dataset, seed, task, params, training_seconds)
    if task == "final":
        logits = output["final_logits"]
        probabilities = torch.softmax(logits, dim=-1)
        confidence, predictions = probabilities.max(dim=-1)
        nll = nn.functional.cross_entropy(logits, test.final_state).item()
        row.update(
            {
                "accuracy": predictions.eq(test.final_state).float().mean().item(),
                "nll": nll,
                "ece": _ece(probabilities, test.final_state),
                "brier": _brier(probabilities, test.final_state),
                "mean_confidence": confidence.mean().item(),
                **contradiction_detection_metrics(predictions, test.final_state),
            }
        )
        return [row]
    if task == "seq":
        step_predictions = output["step_logits"].argmax(-1)
        revision = revision_metrics(step_predictions, test.step_state, test.switch_times)
        detection = contradiction_detection_metrics(step_predictions, test.step_state)
        row.update(
            {
                "step_accuracy": revision["revision_accuracy"],
                "final_accuracy": revision["final_accuracy"],
                "pre_switch_accuracy": revision["pre_switch_accuracy"],
                "mean_adaptation_latency": revision["mean_adaptation_latency"],
                "unnecessary_change_rate": revision["unnecessary_change_rate"],
                "conflict_resolution_accuracy": conflict_resolution_accuracy(
                    step_predictions, test.step_state, test.switch_times
                ),
                **detection,
            }
        )
        return [row]
    logits = output["imagination_logits"]
    sampled = ImaginationHead.sample_hypotheses(logits, config["imagination_k"])
    row.update(
        {
            **imagination_metrics(sampled, test.explanation, test.consistency, logits),
        }
    )
    return [row]


def _symbolic_rows(name, dataset, seed, test, task, config):
    engine = BeliefEngine(decay=config["belief_decay"], threshold=config["belief_threshold"])
    with torch.no_grad():
        belief = engine(test.features)
    row = _base_row(name, dataset, seed, task, params=0, training_seconds=0.0)
    if task == "final":
        state = belief["state"][:, -1]
        row.update(
            {
                "accuracy": state.eq(test.final_state).float().mean().item(),
                **contradiction_detection_metrics(state, test.final_state),
            }
        )
        return [row]
    if task == "seq":
        state = belief["state"]
        revision = revision_metrics(state, test.step_state, test.switch_times)
        row.update(
            {
                "step_accuracy": revision["revision_accuracy"],
                "final_accuracy": revision["final_accuracy"],
                "pre_switch_accuracy": revision["pre_switch_accuracy"],
                "mean_adaptation_latency": revision["mean_adaptation_latency"],
                "unnecessary_change_rate": revision["unnecessary_change_rate"],
                "conflict_resolution_accuracy": conflict_resolution_accuracy(
                    state, test.step_state, test.switch_times
                ),
                **contradiction_detection_metrics(state, test.step_state),
            }
        )
        return [row]
    return []


def _ece(probabilities: torch.Tensor, targets: torch.Tensor, bins: int = 10) -> float:
    confidence, predictions = probabilities.max(dim=-1)
    accuracy = predictions.eq(targets).float()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower in edges[:-1]:
        upper = lower + 1.0 / bins
        mask = (confidence > lower) & (confidence <= upper) if lower > 0 else (confidence <= upper)
        if mask.any():
            ece += mask.float().mean().item() * abs(
                accuracy[mask].mean().item() - confidence[mask].mean().item()
            )
    return ece


def _brier(probabilities: torch.Tensor, targets: torch.Tensor) -> float:
    one_hot = nn.functional.one_hot(targets, num_classes=probabilities.shape[1]).float()
    return ((probabilities - one_hot) ** 2).sum(dim=-1).mean().item()


def run_jobs(jobs: list[dict], jobs_count: int) -> list[dict]:
    if jobs_count <= 1:
        return [row for job in jobs for row in train_and_eval(job)]
    with ProcessPoolExecutor(max_workers=jobs_count, initializer=_worker_init) as pool:
        results = list(pool.map(train_and_eval, jobs))
    return [row for rows in results for row in rows]


def write_metrics(path: Path, rows: list[dict]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def execute(command: str, config: dict, seeds_override=None, models_override=None,
            epochs_override=None, n_override=None, jobs_override=None,
            lr_selection: dict | None = None) -> Path:
    seeds = seeds_override if seeds_override is not None else config["seeds"]
    models = models_override if models_override is not None else config["core_models"]
    epochs = epochs_override if epochs_override is not None else config["epochs"]
    n_samples = n_override if n_override is not None else config["n_samples"]
    jobs_count = jobs_override if jobs_override is not None else config["jobs"]
    if command == "smoke":
        seeds, epochs, n_samples = [0], 3, 300

    run_dir = prepare_output_dir(REPO_ROOT / "results" / "experiment_g", make_run_id(f"expG-{command}"))
    jobs = []
    for seed in seeds:
        for dataset in config["datasets"]:
            for model in models:
                job_config = {**config, "epochs": epochs, "n_samples": n_samples}
                if lr_selection:
                    key = f"{model}|{dataset}"
                    if key in lr_selection:
                        job_config["learning_rate"] = lr_selection[key]
                jobs.append(
                    {"model": model, "dataset": dataset, "seed": seed, "config": job_config}
                )
    started = time.perf_counter()
    rows = run_jobs(jobs, jobs_count)
    write_metrics(run_dir / "metrics.csv", rows)
    save_json(
        run_dir / "config.json",
        {
            "command": command,
            "seeds": seeds,
            "models": models,
            "epochs": epochs,
            "n_samples": n_samples,
            "datasets": config["datasets"],
            "belief_decay": config["belief_decay"],
            "belief_threshold": config["belief_threshold"],
            "imagination_k": config["imagination_k"],
            "learning_rate_selection": lr_selection,
        },
    )
    save_json(run_dir / "environment.json", environment_metadata())
    elapsed = time.perf_counter() - started
    save_json(
        run_dir / "summary.json",
        {"n_rows": len(rows), "wall_seconds": elapsed, "jobs": jobs_count},
    )
    print(f"{command}: {len(rows)} rows in {elapsed:.1f}s -> {run_dir}")
    return run_dir


def advanced_phase_trajectories(config: dict, run_dir: Path) -> None:
    """7.1: record complex latent trajectories around evidence transitions."""
    from complex_thinking.cognitive.evidence import get_evidence_dataset as ged

    trajectories = {}
    for dataset in ("misleading", "temporal"):
        torch.manual_seed(0)
        np.random.seed(0)
        train, _val, test = ged(dataset, 600, 0)
        model = build_ccd_model("complex_rnn_phase", test.features.shape[-1],
                                config["datasets"][dataset]["seq_len"])
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(config["epochs"]):
            output = model(train.features)
            loss = loss_fn(output["step_logits"].reshape(-1, 4), train.step_state.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            output = model(test.features)
        latent = output["latent_complex"]
        phase = torch.angle(latent)
        magnitude = torch.abs(latent)
        switch = test.switch_times
        window = 6
        phase_around, magnitude_around = [], []
        for i in range(test.features.shape[0]):
            s = int(switch[i])
            if s - window < 0 or s + window > phase.shape[1]:
                continue
            phase_around.append(
                torch.cos(phase[i, s - window : s + window]).mean(dim=1)
            )
            magnitude_around.append(magnitude[i, s - window : s + window].mean(dim=1))
        trajectories[dataset] = {
            "mean_cos_phase_around_switch": torch.stack(phase_around).mean(dim=0).tolist(),
            "mean_magnitude_around_switch": torch.stack(magnitude_around).mean(dim=0).tolist(),
            "n_sequences": len(phase_around),
            "window_half": window,
        }
    save_json(run_dir / "phase_trajectories.json", trajectories)


def advanced_memory_persistence(config: dict, run_dir: Path) -> None:
    """7.2: accuracy as a function of the distance between key and decision evidence."""
    from complex_thinking.cognitive.evidence import _select, generate_multistep

    models = ["real_mlp", "real_rnn", "real_rnn_matched", "complex_rnn_phase", "attn_real", "attn_phase"]
    seq_len = 24
    key_steps = [0, 2, 5, 10, 15, 20]
    rows = []
    for seed in [0, 1, 2]:
        for key_step in key_steps:
            batch = generate_multistep(600, seq_len=seq_len, seed=100 + seed, key_step=key_step)
            permutation = torch.randperm(600)
            train_idx = permutation[:420]
            test_idx = permutation[420:]
            train_b, test_b = _select(batch, train_idx.numpy()), _select(batch, test_idx.numpy())
            for model_name in models:
                torch.manual_seed(seed)
                model = build_ccd_model(model_name, batch.features.shape[-1], seq_len)
                optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
                loss_fn = nn.CrossEntropyLoss()
                model.train()
                for _ in range(config["epochs"]):
                    output = model(train_b.features)
                    loss = loss_fn(output["final_logits"], train_b.final_state)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    output = model(test_b.features)
                predictions = output["final_logits"].argmax(-1)
                rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "key_step": key_step,
                        "distance": seq_len - 1 - key_step,
                        "accuracy": predictions.eq(test_b.final_state).float().mean().item(),
                    }
                )
    write_metrics(run_dir / "memory_persistence.csv", rows)


def advanced_geometry(config: dict, run_dir: Path) -> None:
    """7.4: do phase distances correlate with hypothesis opposition/similarity?"""
    results = {}
    for dataset, group_field in (("conflict", "state"), ("counterfactual", "explanation")):
        torch.manual_seed(0)
        np.random.seed(0)
        seq_len = config["datasets"][dataset]["seq_len"]
        n_expl = config["datasets"][dataset].get("n_explanations", 1)
        train, _val, test = get_evidence_dataset(dataset, 800, 0)
        model = build_ccd_model(
            "complex_rnn_phase",
            test.features.shape[-1],
            seq_len,
            n_expl,
            force_imagination=dataset == "counterfactual",
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        loss_fn = nn.CrossEntropyLoss()
        model.train()
        for _ in range(config["epochs"]):
            output = model(train.features)
            loss = (
                loss_fn(output["final_logits"], train.final_state)
                if dataset == "conflict"
                else loss_fn(output["imagination_logits"], train.explanation)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            output = model(test.features)
        latent = output["latent_complex"][:, -1]
        phase = torch.angle(latent)
        magnitude = torch.abs(latent).mean(dim=-1)
        groups = (
            test.final_state if dataset == "conflict" else test.explanation
        )
        group_matrix = groups.unsqueeze(0) == groups.unsqueeze(1)
        n = phase.shape[0]
        cos_phase = torch.cos(phase.unsqueeze(0) - phase.unsqueeze(1)).mean(dim=-1)
        upper = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        same = group_matrix[upper]
        magnitude_gap = (magnitude.unsqueeze(0) - magnitude.unsqueeze(1)).abs()
        results[dataset] = {
            "mean_cos_phase_same_group": float(cos_phase[upper][same].mean()),
            "mean_cos_phase_diff_group": float(cos_phase[upper][~same].mean()),
            "mean_phase_distance_same_group": float(
                torch.acos(cos_phase[upper][same].clamp(-1, 1)).mean()
            ),
            "mean_phase_distance_diff_group": float(
                torch.acos(cos_phase[upper][~same].clamp(-1, 1)).mean()
            ),
            "mean_magnitude_gap_same_group": float(magnitude_gap[upper][same].mean()),
            "mean_magnitude_gap_diff_group": float(magnitude_gap[upper][~same].mean()),
            "n_pairs_same": int(same.sum()),
            "n_pairs_diff": int((~same).sum()),
        }
        generator = torch.Generator().manual_seed(0)
        observed = (
            results[dataset]["mean_phase_distance_diff_group"]
            - results[dataset]["mean_phase_distance_same_group"]
        )
        null = []
        for _ in range(200):
            permutation = torch.randperm(n, generator=generator)
            permuted = groups[permutation]
            permuted_matrix = permuted.unsqueeze(0) == permuted.unsqueeze(1)
            same_p = permuted_matrix[upper]
            if same_p.any() and (~same_p).any():
                null.append(
                    float(torch.acos(cos_phase[upper][~same_p].clamp(-1, 1)).mean())
                    - float(torch.acos(cos_phase[upper][same_p].clamp(-1, 1)).mean())
                )
        null = torch.tensor(null)
        results[dataset]["permutation_p_value"] = float(
            ( (null >= observed).sum() + 1 ) / (len(null) + 1)
        )
    save_json(run_dir / "geometry.json", results)


def advanced_generalisation(config: dict, run_dir: Path) -> None:
    """7.5: train on one evidence regime, test on held-out regimes."""
    from complex_thinking.cognitive.evidence import _select, generate_conflict

    models = ["real_rnn_matched", "complex_rnn_phase", "hybrid_ns_matched", "ccd"]
    regimes = [
        {"name": "seen_reliable", "reliability_levels": (0.9,), "eval_levels": (0.9,)},
        {"name": "heldout_mixed", "reliability_levels": (0.9,), "eval_levels": (0.9, 0.25)},
        {"name": "heldout_unreliable", "reliability_levels": (0.9,), "eval_levels": (0.25,)},
        {"name": "heldout_noisy", "reliability_levels": (0.9,), "eval_levels": (0.9,), "eval_noise": 0.2},
    ]
    rows = []
    for seed in [0, 1, 2]:
        for model_name in models:
            torch.manual_seed(seed)
            train_batch = generate_conflict(1000, seq_len=12, seed=200 + seed,
                                            reliability_levels=(0.9,))
            permutation = torch.randperm(1000)
            train_b = _select(train_batch, permutation[:700].numpy())
            model = build_ccd_model(model_name, train_b.features.shape[-1], 12)
            optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
            loss_fn = nn.CrossEntropyLoss()
            model.train()
            for _ in range(config["epochs"]):
                output = model(train_b.features)
                loss = loss_fn(output["final_logits"], train_b.final_state)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            model.eval()
            for regime in regimes:
                eval_kwargs = {"reliability_levels": regime["eval_levels"]}
                noise = regime.get("eval_noise", 0.05)
                eval_batch = generate_conflict(
                    300, seq_len=12, seed=500 + seed, noise_sigma=noise, **eval_kwargs
                )
                eval_b = _select(eval_batch, torch.arange(300).numpy())
                with torch.no_grad():
                    output = model(eval_b.features)
                predictions = output["final_logits"].argmax(-1)
                rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "regime": regime["name"],
                        "accuracy": predictions.eq(eval_b.final_state).float().mean().item(),
                    }
                )
    write_metrics(run_dir / "generalisation.csv", rows)


def select_lr(config: dict, seeds=None, grid=(0.001, 0.003)) -> Path:
    """Validation-based learning-rate selection, frozen before test evaluation.

    For every (model, dataset) the learning rate with the lowest mean
    best-validation loss over the selection seeds is stored in selection.json.
    """
    seeds = seeds if seeds is not None else [0, 1, 2]
    models = [m for m in config["core_models"] if m != "symbolic_belief_only"]
    jobs = []
    for seed in seeds:
        for dataset in config["datasets"]:
            for model in models:
                for lr in grid:
                    jobs.append(
                        {
                            "model": model,
                            "dataset": dataset,
                            "seed": seed,
                            "config": {**config, "learning_rate": lr},
                        }
                    )
    run_dir = prepare_output_dir(REPO_ROOT / "results" / "experiment_g", make_run_id("expG-lrselect"))
    started = time.perf_counter()
    rows = run_jobs(jobs, config["jobs"])
    write_metrics(run_dir / "metrics.csv", rows)
    grouped: dict[tuple, dict] = {}
    for row in rows:
        grouped.setdefault((row["model"], row["dataset"]), {}).setdefault(
            str(row["learning_rate"]), []
        ).append(float(row["best_val_loss"]))
    selection = {}
    for (model, dataset), by_lr in sorted(grouped.items()):
        best_lr, best_loss = None, float("inf")
        for lr, losses in by_lr.items():
            mean_loss = sum(losses) / len(losses)
            if mean_loss < best_loss:
                best_lr, best_loss = lr, mean_loss
        selection[f"{model}|{dataset}"] = {"learning_rate": float(best_lr), "val_loss": best_loss}
    save_json(run_dir / "selection.json", selection)
    save_json(run_dir / "environment.json", environment_metadata())
    save_json(run_dir / "summary.json", {"n_rows": len(rows), "wall_seconds": time.perf_counter() - started})
    print(f"select_lr: {len(selection)} selections -> {run_dir}")
    return run_dir


def run_advanced(config: dict) -> Path:
    run_dir = prepare_output_dir(REPO_ROOT / "results" / "experiment_g", make_run_id("expG-advanced"))
    save_json(run_dir / "config.json", {"command": "advanced"})
    save_json(run_dir / "environment.json", environment_metadata())
    advanced_phase_trajectories(config, run_dir)
    advanced_memory_persistence(config, run_dir)
    advanced_geometry(config, run_dir)
    advanced_generalisation(config, run_dir)
    print(f"advanced: -> {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["smoke", "pilot", "main", "ablations", "advanced", "symbolic", "select_lr"],
    )
    parser.add_argument("--lr-selection", type=str, default=None,
                        help="Path to selection.json from select_lr (for main/ablations)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    jobs_override = args.jobs if args.jobs is not None else config["jobs"]
    if args.command == "select_lr":
        select_lr(config, seeds=args.seeds)
        return
    lr_selection = None
    if args.lr_selection:
        with open(args.lr_selection, "r", encoding="utf-8") as handle:
            lr_selection = {k: v["learning_rate"] for k, v in json.load(handle).items()}
        if args.command == "ablations":
            for name in config["ablation_models"]:
                for dataset in config["datasets"]:
                    source = "ccd" if name.startswith("ccd") else "hybrid_ns_matched"
                    key = f"{source}|{dataset}"
                    if key in lr_selection:
                        lr_selection[f"{name}|{dataset}"] = lr_selection[key]
    if args.command == "symbolic":
        execute("symbolic", config,
                seeds_override=args.seeds,
                models_override=["symbolic_belief_only"],
                jobs_override=jobs_override)
        return
    if args.command == "advanced":
        run_advanced(config)
        return
    if args.command == "pilot":
        seeds = args.seeds if args.seeds is not None else [0, 1, 2]
        execute("pilot", config, seeds_override=seeds,
                epochs_override=args.epochs, n_override=args.n_samples,
                jobs_override=jobs_override)
        return
    if args.command == "ablations":
        execute("ablations", config, seeds_override=args.seeds,
                models_override=config["ablation_models"],
                epochs_override=args.epochs, n_override=args.n_samples,
                jobs_override=jobs_override, lr_selection=lr_selection)
        return
    execute(args.command, config, seeds_override=args.seeds,
            models_override=args.models, epochs_override=args.epochs,
            n_override=args.n_samples, jobs_override=jobs_override,
            lr_selection=lr_selection)


if __name__ == "__main__":
    main()
