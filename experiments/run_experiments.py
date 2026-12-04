"""Experiment driver for the Complex-Thinking research programme.

Each subcommand writes an immutable run directory under results/runs with
config.json, metrics.csv, summary.json and environment.json.

Usage:
    python experiments/run_experiments.py pilot
    python experiments/run_experiments.py phase_a
    python experiments/run_experiments.py phase_b
    python experiments/run_experiments.py phase_c
    python experiments/run_experiments.py phase_d
    python experiments/run_experiments.py phase_e
    python experiments/run_experiments.py math
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from complex_thinking.data import get_dataset
from complex_thinking.experiment import (
    RunConfig,
    build_model,
    run_config_once,
    run_corruption_sweep,
    set_seed,
    train_model,
)
from complex_thinking.metrics import classification_metrics
from complex_thinking.runs import (
    environment_metadata,
    make_run_id,
    prepare_output_dir,
    save_json,
)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "runs"

PHASE_A_MODELS = [
    "real",
    "real_matched",
    "complex",
    "complex_phase",
    "complex_phase_polar",
    "complex_phase_only",
    "complex_no_phase",
    "complex_input_magnitude",
    "complex_input_zero_phase",
    "complex_input_random_phase",
    "complex_polar_input",
]

CORE_MODELS = ["real", "real_matched", "complex", "complex_phase"]


def write_rows(output: Path, rows: list[dict], name: str = "metrics.csv") -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with (output / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: list[dict], metrics: list[str]) -> dict:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["model"], []).append(row)
    summary = {}
    for model, model_rows in groups.items():
        summary[model] = {}
        for metric in metrics:
            values = [float(r[metric]) for r in model_rows]
            mean = sum(values) / len(values)
            std = (
                sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                if len(values) > 1
                else 0.0
            ) ** 0.5
            summary[model][metric] = {"mean": mean, "std": std, "n": len(values)}
    return summary


def launch(config: RunConfig, rows: list[dict], label: str) -> tuple[Path, str]:
    output = prepare_output_dir(RESULTS, make_run_id(label))
    for seed in config.seeds:
        for model_name in config.models:
            row = run_config_once(config, model_name, seed)
            rows.append(row)
            print(
                f"[{label}] {model_name:28s} seed={seed:3d} "
                f"acc={row['accuracy']:.4f} nll={row['nll']:.4f} "
                f"params={row['parameters']}",
                flush=True,
            )
    write_rows(output, rows)
    save_json(output / "config.json", config.to_dict())
    save_json(
        output / "summary.json",
        summarise(rows, ["accuracy", "nll", "ece", "brier", "aurc", "sel_acc_80"]),
    )
    save_json(output / "environment.json", environment_metadata())
    print(f"[{label}] saved {output}", flush=True)
    return output, output.name


def base_config(**overrides) -> RunConfig:
    values = {
        "epochs": 100,
        "width": 32,
        "depth": 2,
        "learning_rate": 1e-3,
        "train_noise": 0.15,
        "test_noise": 0.35,
        "n_samples": 2400,
    }
    values.update(overrides)
    return RunConfig(**values)


def experiment_pilot(seeds: list[int]) -> None:
    models = ["real", "real_matched", "complex"]
    config = base_config(models=models, seeds=seeds)
    rows: list[dict] = []
    launch(config, rows, "pilot")


def experiment_phase_a(seeds: list[int]) -> None:
    config = base_config(models=PHASE_A_MODELS, seeds=seeds)
    rows: list[dict] = []
    launch(config, rows, "phaseA-phase-information")


def experiment_phase_b(seeds: list[int]) -> None:
    rows: list[dict] = []
    config = base_config(
        models=["real", "real_matched", "complex", "complex_phase"],
        dataset="conflict",
        seeds=seeds,
    )
    output = prepare_output_dir(RESULTS, make_run_id("phaseB-conflict"))
    for conflict in (0.0, 0.2, 0.4, 0.6, 0.8):
        config.conflict_probability = conflict
        for seed in seeds:
            for model_name in config.models:
                row = run_config_once(config, model_name, seed)
                rows.append(row)
                print(
                    f"[phaseB] conflict={conflict} {model_name:15s} seed={seed} "
                    f"acc={row['accuracy']:.4f} nll={row['nll']:.4f}",
                    flush=True,
                )
        consistency_rows = consistency_evaluation(config, seeds)
        write_rows(output, consistency_rows, f"consistency_conflict{conflict}.csv")
    write_rows(output, rows)
    save_json(output / "config.json", config.to_dict())
    save_json(output / "summary.json", summarise(rows, ["accuracy", "nll", "ece", "brier"]))
    save_json(output / "environment.json", environment_metadata())
    print(f"[phaseB] saved {output}", flush=True)


def consistency_evaluation(config: RunConfig, seeds: list[int]) -> list[dict]:
    """Agreement between the full-input prediction and each single-view prediction."""
    rows = []
    conflict = config.conflict_probability
    for seed in seeds:
        set_seed(seed)
        x_train, y_train, x_test, y_test = get_dataset(
            "conflict", seed, **config.dataset_kwargs()
        )
        view1_mean = x_train[:, :2].mean(dim=0)
        view2_mean = x_train[:, 2:].mean(dim=0)
        for model_name in config.models:
            model = build_model(model_name, config, in_features=4)
            train_model(
                model,
                x_train,
                y_train,
                epochs=config.epochs,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            model.eval()
            with torch.no_grad():
                full = model(x_test).argmax(dim=-1)
                only_view1 = model(
                    torch.cat((x_test[:, :2], view2_mean.expand_as(x_test[:, 2:])), dim=1)
                ).argmax(dim=-1)
                only_view2 = model(
                    torch.cat((view1_mean.expand_as(x_test[:, :2]), x_test[:, 2:]), dim=1)
                ).argmax(dim=-1)
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "conflict_probability": conflict,
                    "agreement_view1": (full == only_view1).float().mean().item(),
                    "agreement_view2": (full == only_view2).float().mean().item(),
                    "view1_accuracy": (only_view1 == y_test).float().mean().item(),
                    "view2_accuracy": (only_view2 == y_test).float().mean().item(),
                }
            )
    return rows


def experiment_phase_c(seeds: list[int]) -> None:
    config = base_config(models=CORE_MODELS, seeds=seeds)
    output = prepare_output_dir(RESULTS, make_run_id("phaseC-robustness"))

    noise_rows: list[dict] = []
    for test_noise in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        swept = RunConfig(**{**config.to_dict(), "test_noise": test_noise})
        for seed in seeds:
            for model_name in CORE_MODELS:
                row = run_config_once(swept, model_name, seed)
                row["test_noise"] = test_noise
                noise_rows.append(row)
    write_rows(output, noise_rows, "noise_sweep.csv")

    corruption_rows: list[dict] = []
    for seed in seeds:
        for model_name in CORE_MODELS:
            corruption_rows.extend(
                run_corruption_sweep(
                    model_name,
                    seed,
                    ["none", "gaussian", "zero_feature0", "zero_feature1", "swap_features", "scale"],
                    [0.5, 1.0, 2.0],
                    config,
                )
            )
    write_rows(output, corruption_rows, "corruption_sweep.csv")

    shift_rows: list[dict] = []
    shift_config = base_config(
        models=CORE_MODELS, dataset="blobs_shift", seeds=seeds, test_noise=0.0
    )
    for shift in ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (1.5, 0.0)):
        for seed in seeds:
            for model_name in CORE_MODELS:
                set_seed(seed)
                x_train, y_train, x_test, y_test = get_dataset("blobs_shift", seed, train_noise=0.3, n_samples=2400)
                x_test_shifted = x_test + torch.tensor(shift)
                model = build_model(model_name, shift_config, in_features=2)
                train_model(
                    model, x_train, y_train,
                    epochs=shift_config.epochs,
                    learning_rate=shift_config.learning_rate,
                )
                model.eval()
                with torch.no_grad():
                    metrics = classification_metrics(model(x_test_shifted), y_test)
                shift_rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "shift_x": shift[0],
                        "shift_y": shift[1],
                        **metrics,
                    }
                )
    write_rows(output, shift_rows, "distribution_shift.csv")
    save_json(output / "config.json", config.to_dict())
    save_json(output / "environment.json", environment_metadata())
    print(f"[phaseC] saved {output}", flush=True)


def experiment_phase_d(seeds: list[int]) -> None:
    """Uncertainty, calibration, selective prediction and OOD detection."""
    config = base_config(models=CORE_MODELS, seeds=seeds)
    output = prepare_output_dir(RESULTS, make_run_id("phaseD-uncertainty"))
    rows: list[dict] = []
    ood_rows: list[dict] = []
    magnitude_rows: list[dict] = []
    for seed in seeds:
        set_seed(seed)
        x_train, y_train, x_test, y_test = get_dataset("two_moons", seed, **config.dataset_kwargs())
        _, _, x_ood, _ = get_dataset(
            "spiral", seed, train_noise=0.15, test_noise=0.2, n_samples=2400
        )
        for model_name in CORE_MODELS:
            model = build_model(model_name, config, in_features=2)
            train_model(
                model, x_train, y_train,
                epochs=config.epochs,
                learning_rate=config.learning_rate,
            )
            model.eval()
            with torch.no_grad():
                logits = model(x_test)
                metrics = classification_metrics(logits, y_test)
                ood_logits = model(x_ood)
                id_conf = torch.softmax(logits, dim=-1).max(dim=-1).values
                ood_conf = torch.softmax(ood_logits, dim=-1).max(dim=-1).values
                labels = torch.cat((torch.ones_like(id_conf), torch.zeros_like(ood_conf)))
                scores = torch.cat((id_conf, ood_conf))
                order = scores.argsort(descending=True)
                sorted_labels = labels[order]
                n_pos = labels.sum()
                n_neg = labels.numel() - n_pos
                tp = torch.cumsum(sorted_labels, dim=0)
                fp = torch.cumsum(1 - sorted_labels, dim=0)
                tpr = tp / n_pos
                fpr = fp / n_neg
                auroc = torch.trapezoid(tpr, fpr).item()
            row = {"model": model_name, "seed": seed, **metrics, "ood_auroc_confidence": auroc}
            rows.append(row)

            ood_rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "id_mean_confidence": id_conf.mean().item(),
                    "ood_mean_confidence": ood_conf.mean().item(),
                    "ood_auroc_confidence": auroc,
                }
            )

            if model_name.startswith("complex"):
                with torch.no_grad():
                    z = model.layers(model.encode_input(x_test))
                    hidden_mag = torch.abs(z).mean(dim=-1)
                    probabilities = torch.softmax(logits, dim=-1)
                    confidence, predictions = probabilities.max(dim=-1)
                    errors = 1.0 - predictions.eq(y_test).float()
                    order = hidden_mag.argsort(descending=True)
                    sorted_labels = errors[order]
                    pos = errors.sum()
                    tp = torch.cumsum(sorted_labels, dim=0)
                    fp = torch.cumsum(1 - sorted_labels, dim=0)
                    tpr = tp / pos
                    fpr = fp / (errors.numel() - pos)
                    mag_auroc = torch.trapezoid(tpr, fpr).item()
                    conf_order = confidence.argsort(descending=True)
                    conf_sorted = errors[conf_order]
                    tp_c = torch.cumsum(conf_sorted, dim=0)
                    fp_c = torch.cumsum(1 - conf_sorted, dim=0)
                    conf_auroc = torch.trapezoid(tp_c / pos, fp_c / (errors.numel() - pos)).item()
                magnitude_rows.append(
                    {
                        "model": model_name,
                        "seed": seed,
                        "hidden_magnitude_error_auroc": mag_auroc,
                        "confidence_error_auroc": conf_auroc,
                    }
                )
    write_rows(output, rows, "metrics.csv")
    write_rows(output, ood_rows, "ood.csv")
    write_rows(output, magnitude_rows, "magnitude_diagnostics.csv")
    save_json(output / "config.json", config.to_dict())
    save_json(output / "summary.json", summarise(rows, ["accuracy", "nll", "ece", "brier", "aurc", "sel_acc_80", "ood_auroc_confidence"]))
    save_json(output / "environment.json", environment_metadata())
    print(f"[phaseD] saved {output}", flush=True)


def experiment_phase_e(seeds: list[int]) -> None:
    rows: list[dict] = []
    for dataset, epochs in (("two_moons", 100), ("circles", 100), ("spiral", 150)):
        config = base_config(models=CORE_MODELS, dataset=dataset, seeds=seeds, epochs=epochs)
        launch(config, rows, f"phaseE-{dataset}")


def experiment_math(seeds: list[int]) -> None:
    """Gradient behaviour, polar-vs-cartesian dynamics and numerical stability."""
    output = prepare_output_dir(RESULTS, make_run_id("math-investigation"))
    rows: list[dict] = []
    for model_name in ("complex", "complex_polar_weights", "complex_cardioid", "complex_split_relu"):
        config = base_config(models=[model_name], seeds=seeds)
        for seed in seeds:
            set_seed(seed)
            x_train, y_train, x_test, y_test = get_dataset("two_moons", seed, **config.dataset_kwargs())
            model = build_model(model_name, config, in_features=2)
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            loss_fn = torch.nn.CrossEntropyLoss()
            grad_norms = []
            loss_values = []
            max_abs = 0.0
            any_nan = False
            for epoch in range(config.epochs):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_train), y_train)
                loss.backward()
                total = 0.0
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        total += parameter.grad.float().pow(2).sum().item()
                        max_abs = max(max_abs, parameter.grad.abs().max().item())
                        if not torch.isfinite(parameter.grad).all():
                            any_nan = True
                grad_norms.append(total**0.5)
                loss_values.append(loss.item())
                optimizer.step()
            model.eval()
            with torch.no_grad():
                metrics = classification_metrics(model(x_test), y_test)
            weight = model.layers[0].weight()
            rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "final_loss": loss_values[-1],
                    "initial_grad_norm": grad_norms[0],
                    "final_grad_norm": grad_norms[-1],
                    "max_grad_norm": max(grad_norms),
                    "max_grad_abs": max_abs,
                    "any_nonfinite_grad": any_nan,
                    "first_layer_mean_magnitude": weight.abs().mean().item(),
                    "first_layer_phase_std": torch.angle(weight).std().item(),
                    **metrics,
                }
            )
            print(f"[math] {model_name} seed={seed} acc={metrics['accuracy']:.4f}", flush=True)
    write_rows(output, rows)
    save_json(output / "config.json", {"seeds": seeds, "epochs": 100})
    save_json(output / "environment.json", environment_metadata())
    print(f"[math] saved {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["pilot", "phase_a", "phase_b", "phase_c", "phase_d", "phase_e", "math"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()

    functions = {
        "pilot": experiment_pilot,
        "phase_a": experiment_phase_a,
        "phase_b": experiment_phase_b,
        "phase_c": experiment_phase_c,
        "phase_d": experiment_phase_d,
        "phase_e": experiment_phase_e,
        "math": experiment_math,
    }
    start = time.perf_counter()
    functions[args.experiment](args.seeds)
    print(f"Elapsed: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
