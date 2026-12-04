"""Consolidated analysis of all experiment runs.

Writes results/analysis/consolidated_summary.md and results/analysis/paired_tests.json.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from complex_thinking.analysis import aggregate, collect_rows, compare_models, numeric

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = ["accuracy", "nll", "ece", "brier", "aurc", "sel_acc_80"]


def latest(prefix: str) -> Path:
    dirs = sorted(RUNS.glob(f"{prefix}-*"))
    if not dirs:
        raise SystemExit(f"No runs found for prefix {prefix}")
    return dirs[-1]


def group_rows(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k, "") for k in keys)].append(row)
    return groups


def table(summaries, columns):
    lines = ["| " + " | ".join(["model"] + [c for c, _ in columns]) + " |",
             "|" + "---|" * (len(columns) + 1)]
    for entry in summaries:
        cells = [str(entry.get("model", ""))]
        for _, (metric, fmt) in columns:
            cells.append(f"{entry.get(f'{metric}_mean', float('nan')):{fmt}}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    sections = []

    pilot = collect_rows([latest("pilot")])
    summaries = aggregate(pilot, ["model"], METRICS)
    sections.append("## Pilot baseline (two-moons, 20 seeds, 100 epochs)\n")
    sections.append(table(summaries, [("accuracy", ("accuracy", ".4f")), ("NLL", ("nll", ".4f")),
                                      ("ECE", ("ece", ".4f")), ("AURC", ("aurc", ".4f"))]))

    for treatment, baseline in (("complex", "real"), ("complex", "real_matched"),
                                ("real_matched", "real")):
        comp = compare_models(pilot, treatment, baseline, ["accuracy", "nll", "ece", "brier"])
        sections.append(f"\n**Paired ({treatment} - {baseline}, sign-flip permutation):**\n")
        for metric in ("accuracy", "nll", "ece", "brier"):
            r = comp[metric]
            sections.append(
                f"- {metric}: Δ={r['mean_diff']:+.4f} (95% CI ±{r['ci95_half_width']:.4f}), p={r['p_value']:.4f}"
            )

    phase_a = collect_rows([latest("phaseA-phase-information")])
    summaries = aggregate(phase_a, ["model"], METRICS)
    sections.append("\n\n## Experiment A — phase information (two-moons, 20 seeds)\n")
    sections.append(table(summaries, [("accuracy", ("accuracy", ".4f")), ("NLL", ("nll", ".4f")),
                                      ("ECE", ("ece", ".4f")), ("params", ("parameters", ".0f"))]))
    for treatment, baseline in (("complex_phase", "real"), ("complex_phase", "complex"),
                                ("complex_phase_only", "complex_no_phase"),
                                ("complex_phase", "complex_no_phase")):
        comp = compare_models(phase_a, treatment, baseline, ["accuracy", "nll"])
        sections.append(f"\n**Paired ({treatment} - {baseline}):**\n")
        for metric in ("accuracy", "nll"):
            r = comp[metric]
            sections.append(f"- {metric}: Δ={r['mean_diff']:+.4f} (95% CI ±{r['ci95_half_width']:.4f}), p={r['p_value']:.4f}")

    b_dir = latest("phaseB-conflict")
    conflict_rows = collect_rows([b_dir])
    groups = group_rows(conflict_rows, "conflict_probability")
    sections.append("\n\n## Experiment B — conflicting evidence (10 seeds)\n")
    sections.append("| conflict | model | accuracy | NLL | ECE |")
    sections.append("|---|---|---|---|---|")
    for conflict_key in sorted(groups, key=lambda k: float(k[0])):
        conflict = conflict_key[0]
        summaries = aggregate(groups[conflict_key], ["model"], METRICS)
        for entry in summaries:
            sections.append(
                f"| {conflict} | {entry['model']} | {entry['accuracy_mean']:.4f}±{entry['accuracy_std']:.4f} "
                f"| {entry['nll_mean']:.4f} | {entry['ece_mean']:.4f} |"
            )
    consistency = []
    for path in sorted(b_dir.glob("consistency_conflict*.csv")):
        with path.open() as handle:
            consistency.extend(csv.DictReader(handle))
    groups = group_rows(consistency, "conflict_probability", "model")
    sections.append("\n**View consistency (agreement between full and single-view predictions):**\n")
    sections.append("| conflict | model | agree view1 | agree view2 | view1 acc | view2 acc |")
    sections.append("|---|---|---|---|---|---|")
    for key in sorted(groups, key=lambda k: float(k[0])):
        conflict, model = key
        rows = groups[key]
        if True:
            sections.append(
                f"| {conflict} | {model} | "
                f"{numeric([r['agreement_view1'] for r in rows]).mean():.4f} | "
                f"{numeric([r['agreement_view2'] for r in rows]).mean():.4f} | "
                f"{numeric([r['view1_accuracy'] for r in rows]).mean():.4f} | "
                f"{numeric([r['view2_accuracy'] for r in rows]).mean():.4f} |"
            )

    c_dir = latest("phaseC-robustness")
    sections.append("\n\n## Experiment C — noise and robustness (10 seeds)\n")

    def sweep_table(path, sweep_key):
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        groups = group_rows(rows, sweep_key)
        lines = [f"### {path.name}", "", f"| {sweep_key} | model | accuracy | NLL | ECE |", "|---|---|---|---|---|"]
        for key in sorted(groups, key=lambda k: float(k[0])):
            summaries = aggregate(groups[key], ["model"], ["accuracy", "nll", "ece"])
            for entry in summaries:
                lines.append(
                    f"| {key} | {entry['model']} | {entry['accuracy_mean']:.4f}±{entry['accuracy_std']:.4f} "
                    f"| {entry['nll_mean']:.4f} | {entry['ece_mean']:.4f} |"
                )
        return "\n".join(lines)

    sections.append(sweep_table(c_dir / "noise_sweep.csv", "test_noise"))
    sections.append(sweep_table(c_dir / "distribution_shift.csv", "shift_x"))
    with (c_dir / "corruption_sweep.csv").open() as handle:
        corruption = list(csv.DictReader(handle))
    groups = group_rows(corruption, "corruption_mode", "severity")
    sections.append("\n### corruption_sweep.csv\n")
    sections.append("| mode | severity | model | accuracy | NLL |")
    sections.append("|---|---|---|---|---|")
    for key in sorted(groups):
        mode, severity = key
        summaries = aggregate(groups[key], ["model"], ["accuracy", "nll"])
        for entry in summaries:
            sections.append(
                f"| {mode} | {severity} | {entry['model']} | "
                f"{entry['accuracy_mean']:.4f}±{entry['accuracy_std']:.4f} | {entry['nll_mean']:.4f} |"
            )

    d_dir = latest("phaseD-uncertainty")
    with (d_dir / "ood.csv").open() as handle:
        ood_rows = list(csv.DictReader(handle))
    summaries = aggregate(ood_rows, ["model"], ["ood_auroc_confidence", "id_mean_confidence", "ood_mean_confidence"])
    sections.append("\n\n## Experiment D — uncertainty and OOD (10 seeds)\n")
    sections.append(table(summaries, [("OOD AUROC (confidence)", ("ood_auroc_confidence", ".4f")),
                                      ("ID conf", ("id_mean_confidence", ".4f")),
                                      ("OOD conf", ("ood_mean_confidence", ".4f"))]))
    summary = json.load((d_dir / "summary.json").open())
    sections.append("\n**Calibration / selective prediction:**\n")
    for model, metrics in sorted(summary.items()):
        sections.append(
            f"- {model}: NLL={metrics['nll']['mean']:.4f}±{metrics['nll']['std']:.4f}, "
            f"ECE={metrics['ece']['mean']:.4f}, Brier={metrics['brier']['mean']:.4f}, "
            f"AURC={metrics['aurc']['mean']:.4f}, sel-acc@80={metrics['sel_acc_80']['mean']:.4f}"
        )
    mag_path = d_dir / "magnitude_diagnostics.csv"
    if mag_path.exists():
        with mag_path.open() as handle:
            mag_rows = list(csv.DictReader(handle))
        if mag_rows:
            groups = group_rows(mag_rows, "model")
            sections.append("\n**Hidden-magnitude error diagnostics (complex models):**\n")
            for model_key in sorted(groups):
                model = model_key[0]
                rows = groups[model_key]
                sections.append(
                    f"- {model}: AUROC(|z| predicting error)="
                    f"{numeric([r['hidden_magnitude_error_auroc'] for r in rows]).mean():.4f}"
                )

    sections.append("\n\n## Experiment E — generalisation (10 seeds)\n")
    for dataset in ("two_moons", "circles", "spiral"):
        rows = collect_rows([latest(f"phaseE-{dataset}")])
        summaries = aggregate(rows, ["model"], METRICS)
        sections.append(f"\n### {dataset}\n")
        sections.append(table(summaries, [("accuracy", ("accuracy", ".4f")), ("NLL", ("nll", ".4f")),
                                          ("ECE", ("ece", ".4f")), ("params", ("parameters", ".0f"))]))
        comp = compare_models(rows, "complex_phase", "real_matched", ["accuracy", "nll"])
        sections.append(
            f"\nPaired (complex_phase - real_matched): accuracy Δ={comp['accuracy']['mean_diff']:+.4f} "
            f"(p={comp['accuracy']['p_value']:.4f}), NLL Δ={comp['nll']['mean_diff']:+.4f} "
            f"(p={comp['nll']['p_value']:.4f})"
        )

    math_dir = latest("math-investigation")
    with (math_dir / "metrics.csv").open() as handle:
        math_rows = list(csv.DictReader(handle))
    summaries = aggregate(math_rows, ["model"], ["initial_grad_norm", "final_grad_norm", "max_grad_abs",
                                                 "final_loss", "accuracy", "nll"])
    sections.append("\n\n## Mathematical investigation (10 seeds)\n")
    sections.append(table(summaries, [("init grad norm", ("initial_grad_norm", ".3f")),
                                      ("final grad norm", ("final_grad_norm", ".5f")),
                                      ("max |grad|", ("max_grad_abs", ".3f")),
                                      ("final loss", ("final_loss", ".4f")),
                                      ("accuracy", ("accuracy", ".4f"))]))
    nonfinite = [row for row in math_rows if row["any_nonfinite_grad"] in ("True", "1")]
    sections.append(f"\nNon-finite gradients observed: {len(nonfinite)} of {len(math_rows)} runs.")

    report = "# Consolidated experimental analysis\n\n" + "\n".join(sections) + "\n"
    (OUT / "consolidated_summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
