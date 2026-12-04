"""Tests for the lab CLI commands."""

import json

import pytest

from complex_thinking.cli import build_parser


def run_cli(argv):
    args = build_parser().parse_args(argv)
    args.func(args)


def test_ecosystem_command_json(capsys):
    run_cli(["ecosystem", "--json"])
    out = capsys.readouterr().out
    report = json.loads(out)
    names = [row["library"] for row in report["libraries"]]
    assert "torch" in names
    assert "cirq" in names


def test_ecosystem_command_table(capsys):
    run_cli(["ecosystem"])
    out = capsys.readouterr().out
    assert "library" in out
    assert "torch" in out


def test_examples_command_lists_scripts(capsys):
    run_cli(["examples"])
    out = capsys.readouterr().out
    assert ".py" in out


def test_complex_demo_signal(capsys):
    run_cli(["complex", "--demo", "signal"])
    out = capsys.readouterr().out
    assert "Hz" in out


def test_complex_demo_losses(capsys):
    run_cli(["complex", "--demo", "losses"])
    out = capsys.readouterr().out
    assert "complex_mse_loss" in out


def test_pytorch_demo_dense(capsys):
    run_cli(["pytorch", "--demo", "dense", "--epochs", "5"])
    out = capsys.readouterr().out
    assert "params=" in out


def test_quantum_demo_requires_cirq():
    pytest.importorskip("cirq")
    run_cli(["quantum", "--demo", "grover"])


def test_benchmark_command_writes_run(tmp_path, capsys):
    run_cli(
        [
            "benchmark",
            "--models",
            "torch_dense",
            "--seeds",
            "0",
            "1",
            "--epochs",
            "3",
            "--samples",
            "100",
            "--output",
            str(tmp_path / "runs"),
            "--run-id",
            "cli-bench-test",
        ]
    )
    run_dir = tmp_path / "runs" / "cli-bench-test"
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "config.json").exists()
    assert (run_dir / "summary.json").exists()
    config = json.loads((run_dir / "config.json").read_text())
    assert config["models"] == ["torch_dense"]
    assert config["kind"] == "unified-cross-framework-benchmark"


def test_benchmark_refuses_overwrite(tmp_path):
    from complex_thinking.runs import prepare_output_dir

    run_dir = tmp_path / "runs"
    prepare_output_dir(run_dir, "dup")
    with pytest.raises(FileExistsError):
        prepare_output_dir(run_dir, "dup")
