"""Tests for counterfactual imagination and belief-revision metrics."""

import torch

from complex_thinking.cognitive.imagination import (
    ImaginationHead,
    coverage_of_valid,
    hypothesis_entropy,
    imagination_metrics,
)
from complex_thinking.cognitive.revision import (
    adaptation_latency,
    resistance_accuracy,
    revision_metrics,
    unnecessary_change_rate,
)


class TestImaginationHead:
    def test_sample_without_replacement(self):
        torch.manual_seed(0)
        logits = torch.randn(50, 4)
        sampled = ImaginationHead.sample_hypotheses(logits, k=3)
        assert sampled.shape == (50, 3)
        assert (sampled.sort(dim=1).values.diff(dim=1) != 0).all()

    def test_k_exceeds_candidates_raises(self):
        logits = torch.randn(2, 3)
        try:
            ImaginationHead.sample_hypotheses(logits, k=4)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")

    def test_head_output_shape(self):
        head = ImaginationHead(32, 5)
        assert head(torch.randn(7, 32)).shape == (7, 5)

    def test_invalid_explanation_count_raises(self):
        try:
            ImaginationHead(32, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


class TestImaginationMetrics:
    def test_perfect_prediction(self):
        torch.manual_seed(0)
        logits = torch.full((100, 4), -10.0)
        logits[torch.arange(100), torch.randint(0, 4, (100,))] = 10.0
        labels = logits.argmax(dim=1)
        consistency = torch.ones(100, 4)
        sampled = logits.argmax(dim=1, keepdim=True)
        metrics = imagination_metrics(sampled, labels, consistency, logits)
        assert metrics["top1_accuracy"] == 1.0
        assert metrics["validity"] == 1.0
        assert metrics["unsupported_rate"] == 0.0

    def test_unsupported_hypotheses_counted(self):
        logits = torch.zeros(10, 4)
        labels = torch.zeros(10, dtype=torch.long)
        consistency = torch.zeros(10, 4)
        consistency[:, 0] = 1.0
        sampled = torch.full((10, 2), 1, dtype=torch.long)
        metrics = imagination_metrics(sampled, labels, consistency, logits)
        assert metrics["unsupported_rate"] == 1.0
        assert metrics["validity"] == 0.0

    def test_diversity_distinct_samples(self):
        logits = torch.zeros(5, 4)
        sampled = torch.tensor([[0, 1], [0, 1], [2, 3], [1, 2], [0, 3]])
        consistency = torch.ones(5, 4)
        labels = torch.zeros(5, dtype=torch.long)
        metrics = imagination_metrics(sampled, labels, consistency, logits)
        assert metrics["diversity"] == 1.0

    def test_entropy_bounded(self):
        torch.manual_seed(0)
        logits = torch.randn(64, 4)
        value = hypothesis_entropy(logits)
        assert 0.0 <= value <= torch.log(torch.tensor(4.0)).item() + 1e-5

    def test_coverage_of_valid(self):
        consistency = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        sampled = torch.tensor([[0, 1]])
        assert abs(coverage_of_valid(sampled, consistency).item() - 1.0) < 1e-6
        sampled = torch.tensor([[0, 2]])
        assert abs(coverage_of_valid(sampled, consistency).item() - 0.5) < 1e-6


class TestRevisionMetrics:
    def test_adaptation_latency(self):
        predictions = torch.tensor([[0, 0, 0, 1, 1]])
        labels = torch.tensor([[0, 0, 1, 1, 1]])
        switch = torch.tensor([2])
        latency = adaptation_latency(predictions, labels, switch)
        assert latency[0] == 1.0

    def test_adaptation_latency_immediate(self):
        predictions = torch.tensor([[0, 0, 1, 1, 1]])
        labels = torch.tensor([[0, 0, 1, 1, 1]])
        latency = adaptation_latency(predictions, labels, torch.tensor([2]))
        assert latency[0] == 0.0

    def test_adaptation_latency_never_adapts(self):
        predictions = torch.tensor([[0, 0, 0, 0, 0]])
        labels = torch.tensor([[0, 0, 1, 1, 1]])
        latency = adaptation_latency(predictions, labels, torch.tensor([2]))
        assert latency[0] == 5.0

    def test_no_switch_gives_zero_latency(self):
        predictions = torch.tensor([[1, 1, 1]])
        labels = torch.tensor([[1, 1, 1]])
        latency = adaptation_latency(predictions, labels, torch.tensor([3]))
        assert latency[0] == 0.0

    def test_unnecessary_change_rate(self):
        predictions = torch.tensor([[0, 1, 0, 0]])
        labels = torch.tensor([[0, 0, 0, 0]])
        assert unnecessary_change_rate(predictions, labels) == 1.0
        predictions = torch.tensor([[0, 0, 0, 0]])
        assert unnecessary_change_rate(predictions, labels) == 0.0

    def test_resistance_accuracy(self):
        predictions = torch.tensor([[3, 3, 1, 1]])
        labels = torch.tensor([[3, 3, 1, 1]])
        reliable = torch.tensor([2])
        assert resistance_accuracy(predictions, labels, reliable) == 1.0
        predictions = torch.tensor([[1, 1, 1, 1]])
        assert resistance_accuracy(predictions, labels, reliable) == 0.0

    def test_revision_metrics_keys(self):
        predictions = torch.randint(0, 4, (5, 8))
        labels = torch.randint(0, 4, (5, 8))
        switch = torch.randint(0, 8, (5,))
        metrics = revision_metrics(predictions, labels, switch)
        assert {
            "revision_accuracy",
            "final_accuracy",
            "unnecessary_change_rate",
            "mean_adaptation_latency",
            "pre_switch_accuracy",
        } <= set(metrics)
        assert all(0.0 <= v <= 1.0 for k, v in metrics.items() if "latency" not in k)
