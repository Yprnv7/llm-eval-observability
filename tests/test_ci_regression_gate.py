"""Tests for the CI regression runner and threshold gating."""

import json
import os
import tempfile

from llm_eval_sdk.cli import evaluate_suite, run_regression_gate


def test_evaluate_suite_on_golden_dataset():
    """Evaluates golden dataset and verifies score aggregation."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "datasets", "human_labeled_100.jsonl"
    )
    res = evaluate_suite(dataset_path)
    assert res["total_samples"] == 100
    assert 0.65 <= res["mean_score"] <= 1.0
    assert res["total_cost_usd"] > 0.0
    assert res["pass_rate"] >= 0.70


def test_regression_gate_passes_healthy_suite():
    """Healthy run returns exit code 0."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "datasets", "human_labeled_100.jsonl"
    )
    exit_code = run_regression_gate(
        dataset_path=dataset_path,
        fail_under=0.65,
        baseline_cost=0.01,
        max_cost_increase=0.50,
    )
    assert exit_code == 0


def test_regression_gate_fails_on_score_drop():
    """Exit code 1 when quality threshold is violated."""
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".jsonl") as f:
        # Create failing test trace
        f.write(
            json.dumps(
                {
                    "metric_name": "faithfulness",
                    "input_prompt": "Where is the company located?",
                    "model_output": "Completely hallucinated claim about Martian settlements.",
                    "retrieved_context": ["The company is located in Dublin, Ireland."],
                }
            )
            + "\n"
        )
        tmp_path = f.name

    try:
        exit_code = run_regression_gate(
            dataset_path=tmp_path,
            fail_under=0.80,
            baseline_cost=0.01,
            max_cost_increase=0.15,
        )
        assert exit_code == 1
    finally:
        os.remove(tmp_path)


def test_regression_gate_fails_on_cost_spike():
    """Exit code 1 when cost exceeds allowed limit."""
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "datasets", "human_labeled_100.jsonl"
    )
    # Setting an unrealistically low baseline cost so that actual cost is seen as >15% increase
    exit_code = run_regression_gate(
        dataset_path=dataset_path,
        fail_under=0.50,
        baseline_cost=0.000001,
        max_cost_increase=0.10,
    )
    assert exit_code == 1
