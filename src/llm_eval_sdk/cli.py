"""CLI runner for automated LLM evaluation and CI regression gating."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from server.scorers import (
    AnswerRelevanceScorer,
    ContextRecallScorer,
    FaithfulnessScorer,
    SQLEquivalenceScorer,
)


def evaluate_suite(dataset_path: str) -> Dict[str, Any]:
    """Runs all scorers across dataset records and returns aggregated scores and total cost."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    scorers = {
        "faithfulness": FaithfulnessScorer(),
        "answer_relevance": AnswerRelevanceScorer(),
        "context_recall": ContextRecallScorer(),
        "sql_equivalence": SQLEquivalenceScorer(),
    }

    scores: List[float] = []
    total_cost: float = 0.0

    for r in records:
        metric = r.get("metric_name", "faithfulness")
        if metric == "faithfulness":
            res = scorers["faithfulness"].score(
                answer=r["model_output"], context=r.get("retrieved_context", [])
            )
        elif metric == "answer_relevance":
            res = scorers["answer_relevance"].score(
                question=r["input_prompt"], answer=r["model_output"]
            )
        elif metric == "context_recall":
            res = scorers["context_recall"].score(
                ground_truth=r.get("ground_truth_fact", ""),
                context=r.get("retrieved_context", []),
            )
        elif metric == "sql_equivalence":
            res = scorers["sql_equivalence"].score(
                candidate_sql=r["model_output"], gold_sql=r.get("gold_sql", "")
            )
        else:
            res = {"score": 1.0}

        scores.append(res["score"])
        # Estimate cost ($0.000003 per token)
        toks = len(str(r.get("model_output", "")).split()) + len(
            str(r.get("input_prompt", "")).split()
        )
        total_cost += toks * 0.000003

    mean_score = sum(scores) / len(scores) if scores else 0.0
    return {
        "total_samples": len(records),
        "mean_score": round(mean_score, 4),
        "total_cost_usd": round(total_cost, 6),
        "pass_rate": round(sum(1 for s in scores if s >= 0.70) / len(scores), 4) if scores else 0.0,
    }


def run_regression_gate(
    dataset_path: str,
    fail_under: float = 0.80,
    baseline_cost: float = 0.05,
    max_cost_increase: float = 0.15,
) -> int:
    """Evaluates suite against thresholds and returns exit code (0 = PASS, 1 = FAIL)."""
    res = evaluate_suite(dataset_path)
    mean_score = res["mean_score"]
    cost = res["total_cost_usd"]

    cost_pct_inc = ((cost - baseline_cost) / baseline_cost) if baseline_cost > 0 else 0.0

    print("=" * 60)
    print("LLM CI Evaluation & Regression Gate")
    print("=" * 60)
    print(f"Total Evaluated Samples: {res['total_samples']}")
    print(f"Mean Quality Score:     {mean_score:.4f} (Required Threshold: >= {fail_under:.4f})")
    print(
        f"Total Cost:             ${cost:.6f} (Baseline: ${baseline_cost:.6f}, Inc: {cost_pct_inc * 100:.1f}%)"
    )

    has_regression = False
    if mean_score < fail_under:
        print(
            f"\n❌ REGRESSION: Mean score {mean_score:.4f} dropped below threshold {fail_under:.4f}!"
        )
        has_regression = True

    if cost_pct_inc > max_cost_increase:
        print(
            f"\n❌ REGRESSION: Cost increase of {cost_pct_inc * 100:.1f}% exceeded allowed {max_cost_increase * 100:.1f}%!"
        )
        has_regression = True

    if not has_regression:
        print("\n✅ CI GATE PASSED: Quality and cost criteria met.")
        return 0
    return 1


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="LLM Evaluation CI Regression Runner.")
    parser.add_argument("--dataset", required=True, help="Path to golden dataset jsonl")
    parser.add_argument(
        "--fail-under", type=float, default=0.80, help="Minimum acceptable quality score"
    )
    parser.add_argument(
        "--baseline-cost", type=float, default=0.05, help="Baseline cost for comparison"
    )
    parser.add_argument(
        "--max-cost-increase", type=float, default=0.15, help="Max allowed cost increase ratio"
    )

    args = parser.parse_args()
    code = run_regression_gate(
        dataset_path=args.dataset,
        fail_under=args.fail_under,
        baseline_cost=args.baseline_cost,
        max_cost_increase=args.max_cost_increase,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
