"""Judge Calibrator computing Cohen's Kappa, Confusion Matrix, and Human Alignment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

from server.scorers import (
    AnswerRelevanceScorer,
    ContextRecallScorer,
    FaithfulnessScorer,
    SQLEquivalenceScorer,
)


@dataclass
class CalibrationMetrics:
    """Statistical alignment metrics between automated judge and human raters."""

    total_samples: int
    observed_agreement: float  # P_o
    chance_agreement: float  # P_e
    cohens_kappa: float  # kappa = (P_o - P_e) / (1 - P_e)
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: Dict[str, int]  # TP, FP, FN, TN
    agreement_tier: str  # 'Poor', 'Fair', 'Moderate', 'Substantial', 'Almost Perfect'
    per_criterion_kappa: Dict[str, float]


class JudgeCalibrator:
    """Evaluates automated judges against human ground truth datasets."""

    def __init__(self) -> None:
        self.scorers = {
            "faithfulness": FaithfulnessScorer(),
            "answer_relevance": AnswerRelevanceScorer(),
            "context_recall": ContextRecallScorer(),
            "sql_equivalence": SQLEquivalenceScorer(),
        }

    @staticmethod
    def calculate_cohens_kappa(
        judge_labels: List[int], human_labels: List[int]
    ) -> Tuple[float, float, float, Dict[str, int]]:
        """Computes Cohen's Kappa (kappa), P_o, P_e, and 2x2 confusion matrix.

        Labels must be binary (1 = pass/acceptable, 0 = fail/unacceptable).
        """
        if len(judge_labels) != len(human_labels):
            raise ValueError("Label arrays must have identical length.")
        n = len(judge_labels)
        if n == 0:
            return 0.0, 0.0, 0.0, {"TP": 0, "FP": 0, "FN": 0, "TN": 0}

        tp = sum(1 for j, h in zip(judge_labels, human_labels) if j == 1 and h == 1)
        tn = sum(1 for j, h in zip(judge_labels, human_labels) if j == 0 and h == 0)
        fp = sum(1 for j, h in zip(judge_labels, human_labels) if j == 1 and h == 0)
        fn = sum(1 for j, h in zip(judge_labels, human_labels) if j == 0 and h == 1)

        # 1. Observed proportional agreement (P_o)
        p_o = (tp + tn) / n

        # 2. Chance agreement (P_e)
        judge_yes = (tp + fp) / n
        judge_no = (tn + fn) / n
        human_yes = (tp + fn) / n
        human_no = (tn + fp) / n

        p_e = (judge_yes * human_yes) + (judge_no * human_no)

        # 3. Cohen's Kappa
        if p_e >= 1.0 or (1.0 - p_e) == 0.0:
            kappa = 1.0 if p_o == 1.0 else 0.0
        else:
            kappa = (p_o - p_e) / (1.0 - p_e)

        return (
            round(kappa, 4),
            round(p_o, 4),
            round(p_e, 4),
            {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        )

    @staticmethod
    def interpret_kappa(kappa: float) -> str:
        """Landis & Koch (1977) scale of inter-rater reliability."""
        if kappa < 0.0:
            return "Poor (Disagreement)"
        if kappa <= 0.20:
            return "Slight Agreement"
        if kappa <= 0.40:
            return "Fair Agreement"
        if kappa <= 0.60:
            return "Moderate Agreement"
        if kappa <= 0.80:
            return "Substantial Agreement"
        return "Almost Perfect Agreement"

    def calibrate(self, dataset_path: str) -> CalibrationMetrics:
        """Loads human ground-truth records, scores them, and computes calibration."""
        with open(dataset_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        judge_binary: List[int] = []
        human_binary: List[int] = []
        by_criterion: Dict[str, Dict[str, List[int]]] = {
            "faithfulness": {"judge": [], "human": []},
            "answer_relevance": {"judge": [], "human": []},
            "context_recall": {"judge": [], "human": []},
            "sql_equivalence": {"judge": [], "human": []},
        }

        for r in records:
            metric = r.get("metric_name", "faithfulness")
            human_pass = 1 if r.get("human_label") == 1 or r.get("human_score", 0.0) >= 0.70 else 0

            # Run appropriate scorer
            if metric == "faithfulness":
                res = self.scorers["faithfulness"].score(
                    answer=r["model_output"], context=r.get("retrieved_context", [])
                )
            elif metric == "answer_relevance":
                res = self.scorers["answer_relevance"].score(
                    question=r["input_prompt"], answer=r["model_output"]
                )
            elif metric == "context_recall":
                res = self.scorers["context_recall"].score(
                    ground_truth=r.get("ground_truth_fact", ""),
                    context=r.get("retrieved_context", []),
                )
            elif metric == "sql_equivalence":
                res = self.scorers["sql_equivalence"].score(
                    candidate_sql=r["model_output"], gold_sql=r.get("gold_sql", "")
                )
            else:
                res = {"passed": True}

            judge_pass = 1 if res["passed"] else 0

            judge_binary.append(judge_pass)
            human_binary.append(human_pass)

            if metric in by_criterion:
                by_criterion[metric]["judge"].append(judge_pass)
                by_criterion[metric]["human"].append(human_pass)

        kappa, p_o, p_e, cm = self.calculate_cohens_kappa(judge_binary, human_binary)

        tp, fp, fn, tn = cm["TP"], cm["FP"], cm["FN"], cm["TN"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(records) if records else 0.0

        per_criterion_k: Dict[str, float] = {}
        for m_name, labels in by_criterion.items():
            if labels["judge"]:
                k, _, _, _ = self.calculate_cohens_kappa(labels["judge"], labels["human"])
                per_criterion_k[m_name] = k

        return CalibrationMetrics(
            total_samples=len(records),
            observed_agreement=p_o,
            chance_agreement=p_e,
            cohens_kappa=kappa,
            accuracy=round(accuracy, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1_score=round(f1, 4),
            confusion_matrix=cm,
            agreement_tier=self.interpret_kappa(kappa),
            per_criterion_kappa=per_criterion_k,
        )
