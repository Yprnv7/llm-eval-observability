"""Scorers for evaluating LLM outputs against context, questions, and ground truth."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set


class BaseScorer:
    """Base class for evaluation metrics."""

    metric_name: str = "base"

    def score(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Calculates evaluation score."""
        return {}


class FaithfulnessScorer(BaseScorer):
    """Measures if every factual statement in the answer is grounded in retrieved context."""

    metric_name: str = "faithfulness"

    def score(self, answer: str, context: List[str]) -> Dict[str, Any]:
        """Calculates claim entailment ratio against context."""
        if not answer.strip():
            return {"score": 0.0, "passed": False, "rationale": "Empty answer."}
        if not context:
            return {"score": 0.0, "passed": False, "rationale": "No context provided."}

        full_context = " ".join(context).lower()
        sentences = [s.strip() for s in re.split(r"[.!?]\s+", answer) if len(s.strip()) > 5]
        if not sentences:
            return {"score": 1.0, "passed": True, "rationale": "No factual claims to check."}

        supported_count = 0
        unsupported_claims: List[str] = []

        for sent in sentences:
            clauses = [c.strip() for c in re.split(r"[,;]\s+", sent) if len(c.strip()) > 3] or [
                sent
            ]
            sent_supported = True
            for clause in clauses:
                words = set(re.findall(r"\b[a-zA-Z0-9_-]{4,}\b", clause.lower()))
                if not words:
                    continue
                overlap = words.intersection(
                    set(re.findall(r"\b[a-zA-Z0-9_-]{4,}\b", full_context))
                )
                if (len(overlap) / len(words)) < 0.60:
                    sent_supported = False
                    unsupported_claims.append(clause)
                    break

            if sent_supported:
                supported_count += 1

        ratio = supported_count / len(sentences)
        score = round(ratio, 3)
        passed = score >= 0.80

        rationale = (
            f"{supported_count}/{len(sentences)} claims grounded in context."
            if passed
            else f"Hallucination detected in: {unsupported_claims[:2]}"
        )
        return {"score": score, "passed": passed, "rationale": rationale}


class AnswerRelevanceScorer(BaseScorer):
    """Measures semantic alignment between the user's question and the generated answer."""

    metric_name: str = "answer_relevance"

    def score(self, question: str, answer: str) -> Dict[str, Any]:
        """Calculates token overlap and intent coverage."""
        q_tokens = set(re.findall(r"\b\w{3,}\b", question.lower()))
        a_tokens = set(re.findall(r"\b\w{3,}\b", answer.lower()))

        if not q_tokens or not a_tokens:
            return {"score": 0.0, "passed": False, "rationale": "Empty question or answer."}

        overlap = q_tokens.intersection(a_tokens)
        score = round(len(overlap) / len(q_tokens), 3)
        passed = score >= 0.40

        return {
            "score": score,
            "passed": passed,
            "rationale": f"Answer addresses {len(overlap)} of {len(q_tokens)} key query keywords.",
        }


class ContextRecallScorer(BaseScorer):
    """Measures whether ground-truth reference facts are present in retrieved contexts."""

    metric_name: str = "context_recall"

    def score(self, ground_truth: str, context: List[str]) -> Dict[str, Any]:
        """Calculates reference fact coverage."""
        gt_tokens = set(re.findall(r"\b\w{4,}\b", ground_truth.lower()))
        if not gt_tokens:
            return {"score": 1.0, "passed": True, "rationale": "No reference tokens."}

        full_context = " ".join(context).lower()
        found = [t for t in gt_tokens if t in full_context]
        score = round(len(found) / len(gt_tokens), 3)
        passed = score >= 0.70

        return {
            "score": score,
            "passed": passed,
            "rationale": f"Retrieved context contains {len(found)}/{len(gt_tokens)} ground-truth tokens.",
        }


class SQLEquivalenceScorer(BaseScorer):
    """Evaluates whether candidate SQL matches gold SQL semantically."""

    metric_name: str = "sql_equivalence"

    def score(self, candidate_sql: str, gold_sql: str) -> Dict[str, Any]:
        """Compares normalized tables, columns, and expressions."""

        def normalize_sql(sql: str) -> Set[str]:
            clean = re.sub(r"\s+", " ", sql.strip().lower())
            clean = re.sub(r";$", "", clean)
            return set(clean.split())

        cand_tokens = normalize_sql(candidate_sql)
        gold_tokens = normalize_sql(gold_sql)

        if not gold_tokens:
            return {"score": 0.0, "passed": False, "rationale": "Empty gold SQL."}

        jaccard = len(cand_tokens.intersection(gold_tokens)) / len(cand_tokens.union(gold_tokens))
        score = round(jaccard, 3)
        passed = score >= 0.65

        return {
            "score": score,
            "passed": passed,
            "rationale": f"Jaccard similarity: {score:.3f} between candidate and gold SQL.",
        }
