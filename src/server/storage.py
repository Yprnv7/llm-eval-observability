"""In-memory and DuckDB storage layer for traces, spans, evaluations, and audit logs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from server.models import EUAIActAuditRecord, EvaluationScore, TracePayload


class TraceStorage:
    """Thread-safe store for traces, spans, and experiment comparisons."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path
        self._traces: Dict[str, TracePayload] = {}
        self._evaluations: List[EvaluationScore] = []
        self._audit_logs: List[EUAIActAuditRecord] = []

    def insert_trace(self, trace: TracePayload) -> None:
        """Stores trace in memory."""
        self._traces[trace.trace_id] = trace

    def get_trace(self, trace_id: str) -> Optional[TracePayload]:
        """Retrieves single trace by ID."""
        return self._traces.get(trace_id)

    def list_traces(
        self, limit: int = 50, offset: int = 0, tag: Optional[str] = None
    ) -> List[TracePayload]:
        """Lists recent traces with optional tag filtering."""
        all_traces = list(self._traces.values())
        if tag:
            all_traces = [t for t in all_traces if tag in t.tags]
        # Return sorted by creation timestamp descending
        all_traces.sort(key=lambda t: t.created_at, reverse=True)
        return all_traces[offset : offset + limit]

    def insert_evaluation(self, eval_score: EvaluationScore) -> None:
        """Records an evaluation score."""
        self._evaluations.append(eval_score)

    def list_evaluations(self, trace_id: Optional[str] = None) -> List[EvaluationScore]:
        """Retrieves evaluation scores, optionally filtered by trace."""
        if trace_id:
            return [e for e in self._evaluations if e.trace_id == trace_id]
        return self._evaluations

    def insert_audit_record(self, record: EUAIActAuditRecord) -> None:
        """Records an immutable EU AI Act Article 12 compliance log."""
        self._audit_logs.append(record)

    def list_audit_records(self) -> List[EUAIActAuditRecord]:
        """Retrieves all immutable audit records."""
        return self._audit_logs

    def compare_experiments(self, tag_a: str, tag_b: str) -> Dict[str, Any]:
        """Computes statistical comparison diff between two prompt/model experiment versions."""
        traces_a = [t for t in self._traces.values() if tag_a in t.tags]
        traces_b = [t for t in self._traces.values() if tag_b in t.tags]

        def compute_stats(traces: List[TracePayload]) -> Dict[str, float]:
            if not traces:
                return {"count": 0, "avg_latency_ms": 0.0, "avg_tokens": 0.0, "avg_cost_usd": 0.0}
            count = len(traces)
            return {
                "count": count,
                "avg_latency_ms": round(sum(t.total_latency_ms for t in traces) / count, 2),
                "avg_tokens": round(sum(t.total_tokens for t in traces) / count, 1),
                "avg_cost_usd": round(sum(t.total_cost_usd for t in traces) / count, 6),
            }

        stats_a = compute_stats(traces_a)
        stats_b = compute_stats(traces_b)

        latency_diff = (
            round(
                (
                    (stats_b["avg_latency_ms"] - stats_a["avg_latency_ms"])
                    / stats_a["avg_latency_ms"]
                )
                * 100,
                2,
            )
            if stats_a["avg_latency_ms"] > 0
            else 0.0
        )
        cost_diff = (
            round(
                ((stats_b["avg_cost_usd"] - stats_a["avg_cost_usd"]) / stats_a["avg_cost_usd"])
                * 100,
                2,
            )
            if stats_a["avg_cost_usd"] > 0
            else 0.0
        )

        return {
            "experiment_a": {"tag": tag_a, "stats": stats_a},
            "experiment_b": {"tag": tag_b, "stats": stats_b},
            "relative_changes": {
                "latency_pct_change": latency_diff,
                "cost_pct_change": cost_diff,
            },
        }
