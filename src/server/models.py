"""Data models for LLM Traces, Spans, Evaluation Scores, and EU AI Act Audit Records."""

from __future__ import annotations

import datetime
import hashlib
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SpanPayload(BaseModel):
    """Individual span representing an LLM call, retrieval, or tool execution."""

    span_id: str
    trace_id: str
    parent_span_id: Optional[str] = None
    name: str
    span_type: str = Field("llm", description="'llm', 'retrieval', 'tool', 'agent'")
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    prompt_template: Optional[str] = None
    prompt_sha256: Optional[str] = None
    model_id: Optional[str] = None
    temperature: Optional[float] = None
    tokens_prompt: int = 0
    tokens_completion: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    start_time: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    end_time: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TracePayload(BaseModel):
    """Top-level execution trace containing hierarchical spans."""

    trace_id: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    spans: List[SpanPayload] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    status: str = "success"
    created_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )


class EvaluationScore(BaseModel):
    """Scoring result from an automated judge or human reviewer."""

    evaluation_id: str
    trace_id: str
    metric_name: str  # 'faithfulness', 'answer_relevance', 'context_recall', 'sql_equivalence'
    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    judge_model: str
    rationale: str
    human_ground_truth: Optional[float] = None
    evaluated_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )


class EUAIActAuditRecord(BaseModel):
    """EU AI Act Article 12 compliant immutable logging record."""

    audit_id: str
    trace_id: str
    model_id: str
    prompt_sha256: str
    system_fingerprint: str
    temperature: float
    evaluated_faithfulness: Optional[float] = None
    evaluated_relevance: Optional[float] = None
    timestamp: str
    signature: str

    @classmethod
    def generate(
        cls,
        audit_id: str,
        trace_id: str,
        model_id: str,
        prompt: str,
        temperature: float,
        system_fingerprint: str = "v1-prod",
        faithfulness: Optional[float] = None,
        relevance: Optional[float] = None,
    ) -> EUAIActAuditRecord:
        """Constructs an audit record with cryptographic hash integrity."""
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        sig_raw = f"{trace_id}:{model_id}:{prompt_hash}:{ts}"
        signature = hashlib.sha256(sig_raw.encode()).hexdigest()
        return cls(
            audit_id=audit_id,
            trace_id=trace_id,
            model_id=model_id,
            prompt_sha256=prompt_hash,
            system_fingerprint=system_fingerprint,
            temperature=temperature,
            evaluated_faithfulness=faithfulness,
            evaluated_relevance=relevance,
            timestamp=ts,
            signature=signature,
        )
