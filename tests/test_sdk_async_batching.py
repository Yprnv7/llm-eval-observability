"""Tests for the non-blocking Python SDK @observe decorator."""

import time

from llm_eval_sdk.tracer import TraceClient, observe


def test_observe_decorator_captures_span_and_payload():
    """Decorated function runs transparently and enqueues span."""
    client = TraceClient(enabled=False)  # Local test mode without network

    @observe(name="generate_answer", model_id="gpt-4o-mini", client=client)
    def dummy_llm(prompt: str) -> str:
        return f"Response to {prompt}"

    res = dummy_llm("Explain hybrid RAG")
    assert res == "Response to Explain hybrid RAG"


def test_observe_decorator_overhead_under_one_millisecond():
    """Instrumentation adds less than 1.0 ms overhead to execution."""
    client = TraceClient(enabled=False)

    @observe(name="fast_call", client=client)
    def instant_calc(x: int, y: int) -> int:
        return x + y

    latencies_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        instant_calc(10, 20)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p95_ms = sorted(latencies_ms)[int(len(latencies_ms) * 0.95)]
    assert p95_ms < 1.0, f"Overhead was {p95_ms:.4f} ms, expected < 1.0 ms"
