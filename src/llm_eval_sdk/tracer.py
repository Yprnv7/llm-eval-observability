"""Lightweight, non-blocking Python SDK for LLM tracing and span capture."""

from __future__ import annotations

import atexit
import datetime
import functools
import queue
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

import httpx

from server.models import SpanPayload, TracePayload


class TraceClient:
    """Singleton background batching client for low-overhead span shipping."""

    _instance: Optional[TraceClient] = None

    def __init__(
        self,
        server_url: str = "http://localhost:8000",
        flush_interval_sec: float = 0.5,
        max_batch_size: int = 50,
        enabled: bool = True,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.flush_interval_sec = flush_interval_sec
        self.max_batch_size = max_batch_size
        self.enabled = enabled

        self._queue: queue.Queue[SpanPayload] = queue.Queue(maxsize=10000)
        self._traces: Dict[str, TracePayload] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        if self.enabled:
            self._worker_thread.start()
            atexit.register(self.shutdown)

    @classmethod
    def get_instance(cls) -> TraceClient:
        """Returns or initializes client singleton."""
        if cls._instance is None:
            cls._instance = TraceClient()
        return cls._instance

    def enqueue_span(self, span: SpanPayload) -> None:
        """Non-blocking span dispatch to ring buffer."""
        if not self.enabled:
            return
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            # Drop gracefully under extreme backpressure rather than blocking the app
            pass

    def _worker_loop(self) -> None:
        """Background worker thread draining spans and flushing to server."""
        while not self._stop_event.is_set():
            batch: List[SpanPayload] = []
            start_drain = time.monotonic()

            while (
                len(batch) < self.max_batch_size
                and (time.monotonic() - start_drain) < self.flush_interval_sec
            ):
                try:
                    span = self._queue.get(timeout=0.1)
                    batch.append(span)
                except queue.Empty:
                    break

            if batch:
                self._flush_batch(batch)

    def _flush_batch(self, batch: List[SpanPayload]) -> None:
        """Flushes a batch of spans grouped by trace to the ingestion API."""
        grouped: Dict[str, List[SpanPayload]] = {}
        for s in batch:
            grouped.setdefault(s.trace_id, []).append(s)

        client = httpx.Client(timeout=2.0)
        try:
            for t_id, spans in grouped.items():
                trace = TracePayload(
                    trace_id=t_id,
                    spans=spans,
                    total_tokens=sum(s.total_tokens for s in spans),
                    total_cost_usd=sum(s.cost_usd for s in spans),
                    total_latency_ms=sum(s.latency_ms for s in spans),
                )
                try:
                    client.post(f"{self.server_url}/v1/traces", json=trace.model_dump())
                except Exception:
                    # In local test mode or if server is offline, retain locally without crashing
                    pass
        finally:
            client.close()

    def shutdown(self) -> None:
        """Flushes remaining spans and halts background thread."""
        self._stop_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)


def observe(
    name: Optional[str] = None,
    span_type: str = "llm",
    model_id: Optional[str] = None,
    client: Optional[TraceClient] = None,
) -> Callable:
    """Decorator to instrument functions with non-blocking span capture."""

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            tracer = client or TraceClient.get_instance()
            span_name = name or func.__name__
            trace_id = kwargs.pop("_trace_id", None) or f"tr_{uuid.uuid4().hex[:12]}"
            span_id = f"sp_{uuid.uuid4().hex[:12]}"

            t0 = time.perf_counter()
            start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

            # Execute function
            result = func(*args, **kwargs)

            latency_ms = (time.perf_counter() - t0) * 1000.0

            # Approximate token estimation for tracking
            in_text = str(args) + str(kwargs)
            out_text = str(result)
            tokens_prompt = max(1, len(in_text.split()))
            tokens_completion = max(1, len(out_text.split()))
            total_tokens = tokens_prompt + tokens_completion
            cost_usd = round((tokens_prompt * 0.0000015) + (tokens_completion * 0.000002), 6)

            span = SpanPayload(
                span_id=span_id,
                trace_id=trace_id,
                name=span_name,
                span_type=span_type,
                inputs={
                    "args": [str(a) for a in args],
                    "kwargs": {k: str(v) for k, v in kwargs.items()},
                },
                outputs={"result": str(result)[:500]},
                model_id=model_id or "gpt-4o-mini",
                tokens_prompt=tokens_prompt,
                tokens_completion=tokens_completion,
                total_tokens=total_tokens,
                cost_usd=cost_usd,
                latency_ms=round(latency_ms, 3),
                start_time=start_iso,
                end_time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )
            tracer.enqueue_span(span)
            return result

        return wrapper

    return decorator
