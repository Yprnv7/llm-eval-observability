"""Tests for the FastAPI REST API and EU AI Act Article 12 compliance endpoints."""

import pytest
from fastapi.testclient import TestClient

from server.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


def test_ui_endpoint(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "LLM Eval & Observability" in res.text


def test_trace_ingestion_and_retrieval(client):
    trace_payload = {
        "trace_id": "tr_test_101",
        "tags": ["prod", "v1.0"],
        "spans": [
            {
                "span_id": "sp_101_1",
                "trace_id": "tr_test_101",
                "name": "rag_completion",
                "span_type": "llm",
                "model_id": "gpt-4o-mini",
                "tokens_prompt": 150,
                "tokens_completion": 45,
                "total_tokens": 195,
                "cost_usd": 0.0003,
                "latency_ms": 28.5,
                "inputs": {"args": ["How to optimize CDC?"]},
                "outputs": {"result": "Use batch commits and lsn deduplication."},
            }
        ],
        "total_tokens": 195,
        "total_cost_usd": 0.0003,
        "total_latency_ms": 28.5,
    }

    # Ingest
    res = client.post("/v1/traces", json=trace_payload)
    assert res.status_code == 200
    assert res.json()["status"] == "ingested"

    # Retrieve
    res_get = client.get("/v1/traces/tr_test_101")
    assert res_get.status_code == 200
    data = res_get.json()
    assert data["trace_id"] == "tr_test_101"
    assert len(data["spans"]) == 1


def test_experiment_diff_endpoint(client):
    # Ingest two traces with different tags
    for tag, latency in [("v1-baseline", 50.0), ("v2-candidate", 25.0)]:
        client.post(
            "/v1/traces",
            json={
                "trace_id": f"tr_{tag}",
                "tags": [tag],
                "spans": [],
                "total_tokens": 100,
                "total_cost_usd": 0.0001,
                "total_latency_ms": latency,
            },
        )

    res = client.get("/v1/experiments/diff?tag_a=v1-baseline&tag_b=v2-candidate")
    assert res.status_code == 200
    data = res.json()
    assert data["relative_changes"]["latency_pct_change"] == -50.0


def test_eu_ai_act_audit_logging(client):
    res = client.get("/v1/audit/records")
    assert res.status_code == 200
    records = res.json()
    assert len(records) > 0
    first = records[0]
    assert "prompt_sha256" in first
    assert "signature" in first
    assert first["model_id"] is not None


def test_calibrate_judge_endpoint(client):
    res = client.post("/v1/eval/calibrate")
    assert res.status_code == 200
    data = res.json()
    assert "cohens_kappa" in data
    assert data["cohens_kappa"] > 0.70
    assert "confusion_matrix" in data
