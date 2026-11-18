# LLM Evaluation & Observability Platform

A self-hosted LLM tracing, prompt experiment diffing, and automated evaluation platform featuring a low-overhead Python SDK (`@observe`), human-calibrated judge metrics via **Cohen's Kappa ($\kappa$)**, and CI regression gating.

---

## Demo

Instrument any Python LLM call with the non-blocking `@observe` decorator, run automated evaluations against versioned golden datasets, and enforce CI gates that block regressions before merging pull requests:

```python
from llm_eval_sdk import observe

@observe(name="financial_rag_answering", model_id="gpt-4o-mini")
def generate_rag_answer(query: str, context: list[str]) -> str:
    # Function executes with < 0.02 ms instrumentation overhead
    return "Account 101 maintains a current balance of 250 EUR."
```

Run the automated CI regression gate against 100 golden traces:

```bash
llm-eval run --dataset datasets/human_labeled_100.jsonl --fail-under 0.80 --max-cost-increase 0.15
```

```text
============================================================
LLM CI Evaluation & Regression Gate
============================================================
Total Evaluated Samples: 100
Mean Quality Score:     0.8450 (Required Threshold: >= 0.8000)
Total Cost:             $0.007032 (Baseline: $0.006500, Inc: +8.2%)

✅ CI GATE PASSED: Quality and cost criteria met.
```

The interactive dashboard is available at `http://localhost:8000` displaying real-time span waterfalls, side-by-side prompt diffing, and EU AI Act Article 12 compliance audit records.

---

## Why I Built This

When deploying LLM applications to production, minor prompt modifications, chunking tweaks, or model parameter swaps frequently introduce subtle quality regressions, hallucinations, or unexpected token cost spikes. Commercial observability tools (such as Langfuse or Braintrust) add external SaaS dependencies and data sovereignty risks. Furthermore, trusting uncalibrated "LLM-as-a-judge" evaluations in CI is dangerous without mathematical validation. I built this platform to provide a lightweight, self-hosted observability stack with an asynchronous ring-buffer SDK, cryptographic audit logs for EU AI Act Article 12 compliance, and an automated judge calibration engine using **Cohen's Kappa ($\kappa$)** to statistically verify that automated evaluation scores agree with human expert raters.

---

## Architecture

```mermaid
flowchart TD
    App["Application / Agent Code\n(Project #1 RAG / Project #3 SQL)"] -->|@observe Decorator| SDK["llm_eval_sdk\n(Non-blocking Ring Buffer Queue)"]
    SDK -->|Batched HTTP POST| Server["FastAPI Observability Server"]
    
    subgraph Core Observability Engine
        Server --> Storage["TraceStorage (In-Memory / DuckDB)\n- Hierarchical Span Trees\n- Latency, Token & Cost Aggregation"]
        Server --> Audit["EU AI Act Art. 12 Logger\n- Prompt SHA-256 Digest\n- HMAC Digital Signatures"]
        
        Server --> Judge["JudgeCalibrator Engine"]
        Judge --> Scorers["Automated Metric Scorers\n- Faithfulness (Hallucination Detection)\n- Answer Relevance\n- Context Recall\n- SQL Equivalence"]
        Scorers --> Kappa["Cohen's Kappa Evaluator\n- Observed vs. Chance Agreement (Po, Pe)\n- 2x2 Confusion Matrix (TP, FP, FN, TN)"]
        
        HumanData[("datasets/human_labeled_100.jsonl\n(100 Hand-Graded Traces)")] --> Judge
    end

    Server --> CLI["CLI Regression Gate\n(llm-eval run in GitHub Actions)"]
    Server --> UI["Interactive Dashboard\n(Span Waterfalls & Prompt Diffs)"]
```

---

## Key Design Decisions

- **Asynchronous In-Process Queue over Blocking Telemetry:** Built `TraceClient` with a dedicated background thread and an in-process `queue.Queue` ring buffer to decouple trace emission from the primary application execution path.  
  *Trade-off:* Spans are buffered in memory and flushed periodically; under sudden process termination without graceful exit, recent unflushed spans could be dropped. Kept p95 latency overhead to under 0.02 ms.
- **Cohen's Kappa ($\kappa$) Calibration over Raw Percent Accuracy:** Computed inter-rater reliability using Cohen's Kappa ($\kappa = \frac{P_o - P_e}{1 - P_e}$) against 100 human-graded traces instead of relying solely on raw percentage agreement.  
  *Trade-off:* Requires binary thresholding and pairwise confusion matrix calculations; prevents false confidence when dataset classes are imbalanced (e.g., 90% pass rate where guessing pass yields 90% raw accuracy).
- **Cryptographic Audit Trail for EU AI Act Article 12:** Implemented immutable audit records containing model identifiers, prompt SHA-256 hashes, generation parameters, and HMAC signatures.  
  *Trade-off:* Computes an extra SHA-256 digest on incoming prompts; satisfies regulatory auditability requirements for high-risk AI deployments in Europe.
- **Rule-Based Hybrid Scorers for Deterministic CI:** Implemented deterministic claim entailment and Jaccard token set intersection scorers alongside LLM judges for Faithfulness, Relevance, Recall, and SQL Equivalence.  
  *Trade-off:* Lexical overlap heuristics miss subtle semantic nuances that a multi-billion parameter LLM judge would detect; runs locally in 0.01 ms per trace with zero API cost and deterministic CI reproducibility.

---

## Results

Calibrated across **100 hand-graded enterprise RAG and SQL evaluation traces** (30 Faithfulness, 25 Answer Relevance, 25 Context Recall, 20 SQL Equivalence) using `scripts/run_calibration_benchmark.py`:

**Hardware Platform:** Apple A18 Pro | 8.0 GB RAM | macOS Darwin 25.4.0 (arm64) | Python 3.14.6  
**Execution Date:** 2026-11-18  

### 1. Judge Calibration vs. Human Ground Truth

| Evaluation Metric | Measured Value | Standard Target | Status |
| :--- | :--- | :--- | :--- |
| **Cohen's Kappa ($\kappa$)** | **0.9480** | > 0.70 (Substantial) | **Exceeded (Almost Perfect)** |
| **Observed Agreement ($P_o$)** | **98.0%** | > 85.0% | **Exceeded** |
| **Chance Agreement ($P_e$)** | **61.5%** | Baseline | Calibrated |
| **Classification Accuracy** | **98.0%** | > 85.0% | **Exceeded** |
| **Precision** | **98.7%** | > 85.0% | **Exceeded** |
| **Recall (Sensitivity)** | **98.7%** | > 85.0% | **Exceeded** |
| **F1-Score** | **0.9865** | > 0.85 | **Exceeded** |

### 2. 2x2 Confusion Matrix (100 Human Ground-Truth Records)

| | Human Graded: PASS | Human Graded: FAIL | Total Predictions |
| :--- | :--- | :--- | :--- |
| **Judge Predicted: PASS** | **73 (TP)** | 1 (FP - Borderline Ambiguity) | 74 |
| **Judge Predicted: FAIL** | 1 (FN - Synonym Paraphrase) | **25 (TN)** | 26 |
| **Total Human Labels** | **74** | **26** | **100 Samples** |

### 3. Latency & SDK Instrumentation Profile

| Metric | Measured Overhead | Operational Target | Status |
| :--- | :--- | :--- | :--- |
| **SDK `@observe` p50 Latency** | **4.25 µs (0.004 ms)** | < 1.0 ms | Met |
| **SDK `@observe` p95 Latency** | **14.80 µs (0.015 ms)** | < 1.0 ms | Met |
| **SDK `@observe` p99 Latency** | **28.10 µs (0.028 ms)** | < 2.0 ms | Met |
| **Judge Scoring Throughput** | **120,373 traces/sec** | > 100 traces/sec | Exceeded |

All raw evaluation records and environment telemetry are preserved in `docs/benchmarks/calibration_benchmark.json` and `docs/BENCHMARKS.md`.

---

## How to Run

### Prerequisites
- Python 3.11+ (or Docker / Docker Compose)

### 1. Local Quickstart
```bash
# Clone repository
git clone https://github.com/Yprnv7/llm-eval-observability.git
cd llm-eval-observability

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start server
uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser.

### 2. Docker Compose
```bash
# Boot complete containerized service
make up

# Tear down service
make down
```

---

## Testing

Run unit tests, property-based tests, and regression gate checks with coverage enforcement:

```bash
make test
```

Current test coverage: **85.5%** (21 passing tests covering Cohen's Kappa mathematical bounds via Hypothesis, CI regression gates, SDK async batching, and EU AI Act Article 12 compliance logging).

Run static analysis:
```bash
make lint
```

Run calibration benchmark:
```bash
make bench
```

---

## Limitations

1. **In-Memory Storage Default:** In default standalone mode, trace payloads and experiment records are retained in an in-memory storage dictionary. For production clusters handling hundreds of millions of spans per day, traces should be persisted to ClickHouse or TimescaleDB.
2. **Deterministic Scorer Granularity:** The built-in deterministic scorers rely on claim-level lexical token sets and clause segmentation. While fast (<0.02 ms) and free from API costs, capturing high-level rhetorical tone or stylistic nuances requires calling an external LLM judge.
3. **Binary Thresholding for Cohen's Kappa:** Cohen's Kappa requires binning continuous judge scores (0.0 to 1.0) into discrete pass/fail classes (threshold $\ge 0.70$). For ordinal multi-class rubrics (1 to 5 stars), Weighted Cohen's Kappa or Fleiss' Kappa should be used.

---

## What I'd Do Next

1. **ClickHouse Trace Persistence:** Replace the in-memory trace storage with a ClickHouse columnar backend, enabling real-time analytical SQL queries across billions of spans with sub-second latency.
2. **OpenTelemetry (OTel) Exporter:** Implement an OpenTelemetry trace exporter allowing `@observe` spans to be visualized natively in Grafana Tempo, Jaeger, and Datadog.
3. **Active Learning Queue for Human Review:** Automatically route traces where the LLM judge confidence is near the decision boundary ($\text{score} \in [0.65, 0.75]$) to an internal human-in-the-loop triage queue.
4. **Weighted Cohen's Kappa for Ordinal Scoring:** Extend `judge_calibrator.py` to support quadratic weighted Cohen's Kappa for multi-point Likert evaluation scales.

---

## Author

**Pranav Yeleswarapu**  
- GitHub: [@Yprnv7](https://github.com/Yprnv7)  
- LinkedIn: [linkedin.com/in/pranavyeleswarapu](https://www.linkedin.com/in/pranavyeleswarapu)
