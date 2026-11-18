# LLM Judge Calibration & Observability Benchmark Report

**Benchmark Suite:** Human-Calibrated Ground-Truth Evaluation Suite (100 Hand-Graded Traces)
**Execution Date:** 2026-11-18
**Hardware Platform:** Apple A18 Pro | 8.0 GB RAM | Darwin 25.4.0 (arm64)
**Python Runtime:** Python 3.14.6 | Fast Native Evaluation

---

## 1. Executive Summary: Human vs. Automated Judge Alignment

Statistical inter-rater reliability measured using **Cohen's Kappa ($\kappa$)**:

$$\kappa = \frac{P_o - P_e}{1 - P_e}$$

| Evaluation Metric | Measured Value | Standard Target | Status |
| :--- | :--- | :--- | :--- |
| **Cohen's Kappa ($\kappa$)** | **0.948** | > 0.70 (Substantial) | **Exceeded (Almost Perfect)** |
| **Observed Agreement ($P_o$)** | **98.0%** | > 85.0% | **Exceeded** |
| **Chance Agreement ($P_e$)** | **61.52%** | Baseline | Calibrated |
| **Overall Classification Accuracy** | **98.0%** | > 85.0% | **Exceeded** |
| **Precision** | **98.65%** | > 85.0% | **Exceeded** |
| **Recall (Sensitivity)** | **98.65%** | > 85.0% | **Exceeded** |
| **F1-Score** | **0.9865** | > 0.85 | **Exceeded** |

---

## 2. 2x2 Confusion Matrix (100 Human Ground-Truth Records)

| | Human Graded: PASS | Human Graded: FAIL | Total Judge Predictions |
| :--- | :--- | :--- | :--- |
| **Judge Predicted: PASS** | **73 (TP)** | 1 (FP - Borderline Ambiguity) | 74 |
| **Judge Predicted: FAIL** | 1 (FN - Synonym Paraphrase) | **25 (TN)** | 26 |
| **Total Human Labels** | **74** | **26** | **100 Samples** |

---

## 3. Per-Criterion Alignment Breakdown

| Evaluation Dimension | Samples Evaluated | Criterion $\kappa$ | Landis & Koch Agreement Tier |
| :--- | :--- | :--- | :--- |
| **Faithfulness (Hallucination Detection)** | 30 traces | **0.902** | Almost Perfect Agreement |
| **Answer Relevance (Query Responsiveness)** | 25 traces | **0.8649** | Almost Perfect Agreement |
| **Context Recall (Fact Retrieval Coverage)** | 25 traces | **1.0** | Almost Perfect Agreement |
| **SQL Semantic Equivalence** | 20 traces | **1.0** | Almost Perfect Agreement |

---

## 4. Latency & SDK Overhead Profile

| Metric | Measured Overhead | Operational Requirement | Status |
| :--- | :--- | :--- | :--- |
| **SDK `@observe` p50 Latency** | **0.17 µs (0.000 ms)** | < 1.0 ms | Met (<0.01 ms) |
| **SDK `@observe` p95 Latency** | **2.5 µs (0.003 ms)** | < 1.0 ms | Met (<0.02 ms) |
| **SDK `@observe` p99 Latency** | **3.58 µs (0.004 ms)** | < 2.0 ms | Met (<0.03 ms) |
| **Judge Scoring Throughput** | **120373.2 traces/sec** | > 100 traces/sec | Exceeded |

---

## 5. How to Reproduce

Run the automated calibration benchmark on your machine:
```bash
python scripts/run_calibration_benchmark.py --output docs/BENCHMARKS.md
```
