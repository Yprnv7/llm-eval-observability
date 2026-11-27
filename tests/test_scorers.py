"""Tests for Faithfulness, Relevance, Recall, and SQL Equivalence scorers."""

from server.scorers import (
    AnswerRelevanceScorer,
    ContextRecallScorer,
    FaithfulnessScorer,
    SQLEquivalenceScorer,
)


def test_faithfulness_scorer_grounded_vs_hallucinated():
    scorer = FaithfulnessScorer()
    context = ["Postgres CDC Lakehouse uses Debezium to stream transaction logs into DuckDB."]

    # Grounded answer
    res_grounded = scorer.score(
        answer="Debezium streams transaction logs into DuckDB in the Postgres CDC Lakehouse.",
        context=context,
    )
    assert res_grounded["passed"] is True
    assert res_grounded["score"] >= 0.80

    # Hallucinated answer
    res_hallucinated = scorer.score(
        answer="The system runs on AWS Redshift in Singapore with manual nightly CSV exports.",
        context=context,
    )
    assert res_hallucinated["passed"] is False
    assert res_hallucinated["score"] < 0.50


def test_answer_relevance_scorer():
    scorer = AnswerRelevanceScorer()
    q = "What is the median commit latency for the CDC pipeline?"

    # Relevant
    res_rel = scorer.score(question=q, answer="The median commit latency is 0.683 ms.")
    assert res_rel["passed"] is True
    assert res_rel["score"] > 0.40

    # Irrelevant
    res_irrel = scorer.score(question=q, answer="The weather in Dublin is rainy.")
    assert res_irrel["passed"] is False


def test_context_recall_scorer():
    scorer = ContextRecallScorer()
    ground_truth = "Kafka Streams computes rolling Z-scores using RocksDB state stores."

    # High recall
    res_pass = scorer.score(
        ground_truth=ground_truth,
        context=["Kafka Streams state stores run on RocksDB and compute rolling Z-scores."],
    )
    assert res_pass["passed"] is True

    # Low recall
    res_fail = scorer.score(
        ground_truth=ground_truth,
        context=["Apache Spark batch jobs run on hourly schedules."],
    )
    assert res_fail["passed"] is False


def test_sql_equivalence_scorer():
    scorer = SQLEquivalenceScorer()
    gold = "SELECT customer_id, SUM(amount_eur) FROM fct_orders GROUP BY customer_id;"
    cand_good = (
        "SELECT customer_id, ROUND(SUM(amount_eur), 2) FROM fct_orders GROUP BY customer_id;"
    )
    cand_bad = "SELECT order_id FROM fct_orders LIMIT 5;"

    res_good = scorer.score(candidate_sql=cand_good, gold_sql=gold)
    assert res_good["passed"] is True

    res_bad = scorer.score(candidate_sql=cand_bad, gold_sql=gold)
    assert res_bad["passed"] is False
