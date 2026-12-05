import numpy as np

from ragdoc.metrics import compare, evaluate, ndcg_at_k, rrf

QRELS = {"1": {"a": 2, "b": 1}, "2": {"c": 2}}


def test_perfect_ranking():
    perfect = {q: {p: float(s) for p, s in rel.items()} for q, rel in QRELS.items()}
    scores = evaluate(perfect, QRELS)
    assert np.allclose(scores.mean(), 1.0)


def test_ndcg_order_matters():
    assert ndcg_at_k(["a", "b"], QRELS["1"]) > ndcg_at_k(["b", "a"], QRELS["1"])


def test_rrf_rewards_agreement():
    run1 = {"1": {"a": 3.0, "b": 2.0, "x": 1.0}}
    run2 = {"1": {"b": 9.0, "a": 8.0, "y": 7.0}}
    fused = rrf(run1, run2)["1"]
    assert set(list(fused)[:2]) == {"a", "b"}  # ranked high by both
    assert np.isclose(fused["a"], 1 / 61 + 1 / 62)


def test_compare_identical_pipelines():
    scores = evaluate({"1": {"a": 1.0}, "2": {"c": 1.0}}, QRELS)
    result = compare(scores, scores)
    assert result["B - A"] == 0 and not result["significant"]
