import math

import pytest

from retrieval_bench.metrics import (
    median,
    ndcg_at_k,
    percentile,
    recall_at_k,
    recall_vs_qrels,
    rrf,
)


def test_recall_at_k_counts_overlap_of_top_k() -> None:
    assert recall_at_k(["a", "b", "c", "x"], ["a", "c", "d", "e"], 4) == 0.5
    assert recall_at_k(["a", "b"], ["b", "a"], 2) == 1.0
    # only the first k of each list count
    assert recall_at_k(["x", "a"], ["a", "b"], 1) == 0.0


def test_recall_at_k_rejects_bad_k() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)


def test_recall_vs_qrels_ignores_zero_grades() -> None:
    rels = {"a": 1, "b": 0, "c": 2}
    assert recall_vs_qrels(["a", "b", "z"], rels, 3) == 0.5
    assert recall_vs_qrels(["z"], {"b": 0}, 1) == 0.0


def test_ndcg_hand_computed() -> None:
    # retrieved: rel 2 at rank 1, rel 0 at rank 2, rel 1 at rank 3
    rels = {"a": 2, "c": 1}
    dcg = 2 / math.log2(2) + 0 + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b", "c"], rels, 3) == pytest.approx(dcg / idcg)


def test_ndcg_perfect_and_empty() -> None:
    assert ndcg_at_k(["a", "c"], {"a": 2, "c": 1}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["a"], {}, 10) == 0.0


def test_rrf_hand_computed() -> None:
    # k=60: a = 1/61 + 1/62, b = 1/62, c = 1/61 + 1/63... check ordering and values
    fused = rrf([["a", "b"], ["c", "a"]], k=60)
    scores = {"a": 1 / 61 + 1 / 62, "b": 1 / 62, "c": 1 / 61}
    assert fused == sorted(scores, key=lambda d: -scores[d])
    assert fused[0] == "a"


def test_rrf_ties_break_on_first_appearance_and_limit() -> None:
    assert rrf([["x"], ["y"]], k=60) == ["x", "y"]
    assert rrf([["a", "b", "c"]], limit=2) == ["a", "b"]


def test_percentile_and_median() -> None:
    sample = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(sample, 50) == 3.0
    assert percentile(sample, 95) == 5.0
    assert percentile(sample, 0) == 1.0
    assert median([4.0, 1.0, 3.0, 2.0]) == 2.5
    with pytest.raises(ValueError):
        percentile([], 50)
