import numpy as np

from retrieval_bench.truth import exact_topk


def test_exact_topk_matches_full_sort_across_chunks() -> None:
    rng = np.random.default_rng(7)
    corpus = rng.normal(size=(257, 8)).astype(np.float32)
    queries = rng.normal(size=(5, 8)).astype(np.float32)
    got = exact_topk(corpus, queries, k=10, chunk=50)
    want = np.argsort(-(queries @ corpus.T), axis=1)[:, :10]
    assert np.array_equal(got, want)


def test_exact_topk_hand_case() -> None:
    corpus = np.array([[1, 0], [0, 1], [0.6, 0.8], [-1, 0]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    # inner products: 1.0, 0.0, 0.6, -1.0
    assert exact_topk(corpus, query, k=3).tolist() == [[0, 2, 1]]


def test_exact_topk_mask_and_short_results() -> None:
    corpus = np.array([[1, 0], [0, 1], [0.6, 0.8], [-1, 0]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    mask = np.array([False, True, False, True])
    # only rows 1 and 3 pass; the third slot has nothing to fill it
    assert exact_topk(corpus, query, k=3, mask=mask, chunk=2).tolist() == [[1, 3, -1]]
