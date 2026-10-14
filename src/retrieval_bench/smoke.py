"""A small end-to-end check against every engine: clustered synthetic vectors, random
word texts, no model download. CI runs it on each push; it proves the adapters,
filters, BM25 and hybrid paths work, not how fast anything is."""

from __future__ import annotations

import numpy as np

from .bench import recall_vs_truth
from .engines import make
from .engines.base import Engine, Query
from .engines.opensearch import OpenSearchEngine
from .engines.pgvector import PgVector
from .experiments import buckets_for
from .truth import exact_topk

MIN_RECALL = 0.9
MITIGATED = {
    "pgvector-hnsw": "relaxed",
    "pgvector-ivfflat": "relaxed",
    "opensearch-hnsw": "efficient",
}


def _data(n: int, nq: int, dim: int) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(32, dim))
    vecs = centres[rng.integers(0, 32, n)] + 0.35 * rng.normal(size=(n, dim))
    qs = centres[rng.integers(0, 32, nq)] + 0.35 * rng.normal(size=(nq, dim))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    vocab = [f"w{i}" for i in range(400)]
    texts = [" ".join(rng.choice(vocab, 30)) for _ in range(n)]
    qtexts = [" ".join(rng.choice(vocab, 4)) for _ in range(nq)]
    return vecs.astype(np.float32), qs.astype(np.float32), texts, qtexts


def run(n: int = 3000, nq: int = 100, dim: int = 64) -> None:
    vecs, qs, texts, qtexts = _data(n, nq, dim)
    buckets = buckets_for([f"doc-{i}" for i in range(n)])
    truth = exact_topk(vecs, qs, 10)
    ftruth = exact_topk(vecs, qs, 10, mask=buckets < 10)
    checks: list[tuple[str, float]] = []

    adapters: list[Engine] = [
        PgVector("hnsw", "smoke_hnsw"),
        PgVector("ivfflat", "smoke_ivfflat", lists=8),
        make("qdrant-hnsw", "smoke"),
        make("opensearch-hnsw", "smoke"),
    ]
    for e in adapters:
        e.build(vecs, buckets, texts)
        wide = Query(qs[0], k=10, ef=200, probes=8)
        got = [e.search(Query(v, k=10, ef=200, probes=8)) for v in qs]
        checks.append((f"{e.name} recall@10", recall_vs_truth(got, truth, 10)))
        # the mitigated strategy: post-filtering is expected to fail this check
        strategy = MITIGATED.get(e.name, "default")
        got = [
            e.search(Query(v, k=10, ef=wide.ef, probes=8, bucket_lt=10, strategy=strategy))
            for v in qs
        ]
        checks.append((f"{e.name} filtered 10% ({strategy})", recall_vs_truth(got, ftruth, 10)))
        if isinstance(e, PgVector) and e.index == "hnsw":
            hits = sum(bool(e.fts(t, 10)) for t in qtexts) / nq
            checks.append(("postgres full-text returns hits", hits))
        if isinstance(e, OpenSearchEngine):
            e.ensure_rrf_pipeline()
            checks.append(
                ("opensearch bm25 returns hits", sum(bool(e.bm25(t, 10)) for t in qtexts) / nq)
            )
            hy = [e.hybrid(t, v, 10, 50) for t, v in zip(qtexts, qs, strict=True)]
            checks.append(("opensearch hybrid returns 10", sum(len(h) == 10 for h in hy) / nq))
        e.drop()
        e.close()

    failed = False
    for label, value in checks:
        ok = value >= MIN_RECALL
        failed |= not ok
        print(f"{'ok  ' if ok else 'FAIL'} {label:45} {value:.3f}")
    if failed:
        raise SystemExit(1)
