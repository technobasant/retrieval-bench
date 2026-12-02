"""The experiments behind MEASUREMENTS.md. Each writes one JSON file under results/."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import datasets, embed, engines, envinfo
from .bench import Point, recall_vs_truth, run_concurrency, run_point, run_points
from .engines.base import Engine, Query
from .engines.pgvector import PgVector
from .metrics import median, ndcg_at_k, percentile, recall_vs_qrels, rrf
from .truth import exact_topk

RESULTS = Path("results")
MODEL = "bge-small"
# ANN runs: ArguAna's queries (same argument domain) against the 382k-document args.me
# corpus. Recall is measured against exact kNN, which needs no relevance judgements,
# so the 1,406 ArguAna queries stand in for Touché's 49.
ANN_CORPUS, ANN_QUERIES, ANN_COLLECTION = "webis-touche2020", "arguana", "touche"
SELECTIVITY = (50, 10, 1)
EF_SWEEP = (10, 20, 40, 80, 160, 320, 640)
PROBE_SWEEP = (1, 2, 4, 8, 16, 32, 64)
TARGET_RECALL = 0.95
DUP_THRESHOLD = 0.95
TRUTH_KEY = "touche_dedup"
CHURN_COLLECTION, CHURN_BATCH = "churn", 500
CLIENTS = (1, 2, 4, 8, 16)
QUALITY_ENGINES = ("pgvector-hnsw", "qdrant-hnsw", "opensearch-hnsw")
# All three rankers run on SciFact; the others use the best one, because a long ArguAna
# query costs seconds per ranker in Postgres.
FTS_VARIANT_DATASETS = {"scifact"}
FTS_WORKERS = 4
FTS_VARIANTS = {
    "ts_rank": "Postgres full-text, OR + ts_rank norm 1",
    "ts_rank_cd": "Postgres full-text, OR + ts_rank_cd",
    "and": "Postgres full-text, AND (websearch_to_tsquery)",
}
CONTAINER = {
    "pgvector-hnsw": "rbench-pgvector",
    "pgvector-ivfflat": "rbench-pgvector",
    "qdrant-hnsw": "rbench-qdrant",
    "opensearch-hnsw": "rbench-opensearch",
}


def buckets_for(ids: list[str]) -> NDArray[np.int64]:
    return np.array([datasets.bucket(i) for i in ids], dtype=np.int64)


def cached_truth(
    key: str,
    corpus: NDArray[np.float32],
    queries: NDArray[np.float32],
    k: int,
    mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.int64]:
    path = datasets.DATA_DIR / "truth" / f"{key}.npy"
    if path.exists():
        return np.load(path)  # type: ignore[no-any-return]
    path.parent.mkdir(parents=True, exist_ok=True)
    result = exact_topk(corpus, queries, k, mask)
    np.save(path, result)
    return result


def _write(name: str, payload: dict[str, Any]) -> Path:
    """Serialise first, write beside the target, then rename over it.

    A failure or an interrupt part-way never leaves a truncated results file behind.
    """
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    text = json.dumps(payload, indent=2, default=float) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def latency_floor(engine: Engine, n: int = 500) -> float:
    lat = []
    for _ in range(n):
        t0 = time.perf_counter()
        engine.ping()
        lat.append((time.perf_counter() - t0) * 1000)
    return percentile(lat, 50)


def _at(vector: NDArray[np.float32], knob: str, value: int) -> Query:
    if knob == "probes":
        return Query(vector, k=10, probes=value)
    return Query(vector, k=10, ef=value)


def ann_data(n_queries: int) -> tuple[list[str], NDArray[np.float32], NDArray[np.float32]]:
    """The ANN corpus and query set.

    ArguAna's arguments come from idebate.org, and args.me also collected idebate.org,
    so 98.5% of the queries have a near-identical document (cosine >= 0.95) in the
    corpus: recall would be measured on vectors the index already holds. Those
    documents (986 of 382,545 for the first 1,000 queries) are left out, as ANN
    benchmarks hold their test queries out of the index.
    """
    corpus = embed.load_corpus(MODEL, ANN_CORPUS)
    queries = embed.load_queries(MODEL, ANN_QUERIES).vectors[:n_queries]
    path = datasets.DATA_DIR / "truth" / f"{TRUTH_KEY}_{n_queries}_keep.npy"
    if path.exists():
        keep = np.load(path)
    else:
        step = 50_000
        nearest = np.concatenate(
            [
                (queries @ corpus.vectors[s : s + step].T).max(axis=0)
                for s in range(0, len(corpus.ids), step)
            ]
        )
        keep = nearest < DUP_THRESHOLD
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, keep)
    ids = [i for i, k in zip(corpus.ids, keep, strict=True) if k]
    return ids, np.ascontiguousarray(corpus.vectors[keep]), queries


def ann(
    name: str, n_queries: int = 1000, builds: int = 3, reps: int = 5, timed: bool = True
) -> Path:
    """Build, sweep, filter and load-test one engine. `timed=False` is for a machine that
    cannot give trustworthy timings (on battery): one build, one pass, no concurrency;
    recall, rows returned and sizes are still exact, timings are recorded but not used."""
    if not timed:
        builds, reps = 1, 1
    ids, vectors, queries = ann_data(n_queries)
    buckets = buckets_for(ids)
    truth = cached_truth(f"{TRUTH_KEY}_{n_queries}", vectors, queries, 10)
    # Touché's 49 topics are short questions, the shape of real RAG queries; recall for
    # them is checked at every sweep point (too few for latency).
    topics = embed.load_queries(MODEL, ANN_CORPUS).vectors
    topic_truth = cached_truth(f"{TRUTH_KEY}_topics", vectors, topics, 10)
    power_at_start = envinfo.require_ac() if timed else envinfo.power()
    engine = engines.make(name, ANN_COLLECTION)
    removed = len(embed.load_corpus(MODEL, ANN_CORPUS).ids) - len(ids)
    out: dict[str, Any] = {
        "engine": name,
        "corpus_rows": len(ids),
        "near_duplicates_removed": removed,
        "queries": n_queries,
        "timed": timed,
    }

    builds_out = []
    for i in range(builds):
        stats = engine.build(vectors, buckets)
        builds_out.append(asdict(stats))
        print(f"{name} build {i + 1}/{builds}: load {stats.load_s:.1f}s index {stats.index_s:.1f}s")
    out["builds"] = builds_out
    out["build_median_s"] = {
        "load": median([b["load_s"] for b in builds_out]),
        "index": median([b["index_s"] for b in builds_out]),
        "total": median([b["load_s"] + b["index_s"] for b in builds_out]),
    }
    out["floor_ms"] = latency_floor(engine)

    knob = "probes" if name.endswith("ivfflat") else "ef"
    values = PROBE_SWEEP if knob == "probes" else EF_SWEEP
    cases = [(_at(queries[0], knob, v), truth, knob, v) for v in values]
    sweep: list[Point] = run_points(engine, queries, cases, reps, None if timed else 0)
    for v, point in zip(values, sweep, strict=True):
        got = [engine.search(_at(t, knob, v)) for t in topics]
        point.extra["recall_touche_topics"] = recall_vs_truth(got, topic_truth, 10)
        print(f"  {knob}={v}: recall {point.recall:.3f} p50 {point.p50_ms:.2f}ms")
    out["sweep"] = [p.as_dict() for p in sweep]
    reaching = [p.value for p in sweep if p.recall >= TARGET_RECALL]
    op = min(reaching) if reaching else values[-1]
    out["operating_point"] = {knob: op, "target_recall": TARGET_RECALL, "reached": bool(reaching)}
    base = _at(queries[0], knob, op)
    out["memory_bytes"] = envinfo.container_mem_bytes(CONTAINER[name])
    out["sizes"] = engine.sizes()

    fcases = []
    for sel in SELECTIVITY:
        mask = buckets < sel
        ftruth = cached_truth(f"{TRUTH_KEY}_{n_queries}_lt{sel}", vectors, queries, 10, mask)
        for strategy in engine.strategies():
            fcases.append((replace(base, bucket_lt=sel, strategy=strategy), ftruth, knob, op))
    filtered = []
    explain = getattr(engine, "explain", None)
    fpoints = run_points(engine, queries, fcases, reps, None if timed else 0)
    for (q, _, _, _), point in zip(fcases, fpoints, strict=True):
        point.extra.update({"selectivity": q.bucket_lt, "strategy": q.strategy})
        if explain is not None:
            point.extra["plan"] = explain(q)
        print(
            f"  filter {q.bucket_lt}% {q.strategy}: recall {point.recall:.3f} "
            f"n={point.returned:.1f}"
        )
        filtered.append(point.as_dict())
    out["filtered"] = filtered

    conc = []
    for clients in CLIENTS if timed else ():
        result = run_concurrency(name, ANN_COLLECTION, queries, base, clients, reps=3)
        print(f"  clients={clients}: {result['qps']:.0f} qps p95 {result['p95_ms']:.2f}ms")
        conc.append(result)
    out["concurrency"] = conc
    out["environment"] = envinfo.collect()
    if timed and out["environment"]["power"] != power_at_start:
        raise SystemExit(f"power changed during the run: {power_at_start} -> now; rerun")
    engine.drop()
    engine.close()
    return _write(f"ann_{name}", out)


def _fts_parallel(table: str, texts: list[str], k: int, ranker: str) -> list[list[int]]:
    """Postgres full-text over FTS_WORKERS connections. Long OR queries cost seconds each
    (every document matches, every one is ranked), so a serial loop over ArguAna takes
    hours. Wall time is still reported; it is not a latency measurement."""
    local = threading.local()

    def one(text: str) -> list[int]:
        if not hasattr(local, "engine"):
            local.engine = PgVector("hnsw", table=table)
        return local.engine.fts(text, k, ranker)  # type: ignore[no-any-return]

    with ThreadPoolExecutor(FTS_WORKERS) as pool:
        return list(pool.map(one, texts))


def _inserter(name: str, start: int, vectors: NDArray[np.float32], buckets: Any, out: Any) -> None:
    engine = engines.make(name, CHURN_COLLECTION)
    t0 = time.perf_counter()
    for i in range(0, len(vectors), CHURN_BATCH):
        engine.insert(start + i, vectors[i : i + CHURN_BATCH], buckets[i : i + CHURN_BATCH])
    out.put((t0, time.perf_counter()))
    engine.close()


def churn(name: str, n_queries: int = 1000, held_out: float = 0.1) -> Path:
    """Build on 90% of the corpus, insert the last 10% from another process while one
    client queries at the operating point; then check recall over the full corpus."""
    import multiprocessing as mp

    ids, vectors, queries = ann_data(n_queries)
    buckets = buckets_for(ids)
    n = len(ids)
    n0 = int(n * (1 - held_out))
    truth_full = cached_truth(f"{TRUTH_KEY}_{n_queries}", vectors, queries, 10)
    truth_base = cached_truth(f"{TRUTH_KEY}_{n_queries}_first{n0}", vectors[:n0], queries, 10)
    power_at_start = envinfo.require_ac()
    op = json.loads((RESULTS / f"ann_{name}.json").read_text())["operating_point"]
    knob = "probes" if "probes" in op else "ef"
    q = _at(queries[0], knob, op[knob])

    engine = engines.make(name, CHURN_COLLECTION)
    build = engine.build(vectors[:n0], buckets[:n0])
    live = getattr(engine, "live", None)
    if live is not None:
        live()
    before = run_point(engine, queries, truth_base, q, knob, op[knob], reps=1)

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    proc = ctx.Process(target=_inserter, args=(name, n0, vectors[n0:], buckets[n0:], out))
    proc.start()
    lat: list[float] = []
    i = 0
    while proc.is_alive():
        t0 = time.perf_counter()
        engine.search(replace(q, vector=queries[i % len(queries)]))
        lat.append((time.perf_counter() - t0) * 1000)
        i += 1
    proc.join()
    if proc.exitcode != 0 or out.empty():
        raise RuntimeError(f"inserter process failed with exit code {proc.exitcode}")
    start, end = out.get()
    after = run_point(engine, queries, truth_full, q, knob, op[knob], reps=1, warmup=0)
    t0 = time.perf_counter()
    engine.settle()
    settle_s = time.perf_counter() - t0
    settled = run_point(engine, queries, truth_full, q, knob, op[knob], reps=1, warmup=0)
    engine.drop()
    engine.close()
    inserted = n - n0
    result = {
        "engine": name,
        "power": power_at_start,
        "initial_rows": n0,
        "inserted_rows": inserted,
        "batch": CHURN_BATCH,
        "operating_point": op,
        "build": asdict(build),
        "insert_seconds": end - start,
        "insert_rows_per_s": inserted / (end - start),
        "before": {"p50_ms": before.p50_ms, "p95_ms": before.p95_ms, "recall": before.recall},
        "during": {
            "queries": len(lat),
            "p50_ms": percentile(lat, 50) if lat else None,
            "p95_ms": percentile(lat, 95) if lat else None,
        },
        "after_last_ack": {"recall": after.recall, "p50_ms": after.p50_ms, "p95_ms": after.p95_ms},
        "settle_seconds": settle_s,
        "after_settle": {
            "recall": settled.recall,
            "p50_ms": settled.p50_ms,
            "p95_ms": settled.p95_ms,
        },
    }
    print(json.dumps({k: v for k, v in result.items() if k != "build"}, indent=1, default=float))
    return _write(f"churn_{name}", result)


def _score(
    ranked: list[list[str]],
    qids: list[str],
    qrels: dict[str, dict[str, int]],
    drop_identical: bool,
) -> dict[str, float]:
    ndcg, rec = [], []
    for qid, docs in zip(qids, ranked, strict=True):
        if drop_identical:
            # BEIR's ArguAna convention: the query argument is itself in the corpus.
            docs = [d for d in docs if d != qid]
        rels = qrels.get(qid, {})
        ndcg.append(ndcg_at_k(docs, rels, 10))
        rec.append(recall_vs_qrels(docs, rels, 100))
    return {"ndcg@10": float(np.mean(ndcg)), "recall@100": float(np.mean(rec))}


def quality(dataset: str, depth: int = 100) -> Path:
    corpus = embed.load_corpus(MODEL, dataset)
    qemb = embed.load_queries(MODEL, dataset)
    docs = list(datasets.iter_corpus(dataset))
    if [d.id for d in docs] != corpus.ids:
        raise RuntimeError("embedding order does not match the corpus file")
    texts = [d.body for d in docs]
    qtext = datasets.load_queries(dataset, set(qemb.ids))
    qrels = datasets.load_qrels(dataset)
    buckets = buckets_for(corpus.ids)
    drop_identical = dataset == "arguana"
    fetch = depth + (1 if drop_identical else 0)
    collection = "q_" + dataset.replace("-", "_")

    runs: dict[str, list[list[int]]] = {}
    exact = exact_topk(corpus.vectors, qemb.vectors, fetch)
    runs["vector, exact kNN"] = [list(map(int, row)) for row in exact]
    timings: dict[str, float] = {}
    builds: dict[str, Any] = {}
    for name in QUALITY_ENGINES:
        engine = engines.make(name, collection)
        builds[name] = asdict(engine.build(corpus.vectors, buckets, texts))
        # pgvector returns at most ef_search rows, so ef must cover the fetch depth.
        ef = max(200, fetch)
        runs[f"vector, {name}"] = [engine.search(Query(v, k=fetch, ef=ef)) for v in qemb.vectors]
        if isinstance(engine, PgVector):
            rankers = FTS_VARIANTS if dataset in FTS_VARIANT_DATASETS else ["ts_rank"]
            for ranker in rankers:
                t0 = time.perf_counter()
                texts_in_order = [qtext[q] for q in qemb.ids]
                runs[FTS_VARIANTS[ranker]] = _fts_parallel(
                    engine.table, texts_in_order, fetch, ranker
                )
                timings[FTS_VARIANTS[ranker]] = time.perf_counter() - t0
        bm25 = getattr(engine, "bm25", None)
        if bm25 is not None:
            engine.ensure_rrf_pipeline()  # type: ignore[attr-defined]
            runs["BM25, OpenSearch"] = [bm25(qtext[q], fetch) for q in qemb.ids]
            hybrid = engine.hybrid  # type: ignore[attr-defined]
            pairs = zip(qemb.ids, qemb.vectors, strict=True)
            native = [hybrid(qtext[q], v, fetch, fetch) for q, v in pairs]
            runs["hybrid, OpenSearch native RRF"] = native
        engine.drop()
        engine.close()

    def fuse(a: str, b: str) -> list[list[int]]:
        return [
            [int(x) for x in rrf([[str(i) for i in ra], [str(i) for i in rb]], k=60)][:fetch]
            for ra, rb in zip(runs[a], runs[b], strict=True)
        ]

    runs["hybrid, RRF(exact vector, BM25)"] = fuse("vector, exact kNN", "BM25, OpenSearch")
    runs["hybrid, RRF(pgvector, Postgres ts_rank)"] = fuse(
        "vector, pgvector-hnsw", FTS_VARIANTS["ts_rank"]
    )
    if FTS_VARIANTS["ts_rank_cd"] in runs:
        runs["hybrid, RRF(pgvector, Postgres ts_rank_cd)"] = fuse(
            "vector, pgvector-hnsw", FTS_VARIANTS["ts_rank_cd"]
        )
    try:
        base = embed.load_corpus("bge-base", dataset)
        base_q = embed.load_queries("bge-base", dataset)
        runs["vector, exact kNN (bge-base)"] = [
            list(map(int, row)) for row in exact_topk(base.vectors, base_q.vectors, fetch)
        ]
        runs["hybrid, RRF(exact bge-base, BM25)"] = fuse(
            "vector, exact kNN (bge-base)", "BM25, OpenSearch"
        )
    except FileNotFoundError:
        pass

    scores = {
        label: _score([[corpus.ids[i] for i in r] for r in ranked], qemb.ids, qrels, drop_identical)
        for label, ranked in runs.items()
    }
    for label, s in scores.items():
        print(f"{dataset:18} {label:45} nDCG@10 {s['ndcg@10']:.4f} R@100 {s['recall@100']:.4f}")
    return _write(
        f"quality_{dataset}",
        {
            "dataset": dataset,
            "info": asdict(datasets.DATASETS[dataset]),
            "docs": len(corpus.ids),
            "queries": len(qemb.ids),
            "scores": scores,
            "seconds": timings,
            "builds": builds,
        },
    )


def embedding_cost(only: Collection[tuple[str, str]] | None = None) -> Path:
    """Record the corpus embedding passes in results/embedding.json.

    The file is the committed table behind MEASUREMENTS.md section 7, but the cache it is
    built from (data/) is not committed. So a subset or interrupted `rbench embed` on a
    fresh checkout sees only some passes; it must update those rows and keep the others.
    Rows are keyed by (model_key, dataset). `only` limits the refresh to the passes this
    invocation ran; None refreshes every pass found in the cache.
    """
    path = RESULTS / "embedding.json"
    # An unreadable existing file raises here, before anything is written.
    kept = json.loads(path.read_text())["runs"] if path.exists() else []
    merged = {(r["model_key"], r["dataset"]): r for r in kept}
    for model, dataset in only if only is not None else product(embed.MODELS, datasets.DATASETS):
        meta = embed.emb_dir(model, dataset) / "corpus.meta.json"
        if meta.exists():
            merged[(model, dataset)] = {"model_key": model, "dataset": dataset} | json.loads(
                meta.read_text()
            )

    models, names = list(embed.MODELS), list(datasets.DATASETS)

    def position(key: tuple[str, str]) -> tuple[int, int]:
        # Known models and datasets in their declared order; anything else after them.
        return (
            models.index(key[0]) if key[0] in models else len(models),
            names.index(key[1]) if key[1] in names else len(names),
        )

    rows = [merged[k] for k in sorted(merged, key=position)]
    return _write("embedding", {"runs": rows})
