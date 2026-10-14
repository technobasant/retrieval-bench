"""Timing and recall measurement, engine-agnostic.

Latency is client-observed wall time per query (Python client, network to a local
container, server work, response decoding), measured sequentially from one client.
Each operating point gets one full warm-up pass over the query set, then `reps` timed
passes, interleaved across the points of a sweep; the reported p50, p95 and QPS are the
medians across passes, and recall comes from the first timed pass. A 50-query warm-up
proved too short: passes right after a build ran up to twice as slow as later ones.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import engines
from .engines.base import Engine, Query
from .metrics import median, percentile, recall_at_k


@dataclass
class Point:
    engine: str
    knob: str
    value: int
    recall: float
    p50_ms: float
    p95_ms: float
    qps: float
    returned: float  # mean results returned per query; < k means the filter starved it
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def recall_vs_truth(results: list[list[int]], truth: NDArray[np.int64], k: int) -> float:
    scores = []
    for got, want in zip(results, truth, strict=True):
        want_ids = [str(int(w)) for w in want[:k] if w >= 0]
        if not want_ids:
            continue
        scores.append(recall_at_k([str(g) for g in got], want_ids, len(want_ids)))
    return float(np.mean(scores)) if scores else float("nan")


def run_points(
    engine: Engine,
    queries: NDArray[np.float32],
    cases: list[tuple[Query, NDArray[np.int64], str, int]],
    reps: int = 5,
    warmup: int | None = None,
) -> list[Point]:
    """Time several operating points with their passes interleaved: pass 1 of every
    case, then pass 2, and so on. Background load that comes and goes then lands on
    every case alike instead of on whichever ran during it."""
    n_warm = len(queries) if warmup is None else warmup
    for template, _, _, _ in cases:
        for v in queries[:n_warm]:
            engine.search(replace(template, vector=v))
    timings: list[dict[str, list[float]]] = [{"p50": [], "p95": [], "qps": []} for _ in cases]
    first: list[list[list[int]]] = [[] for _ in cases]
    for rep in range(reps):
        for i, (template, _, _, _) in enumerate(cases):
            lat: list[float] = []
            results: list[list[int]] = []
            start = time.perf_counter()
            for v in queries:
                t0 = time.perf_counter()
                results.append(engine.search(replace(template, vector=v)))
                lat.append((time.perf_counter() - t0) * 1000)
            total = time.perf_counter() - start
            timings[i]["p50"].append(percentile(lat, 50))
            timings[i]["p95"].append(percentile(lat, 95))
            timings[i]["qps"].append(len(queries) / total)
            if rep == 0:
                first[i] = results
    return [
        Point(
            engine=engine.name,
            knob=knob,
            value=value,
            recall=recall_vs_truth(first[i], truth, template.k),
            p50_ms=median(timings[i]["p50"]),
            p95_ms=median(timings[i]["p95"]),
            qps=median(timings[i]["qps"]),
            returned=float(np.mean([len(r) for r in first[i]])),
            extra={"reps": timings[i]},
        )
        for i, (template, truth, knob, value) in enumerate(cases)
    ]


def run_point(
    engine: Engine,
    queries: NDArray[np.float32],
    truth: NDArray[np.int64],
    template: Query,
    knob: str,
    value: int,
    reps: int = 5,
    warmup: int | None = None,
) -> Point:
    return run_points(engine, queries, [(template, truth, knob, value)], reps, warmup)[0]


def _worker(
    name: str,
    collection: str,
    queries: NDArray[np.float32],
    template: Query,
    barrier: Any,
    out: Any,
) -> None:
    engine = engines.make(name, collection)
    for v in queries[:100]:
        engine.search(replace(template, vector=v))
    barrier.wait()
    times: list[tuple[float, float]] = []
    for v in queries:
        t0 = time.perf_counter()
        engine.search(replace(template, vector=v))
        times.append((t0, time.perf_counter()))
    engine.close()
    out.put(times)


def run_concurrency(
    name: str,
    collection: str,
    queries: NDArray[np.float32],
    template: Query,
    clients: int,
    reps: int = 3,
) -> dict[str, Any]:
    """`clients` processes, each with its own connection, run the query set in a
    rotated order; QPS is total queries over the span from first start to last end.
    Processes rather than threads so the Python client never shares one interpreter."""
    ctx = mp.get_context("spawn")
    qps_runs, p50_runs, p95_runs = [], [], []
    for _ in range(reps):
        barrier, out = ctx.Barrier(clients), ctx.Queue()
        procs = [
            ctx.Process(
                target=_worker,
                args=(name, collection, np.roll(queries, -i * 97, axis=0), template, barrier, out),
            )
            for i in range(clients)
        ]
        for p in procs:
            p.start()
        spans = [out.get() for _ in procs]
        for p in procs:
            p.join()
        flat = [t for s in spans for t in s]
        wall = max(e for _, e in flat) - min(s for s, _ in flat)
        lat = [(e - s) * 1000 for s, e in flat]
        qps_runs.append(len(flat) / wall)
        p50_runs.append(percentile(lat, 50))
        p95_runs.append(percentile(lat, 95))
    return {
        "engine": name,
        "clients": clients,
        "qps": median(qps_runs),
        "p50_ms": median(p50_runs),
        "p95_ms": median(p95_runs),
        "reps": {"qps": qps_runs, "p50": p50_runs, "p95": p95_runs},
    }
