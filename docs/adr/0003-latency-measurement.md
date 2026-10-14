# 3. Latency is what the client sees, one engine at a time, on mains power

Status: accepted · 2026-10

## Context

Server-side timers are not comparable: OpenSearch's `took` leaves out request parsing and
the fetch phase, Qdrant reports its own search time, and Postgres reports nothing without
`EXPLAIN ANALYZE`, which changes the query. An application sees round trip plus work.

The machine is not a lab either. Two runs of the pgvector sweep, an hour apart,
disagreed several-fold (p50 at `ef_search = 10`: 1.26 ms, then 5.65 ms): the second ran
on battery, where this machine switches on Low Power Mode. Within one run, the passes right after an index build were up to
twice as slow as later ones, and background load from other work came and went.

## Decision

* Latency is client-observed wall time per query from the host to a container on the
  same machine: Python client, Docker's port forwarding, engine work, decoding.
* Each engine's *floor* — the cheapest round trip its client can make (`SELECT 1`,
  `collection_exists`, `GET /`) — is measured and published next to its numbers.
* Every operating point gets a full warm-up pass over the 1,000 queries, then five timed
  passes. Passes are interleaved across the points of a sweep (pass 1 of every point,
  then pass 2, …) so that load which comes and goes lands on all of them alike. p50, p95
  and QPS are the medians of the five.
* Timed runs refuse to start unless the machine is on AC power with Low Power Mode off,
  record the power state, and fail if it changed by the end.
* Latency runs start only the engine under test (`make ann`); the others are stopped.
  Every engine has the same limits: 4 CPUs and 5 GiB.
* Concurrency uses processes, one connection each, never threads: a shared Python
  interpreter would measure the GIL.
* Clients use each engine's usual high-performance path: psycopg 3 (binary, prepared
  statements), qdrant-client over gRPC, opensearch-py over HTTP/JSON.

## Why not

* **Server-side timing only**: it hides OpenSearch's ~2.4 ms of HTTP and coordination
  work on a trivial query, which an application pays on every request.
* **The client inside the Docker network**: tried. It halves the `SELECT 1` floor
  (0.38 → 0.18 ms), but the client then shares the VM's eight CPUs with the engine's
  four, and at 8–16 concurrent clients it would measure itself.

## Consequences

* Absolute numbers include a few hundred microseconds of local networking and Python
  per request, and the host runs an endpoint network filter that sees that traffic; the
  floors make the cost visible. Differences between engines larger than the floors are
  the engines.
* A run can be refused for a reason that has nothing to do with the code. That is the
  point.
