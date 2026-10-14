# 3. Latency is what the client sees, one engine at a time

Status: accepted · 2026-10

## Context

Server-side timers are not comparable: OpenSearch's `took` leaves out request parsing and
the fetch phase, Qdrant reports its own search time, and Postgres reports nothing without
`EXPLAIN ANALYZE`, which changes the query. An application sees round trip plus work.

## Decision

* Latency is client-observed wall time per query from the host to a container on the
  same machine: Python client, Docker's port forwarding, engine work, decoding.
* Each engine's *floor* — the cheapest round trip its client can make (`SELECT 1`,
  `collection_exists`, `GET /`) — is measured and published next to its numbers.
* Each operating point: 50 warm-up queries, then three passes of 1,000 queries. p50, p95
  and QPS are the medians of the three passes.
* Latency runs start only the engine under test (`make ann`); the others are stopped.
  Every engine has the same limits: 4 CPUs and 5 GiB.
* Concurrency uses processes, one connection each, never threads: a shared Python
  interpreter would measure the GIL.
* Clients use each engine's usual high-performance path: psycopg 3 (binary, prepared
  statements), qdrant-client over gRPC, opensearch-py over HTTP/JSON.

## Why not

* **Server-side timing only**: it hides OpenSearch's ~2.4 ms of HTTP and coordination
  work on a trivial query, which an application pays on every request.
* **Run the client inside the Docker network**: it would share the VM's CPUs with the
  engine under test.

## Consequences

* Absolute numbers include a few hundred microseconds of local networking and Python
  per request; the floors make that visible. Differences between engines larger than the
  floors are the engines.
