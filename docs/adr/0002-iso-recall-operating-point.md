# 2. Compare engines at the same recall, not the same parameter

Status: accepted · 2026-10

## Context

`ef_search = 100` means different amounts of work in pgvector, Qdrant and OpenSearch:
their graphs differ in layout, segment count and how a filter interacts with the walk.
Comparing latency at equal `ef` compares unequal answers.

## Decision

* Every engine builds HNSW with `m = 16, ef_construction = 100` (Qdrant's and OpenSearch's
  defaults; pgvector's default construction breadth is 64). IVFFlat uses `lists = 400`,
  pgvector's rows/1000 guidance for a corpus under a million rows.
* A sweep over `ef_search` (10 to 640) or `probes` (1 to 64) traces each engine's
  recall–latency curve; the curves are the comparison.
* Where one number per engine is needed (concurrency, filtering), each engine runs at its
  own operating point: the smallest swept value that reaches recall@10 ≥ 0.95 against
  exact kNN.

## Why not

* **Tune each engine to its best**: quantisation, on-disk modes, segment counts and
  thread pools each change the picture and each engine has different ones. The point is
  the shared baseline; tuning is listed in Limits.
* **Recall@100**: RAG passes a handful of chunks to the model; recall@10 is what
  matters. nDCG and recall@100 against human judgements are measured separately.

## Consequences

* Engines answer the concurrency test at slightly different recalls (each just above
  0.95); the tables carry the recall alongside the throughput.
