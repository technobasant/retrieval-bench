# 1. Embed once, load the same vectors everywhere, address rows by position

Status: accepted · 2026-10

## Context

A comparison of vector databases is only a comparison of the databases if everything
upstream of them is identical: the model, its revision, the text it saw, the
normalisation, the distance. Most published comparisons re-embed per engine or let a
client library do it, and then a recall gap can be a tokeniser gap.

## Decision

* One embedding pass per dataset with `BAAI/bge-small-en-v1.5` at a pinned hub revision,
  run with sentence-transformers on the host GPU (Apple MPS). Output is float32,
  L2-normalised, saved as `.npy` next to the id list.
* Every engine loads those arrays unchanged and uses its inner-product metric:
  `vector_ip_ops` / `<#>` in pgvector, `Distance.DOT` in Qdrant, `innerproduct` in
  OpenSearch's Faiss engine. On unit vectors that is cosine similarity.
* Rows are addressed by their position in the embedded corpus (0..n-1) in every engine.
  Results compare as integers; the map back to dataset ids happens once, in scoring.
* Ground truth is brute-force inner product in numpy over the same arrays, with and
  without the filter mask.
* Queries use BGE's retrieval prefix; documents are `title` + newline + `text`,
  truncated at 512 tokens.

## Why not

* **Each engine's own embedding integration** (OpenSearch ML Commons, Qdrant FastEmbed,
  pgai): different runtimes, tokenisers and truncation, and the embedding cost lands
  inside the build time of one engine but not another.
* **A larger model throughout**: bge-base is measured on the two small datasets to show
  what quality it buys and what it costs. On 382k documents its 768 dimensions would
  double every index and the embedding time.

## Consequences

* A difference in recall between engines is the index, its parameters or its planner,
  never the vectors.
* Embedding is a one-off step with an optional heavy dependency (`uv sync --extra
  embed`); the benchmark itself never imports torch.
