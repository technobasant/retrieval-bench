# 5. Postgres full-text: OR the terms, rank with ts_rank and length normalisation

Status: accepted · 2026-10

## Context

"Keep everything in Postgres" is a real option for RAG: pgvector for the vectors,
built-in full-text search for the keyword half of hybrid retrieval. Postgres has no
BM25. The usual examples use `plainto_tsquery` or `websearch_to_tsquery` and rank with
`ts_rank_cd`.

## Decision

Measured three variants on SciFact (nDCG@10, 300 claims):

| variant | nDCG@10 |
|---|---:|
| `websearch_to_tsquery` (every term must match) + `ts_rank_cd` | 0.072 |
| terms ORed + `ts_rank_cd` | 0.330 |
| terms ORed + `ts_rank(…, 1)` (divide by 1 + log length) | **0.604** |
| BM25 in OpenSearch, for reference | 0.683 |

The benchmark uses the third: `plainto_tsquery`'s `&` rewritten to `|`, ranked by
`ts_rank` with normalisation 1, over a stored `tsvector` with a GIN index.

## Why not

* **AND semantics**: 274 of 300 SciFact claims match no document at all.
* **`ts_rank_cd`**: cover density rewards terms appearing close together, which on ORed
  natural-language queries mostly measures phrasing, not relevance.
* **A BM25 extension (ParadeDB `pg_search`, `pg_textsearch`)**: a fair next step and
  listed in Limits, but it is a different product from "Postgres as shipped".

## Consequences

* Long queries are expensive: an ArguAna query is a whole argument, the OR query
  matches nearly every document, and each one costs seconds to rank. The quality runs
  issue full-text queries over four connections to finish in reasonable time.
