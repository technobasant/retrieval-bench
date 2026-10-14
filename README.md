# retrieval-bench

[![ci](https://github.com/technobasant/retrieval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/technobasant/retrieval-bench/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.12-blue)

**Vector and hybrid retrieval for RAG, measured on the same embeddings in pgvector,
Qdrant and OpenSearch.** One embedding pass, three engines under identical limits, exact
ground truth, and the trade-offs that actually decide a production choice: recall
against latency, what a filter does to recall, how long an index takes to build and how
much memory it holds, what happens under concurrent load and while rows are being
written, and whether BM25, vectors or both find the relevant documents.

The question behind it is the one every RAG system meets early: *do we need a vector
database, or is Postgres enough — and do we need hybrid search at all?* Vendor
benchmarks answer it for their own engine. This repository answers it with public data,
pinned versions and numbers anyone can rerun, including the ones that flatter nobody.

## What the runs showed

All figures come from [MEASUREMENTS.md](MEASUREMENTS.md), which has the method, the
environment and every table.

| Question | Measured |
|---|---|
| Does the engine change retrieval quality? | **No.** On the same vectors, pgvector, Qdrant and OpenSearch are within 0.0015 nDCG@10 of exact search on SciFact, ArguAna and Touché 2020 |
| Is hybrid search worth it? | **As a hedge.** RRF of BM25 and vectors: +1.3 points of nDCG@10 over vector search on SciFact, +7.3 on Touché (where BM25 alone wins), **−2.2 on ArguAna**. The best recall@100 of any bge-small method on all three |
| Can Postgres do the keyword half? | **Not with built-in full-text.** The best variant measured trails BM25 by 8–23 points, hybrid built on it scores *below vector search alone* on all three datasets, and a long ArguAna query takes about 8 s. The ranker most examples use (`ts_rank_cd`) halves SciFact's score; AND semantics find nothing for 274 of 300 queries |
| What does a selective filter do? | **Post-filtering silently returns less.** At 1% selectivity pgvector's HNSW returns 0.38 rows of 10 and OpenSearch's post-filter 0.10. pgvector's `relaxed_order` iterative scan brings recall back to 0.964; Qdrant and OpenSearch switch to exact search (1.000). The middle is the risk: at 10%, OpenSearch's efficient filter gives 0.743, Qdrant 0.927, pgvector 0.949 |
| What does it cost to hold 381,559 vectors? | pgvector: 739 MiB of HNSW index on a 597 MiB table, every vector stored twice. Qdrant: 821 MiB on disk. OpenSearch: 1,181 MiB store, 614 MiB native graph, 3.6 GiB container including a 2 GiB heap |
| Would a bigger model help more? | **Yes, here.** bge-base adds 2.8 and 3.4 points of nDCG@10 on SciFact and ArguAna, more than fusion did, for 3.4–3.5× the embedding time |
| Latency, throughput, build time, writes under load? | **Not in this release.** The machine went on battery mid-project and Low Power Mode multiplied pgvector's latency between two runs; the harness now refuses to time on battery, and mains power did not return in time. `make ann churn` measures them |

Each failure here changed the design; the [failure log](#failure-log) lists what and where.

## How it works

```mermaid
flowchart LR
  beir[("BEIR datasets<br/>SciFact · ArguAna · Touché 2020")] -->|rbench download| corpus["corpus, queries,<br/>qrels"]
  corpus -->|"rbench embed<br/>bge-small, pinned"| npy[("float32 vectors<br/>.npy, normalised")]
  npy --> truth["exact kNN<br/>numpy, ± filter mask"]

  subgraph engines["Docker Compose · 4 CPUs, 5 GiB each"]
    pg["PostgreSQL 18<br/>pgvector 0.8.7<br/>HNSW · IVFFlat · tsvector"]
    qd["Qdrant 1.19.2<br/>HNSW · payload index"]
    os["OpenSearch 3.9.0<br/>Faiss HNSW · BM25<br/>RRF pipeline"]
  end

  npy -->|same arrays, row ids 0..n-1| pg & qd & os
  corpus -->|text| pg & os

  pg & qd & os --> runner["rbench ann / churn / quality<br/>sweeps · filters · processes"]
  truth --> runner
  corpus -->|qrels| runner
  runner --> json[("results/*.json")]
  json -->|rbench report| charts["charts · tables"]
```

* **One set of vectors.** Every corpus is embedded once and every engine loads the same
  normalised float32 arrays and uses inner product, so a recall gap is an index gap
  ([ADR 1](docs/adr/0001-embed-once-row-ids.md)).
* **Exact ground truth.** Brute force in numpy, with the filter applied, for every
  query; recall@10 is measured against it.
* **Same recall, then compare.** Each engine's recall–latency curve is swept;
  single-number comparisons happen at each engine's own recall@10 ≥ 0.95 point
  ([ADR 2](docs/adr/0002-iso-recall-operating-point.md)).
* **Timing a client would see**, one engine at a time, warm, five interleaved passes,
  medians, and only on mains power ([ADR 3](docs/adr/0003-latency-measurement.md)).
* **Quality against human judgements**, for BM25, Postgres full-text, vector and hybrid
  ([ADR 5](docs/adr/0005-postgres-full-text.md)).

## Running it

```bash
uv sync --extra embed          # torch + sentence-transformers, only for embedding
make data embed                # download BEIR sets, embed once (about 80 min on an M5 GPU)
make quality                   # nDCG@10 / recall@100, all three datasets
make ann churn                 # timed runs, one engine at a time; waits for AC power
make report                    # charts and results/tables.md
make check                     # ruff, mypy --strict, pytest
make smoke                     # the CI run: synthetic data through every adapter
```

## Decisions the numbers support

* **Choose the engine for operations, not for quality.** Given the same vectors the three
  return the same documents (within 0.0015 nDCG@10); what differs is memory, filtering
  behaviour and, once measured, latency and build cost.
* **Never post-filter a selective query.** It does not fail, it returns four rows
  instead of ten (pgvector, 10%) or almost none (OpenSearch, 1%). On pgvector 0.8+, set
  `hnsw.iterative_scan = relaxed_order`; it beat `strict_order` by 4–7 points of recall
  at 10% and 1%. In OpenSearch, put the filter inside the `knn` clause.
* **Test the middle selectivities, not just the extremes.** 1% is easy for Qdrant and
  OpenSearch because they fall back to exact search; at 10% OpenSearch's filtered graph
  walk lost a quarter of its recall (0.743).
* **For hybrid, use a real BM25.** Postgres's built-in full-text made hybrid worse than
  no hybrid on every dataset. If it has to be Postgres, OR the terms and rank with
  `ts_rank(…, 1)`, and expect seconds per long query.
* **Measure hybrid on your own data before turning it on.** It lost 2.2 points on
  ArguAna. Where both were measured, a better embedding model gained more than fusion.
* **Pick `ef_search` from a recall measurement, not a default.** The same value gave
  recall@10 from 0.81 to 0.90 across engines, and builds of one engine vary by a point.
* **Check an evaluation set for near-duplicates of its own queries.** 98.5% of the ANN
  queries here had one; recall looked like 0.965 at `ef_search = 10` until they were
  held out.

## Failure log

Things that went wrong, what they showed, and what changed because of them.

| # | What happened | What it meant | What changed |
|---|---|---|---|
| 1 | The first pgvector sweep reached recall@10 0.965 at `ef_search = 10` on 382k vectors | 98.5% of the ArguAna queries had a document at cosine ≥ 0.95 in args.me: both collections scraped idebate.org, so the index already held the queries | The 986 near-duplicates are held out of the ANN corpus; a query's median similarity to its nearest document fell from 0.988 to 0.861, in line with Touché's own topics at 0.866 ([ADR 4](docs/adr/0004-datasets.md), `experiments.ann_data`) |
| 2 | In the same run, one setting's QPS rose 459 → 591 → 703 over three passes, and p50 was not monotonic in `ef_search` | A 50-query warm-up after an index build is not a warm-up | A full warm-up pass per point, five timed passes, interleaved across the sweep (`bench.run_points`) |
| 3 | The rerun was several times slower: p50 5.65 ms at `ef_search = 10` against 1.26 ms | The machine had been unplugged; on battery macOS switches on Low Power Mode | Timed runs refuse to start, and fail at the end, unless on AC power with Low Power Mode off; the state is recorded in each result ([ADR 3](docs/adr/0003-latency-measurement.md), `envinfo.require_ac`) |
| 4 | OpenSearch took 6.5 ms per query on 5,000 vectors while its `took` said 1 ms | Not a bug: a `match_all` costs 2.8 ms at the client with `took` 0; that is request handling outside the timer | Latency is client-observed and every engine's round-trip floor is published next to it ([ADR 3](docs/adr/0003-latency-measurement.md)) |
| 5 | OpenSearch reported a 39 KB index for 5,183 vectors | Store stats read straight after a force-merge are stale; the index was 16.8 MB | Flush before reading sizes (`OpenSearchEngine.sizes`) |
| 6 | Postgres full-text found nothing for 274 of 300 SciFact claims | `websearch_to_tsquery` ANDs every term; the `ts_rank_cd` ranking most examples use scored 0.330 even with ORed terms | Terms ORed and ranked with `ts_rank(…, 1)`: 0.604 ([ADR 5](docs/adr/0005-postgres-full-text.md)) |
| 7 | Single ArguAna full-text queries ran for 3 to 8 seconds | An ORed argument matches almost every document and Postgres ranks every match; one serial pass of one ranker over 1,406 queries takes hours | Four connections, and the three-ranker comparison kept to SciFact (`experiments._fts_parallel`) |
| 8 | The Hugging Face mirror of BEIR tags every subset with the same licence | A mirror's tag is not the licence of the data | Each original release checked; NFCorpus and NQ could not be confirmed and were left out ([NOTICE](NOTICE), [ADR 4](docs/adr/0004-datasets.md)) |

## Limits

* **One machine.** The engines run in Docker's VM on the same host as the client, so
  there is no real network between application and database, and absolute latency
  includes host-to-VM forwarding and a Python client. Per-engine floors are published;
  differences larger than them are the engines.
* **Not an idle host.** Other applications ran throughout (one used about a core), and
  an endpoint network filter on the host sees the loopback traffic. Interleaved passes
  and medians blunt this; they do not remove it.
* **Everything fits in memory.** 381,559 × 384 float32 is 586 MB of raw vectors. No
  quantisation (pgvector `halfvec`/binary, Qdrant scalar/binary, OpenSearch compression
  levels), no on-disk indexes and no multi-node setups were measured; those change the
  picture at larger scales.
* **Shared parameters, not tuned ones.** HNSW is `m = 16, ef_construction = 100` in all
  three; everything else is a default. OpenSearch is force-merged to one segment, which
  helps its query latency more than a live index with many segments would see; Qdrant
  keeps its default segment layout.
* **Queries.** ANN latency uses ArguAna arguments as queries: long and passage-like.
  Question-shaped queries (Touché's 49 topics) are checked for recall only.
* **One synthetic filter.** `bucket` is a hash, uncorrelated with content — the hardest
  case for a graph index and the cleanest test, but tenant or date filters correlate
  with content and behave differently.
* **Hybrid is RRF only**, `k = 60` over the top 100 of each leg: no score normalisation,
  no weights, no re-ranker. BM25 comes from OpenSearch only; Postgres BM25 extensions
  (ParadeDB `pg_search`) and Qdrant sparse vectors were not tested.
* **Quality differences are not significance-tested**, and Touché's 49 topics make its
  nDCG noisy.
* **Updates are inserts only**, from one writer: no updates, deletes or vacuum/compaction
  under load.

## Adding an engine

An engine is one class in `src/retrieval_bench/engines/` that satisfies the `Engine`
protocol in [`base.py`](src/retrieval_bench/engines/base.py):

| method | contract |
|---|---|
| `build(vectors, buckets, texts=None)` | create the collection from scratch, load rows with ids `0..n-1` and the `bucket` attribute, build the index; return load and index seconds and sizes |
| `search(Query)` | top-k row ids, best first; honour `ef` or `probes`, `bucket_lt` and `strategy` |
| `strategies()` | the filter strategies it offers, so the filtered runs cover each one |
| `insert`, `settle` | the normal write path, and "everything acknowledged is now searchable" |
| `sizes`, `ping`, `drop`, `close` | footprint as the engine reports it, the cheapest round trip, cleanup |

Then:

1. add the service to `docker-compose.yml` with the shared `x-limits`;
2. register the name in `engines/__init__.py` (`make`) and in `experiments.CONTAINER`;
3. add it to `ENGINES` in the Makefile and to the smoke run;
4. `make smoke`, then `make ann churn`.

If the engine has text search, give it `bm25`/`fts` and `hybrid` methods and add it to
`experiments.QUALITY_ENGINES`.

## Licence

Apache-2.0, see [LICENSE](LICENSE). Dataset and model licences are in [NOTICE](NOTICE);
no corpus text is committed.
