# Measurements

Every number in the README comes from this file, and every number here comes from a
JSON file in [`results/`](results/) written by `rbench`. Charts are drawn from the same
files by `rbench report`. Nothing was typed in by hand except the prose.

- [Environment](#environment)
- [Data and method](#data-and-method)
- [1. Retrieval quality](#1-retrieval-quality-ndcg10-and-recall100)
- [2. Recall vs latency](#2-recall-vs-latency)
- [3. Build time and footprint](#3-build-time-and-footprint)
- [4. Filtered search](#4-filtered-search)
- [5. Concurrency](#5-concurrency)
- [6. Updates while querying](#6-updates-while-querying)
- [7. Embedding cost](#7-embedding-cost)
- [Validity notes](#validity-notes)

## Environment

| | |
|---|---|
| Host | Apple M5, 10 cores, 24 GiB, macOS 27.0.1 |
| Docker | Docker Desktop, Engine 29.8.2; Linux VM with 8 CPUs and 11.7 GiB |
| Engines | `pgvector/pgvector:0.8.7-pg18`, `qdrant/qdrant:v1.19.2`, `opensearchproject/opensearch:3.9.0`; each limited to 4 CPUs and 5 GiB |
| PostgreSQL settings | `shared_buffers = 2GB`, `effective_cache_size = 4GB`, `maintenance_work_mem = 2GB`, `max_parallel_maintenance_workers = 3`, `jit = off`, 2 GB `/dev/shm` |
| OpenSearch settings | 2 GiB heap, one shard, no replica, `knn.algo_param.index_thread_qty = 4`, force-merged to one segment |
| Qdrant settings | defaults; bulk upload with `m = 0`, then `m = 16`; integer payload index on `bucket` built first |
| Clients | Python 3.12.15, psycopg 3.3.6 (binary), pgvector-python 0.5.1, qdrant-client 1.19.1 (gRPC), opensearch-py 3.2.0, numpy 2.5.4 |
| Embedding | torch 2.14.1 on MPS, sentence-transformers 6.1.0 |
| Neighbours | 13 containers from unrelated projects shared the VM: about 280 MiB and 5–60% of one CPU combined during the runs |
| Host load | other applications ran throughout, one using about one core; an endpoint network filter on the host inspects loopback traffic |
| Power | **the ANN runs in this release were recorded on battery with Low Power Mode on** (`environment.power` in each `ann_*.json`); see below |

**What was not measured, and why.** Halfway through, the machine went on battery and
macOS switched on Low Power Mode; pgvector's p50 at `ef_search = 10` went from 1.26 ms
to 5.65 ms between two runs. The harness was changed to refuse timed runs unless on
mains power ([ADR 3](docs/adr/0003-latency-measurement.md)), and mains power did not
come back before this release. The ANN runs were therefore made with `--untimed`: one
build, one pass, no concurrency. Everything that does not depend on the clock — recall,
rows returned, query plans, index sizes, memory — is below. Latency, QPS, build time,
the concurrency sweep and updates-while-querying are **not reported**; `make ann churn`
produces them, and the charts and tables fill in from the same JSON.

## Data and method

| | |
|---|---|
| Quality datasets | SciFact (5,183 abstracts, 300 test claims), ArguAna (8,674 arguments, 1,406 queries), Touché 2020 on args.me (382,545 arguments, 49 topics); BEIR format, licences in [NOTICE](NOTICE) |
| ANN corpus | args.me minus the 986 near-duplicates of the query set: **381,559 vectors × 384 dimensions** ([ADR 4](docs/adr/0004-datasets.md)) |
| ANN queries | the first 1,000 ArguAna queries; Touché's 49 topics as a second, question-shaped check |
| Embeddings | `BAAI/bge-small-en-v1.5` at revision `5c38ec7c`, float32, L2-normalised, computed once and loaded unchanged into every engine; `bge-base-en-v1.5` at `a5beb1e3` on SciFact and ArguAna |
| Ground truth | brute-force inner product in numpy (`truth.py`); for filters, over the rows that pass |
| Index parameters | HNSW `m = 16`, `ef_construction = 100` everywhere; IVFFlat `lists = 400` |
| Metric | inner product (`vector_ip_ops`, `Distance.DOT`, Faiss `innerproduct`) |
| Filter attribute | `bucket`, 0–99 from a hash of the document id; `bucket < 50 / 10 / 1` keeps 50% / 10% / 1% |
| Timing | client-observed, host → container; full warm-up pass, then 5 passes interleaved across the points of a sweep; medians of the 5 ([ADR 3](docs/adr/0003-latency-measurement.md)) |
| Isolation | only the engine under test runs during latency work; 4 CPUs and 5 GiB per engine |

## 1. Retrieval quality (nDCG@10 and recall@100)

Graded relevance judgements from each dataset, scored with linear-gain nDCG@10 and
recall@100. ArguAna drops each query's own document from its results, as BEIR does.
Engines run their vector search at `ef_search = 200`; on these corpus sizes that is
within 0.002 nDCG of exact search. Hybrid is Reciprocal Rank Fusion (`k = 60`) of the
top 100 from each leg; OpenSearch's native hybrid fuses server-side with its RRF
score-ranker processor.

![quality](results/quality.png)

**nDCG@10** (`results/quality_*.json`):

| method | SciFact | ArguAna | Touché 2020 |
|---|---:|---:|---:|
| BM25 (OpenSearch, `english` analyser) | 0.6826 | 0.4803 | **0.3364** |
| Postgres full-text, terms ORed, `ts_rank` norm 1 | 0.6044 | 0.2744 | 0.1107 |
| Postgres full-text, terms ORed, `ts_rank_cd` | 0.3297 | – | – |
| Postgres full-text, `websearch_to_tsquery` (AND) | 0.0724 | – | – |
| vector, exact kNN, bge-small | 0.7127 | 0.6046 | 0.2616 |
| vector, pgvector HNSW | 0.7127 | 0.6035 | 0.2601 |
| vector, Qdrant HNSW | 0.7127 | 0.6045 | 0.2603 |
| vector, OpenSearch HNSW | 0.7127 | 0.6050 | 0.2616 |
| hybrid, RRF(exact vector, BM25), client-side | 0.7258 | 0.5824 | 0.3346 |
| hybrid, OpenSearch native RRF | 0.7217 | 0.5785 | **0.3370** |
| hybrid, RRF(pgvector, Postgres `ts_rank`) | 0.6896 | 0.4672 | 0.2422 |
| hybrid, RRF(pgvector, Postgres `ts_rank_cd`) | 0.5798 | – | – |
| vector, exact kNN, bge-base | **0.7404** | **0.6383** | – |
| hybrid, RRF(exact bge-base, BM25) | **0.7411** | 0.6027 | – |

**recall@100**:

| method | SciFact | ArguAna | Touché 2020 |
|---|---:|---:|---:|
| BM25 (OpenSearch) | 0.9282 | 0.9587 | 0.5612 |
| Postgres full-text, `ts_rank` norm 1 | 0.8572 | 0.7959 | 0.3526 |
| vector, exact kNN, bge-small | 0.9417 | 0.9879 | 0.4844 |
| hybrid, RRF(exact vector, BM25) | 0.9683 | 0.9900 | 0.5643 |
| hybrid, OpenSearch native RRF | 0.9683 | 0.9900 | 0.5643 |
| hybrid, RRF(pgvector, Postgres `ts_rank`) | 0.9483 | 0.9829 | 0.4622 |
| vector, exact kNN, bge-base | 0.9667 | 0.9929 | – |

What the table says:

- **No single method wins everywhere.** Vector search leads on SciFact and ArguAna;
  BM25 leads on Touché by 7.5 points of nDCG@10, the same pattern BEIR reported.
- **Hybrid is the hedge, not the winner.** It is best on SciFact (+1.3 over vector),
  ties BM25 on Touché, and costs 2.2 points on ArguAna, where BM25 is 12 points behind
  vector search and drags the fusion down. Across the three it is never worse than
  2.2 points below the better leg, and its recall@100 is the highest of any bge-small
  method on all three.
- **Server-side and client-side RRF agree** to within 0.005 nDCG@10 and exactly on
  recall@100; the small gap is ties and the k-NN leg's own top 100.
- **Postgres full-text is not BM25.** Even the best variant measured trails BM25 by 8
  to 23 points, and hybrid built on it scores *below vector search alone* on all three
  datasets. The variant matters more than anything else in the table: the
  cover-density ranker most examples use halves SciFact's score, and AND semantics
  find nothing for 274 of 300 claims ([ADR 5](docs/adr/0005-postgres-full-text.md)).
- **The engine does not change quality.** pgvector, Qdrant and OpenSearch return the
  same vectors to within 0.0015 nDCG@10 of exact search at this `ef_search`.
- **A bigger model beats any fusion here.** bge-base adds 2.8 points on SciFact and
  3.4 on ArguAna over bge-small; fusing it with BM25 adds nothing on SciFact and loses
  3.6 points on ArguAna.

Postgres full-text cost, wall time (`seconds` in the JSON):

| dataset | queries | connections | seconds | per query per connection |
|---|---:|---:|---:|---:|
| SciFact, `ts_rank` | 300 | 1 | 60.2 | 0.20 s |
| ArguAna, `ts_rank` | 1,406 | 4 | 2,799.7 | 8.0 s |
| Touché 2020, `ts_rank` | 49 | 4 | 129.7 | 10.6 s |

An ArguAna query is a whole argument: ORed, it matches almost every document, and
Postgres ranks every match. These are wall times of the evaluation, not latency
measurements; they are here because they decide whether the approach is usable.

## 2. Recall vs search breadth

Recall@10 against exact kNN, 1,000 ArguAna queries, over 381,559 vectors
(`results/ann_*.json`, `sweep`). The dashed lines in the chart are Touché's 49
question-shaped topics.

![recall curve](results/recall_curve.png)

| `ef_search` | pgvector HNSW | Qdrant | OpenSearch |
|---:|---:|---:|---:|
| 10 | 0.895 | 0.846 | 0.812 |
| 20 | 0.949 | 0.924 | 0.919 |
| 40 | **0.979** | **0.964** | **0.962** |
| 80 | 0.991 | 0.986 | 0.984 |
| 160 | 0.997 | 0.995 | 0.995 |
| 320 | 0.999 | 0.998 | 0.998 |
| 640 | 0.999 | 0.999 | 0.999 |

| IVFFlat `probes` (of 400 lists) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pgvector IVFFlat recall@10 | 0.618 | 0.760 | 0.871 | 0.941 | **0.975** | 0.991 | 0.999 |

Operating points (smallest swept value with recall@10 ≥ 0.95), used for the filtered
runs: **`ef_search = 40`** for all three HNSW engines, **`probes = 16`** for IVFFlat.

Touché topics at those points: pgvector HNSW 0.982, IVFFlat 0.986, Qdrant 0.994,
OpenSearch 0.984. Short questions reach at least the recall of the long ArguAna
arguments at the same settings; with 49 of them, that is an indication, not a figure.

The same `ef_search` buys different recall in each engine: 0.81 to 0.90 at 10. Graph
construction is multi-threaded and not deterministic either: two OpenSearch builds gave
0.949 and 0.962 at `ef_search = 40`. Gaps of a point or so between engines at one
setting are inside that variation.

## 3. Build time and footprint

Sizes as each engine reports them, container memory from `docker stats` after the
sweep and filtered runs (cgroup usage less inactive page cache). Raw vectors:
381,559 × 384 × 4 bytes = 559 MiB.

| engine | on disk | in memory |
|---|---|---|
| pgvector HNSW | index 739 MiB + table 597 MiB = 1,344 MiB with the primary key | 961 MiB |
| pgvector IVFFlat | index 598 MiB + table 597 MiB = 1,203 MiB | 948 MiB |
| Qdrant | collection directory 821 MiB (2 segments) | 454 MiB |
| OpenSearch | store 1,181 MiB (one segment) | 3,627 MiB, of which 2 GiB is the fixed heap and 614 MiB the native Faiss graph |

pgvector stores every vector twice — in the table and in the index — and both have to
stay in `shared_buffers` or the page cache to be fast. `docker stats` leaves out
inactive page cache, so file-backed data an engine maps rather than allocates is only
partly counted; treat the memory column as a lower bound, Qdrant's especially (454 MiB
resident against 821 MiB on disk). OpenSearch starts from its fixed 2 GiB heap.

Build time: **not measured** (see [Environment](#environment)).

## 4. Filtered search

The filter keeps rows with `bucket` below 50, 10 or 1, at each engine's operating point.
Recall is against exact kNN over the rows that pass; *rows* is the mean number of rows
returned out of the 10 asked for.

![filtered](results/filtered.png)

| engine, strategy | 50%: recall | rows | 10%: recall | rows | 1%: recall | rows |
|---|---:|---:|---:|---:|---:|---:|
| pgvector HNSW, iterative scan off (post-filter) | 0.967 | 10.0 | 0.391 | 3.92 | 0.038 | 0.38 |
| pgvector HNSW, `relaxed_order` | 0.967 | 10.0 | **0.949** | 10.0 | **0.964** | 10.0 |
| pgvector HNSW, `strict_order` | 0.967 | 10.0 | 0.908 | 10.0 | 0.899 | 10.0 |
| pgvector IVFFlat, iterative scan off | 0.969 | 10.0 | 0.947 | 10.0 | 0.845 | 10.0 |
| pgvector IVFFlat, `relaxed_order` | 0.969 | 10.0 | 0.947 | 10.0 | 0.845 | 10.0 |
| Qdrant, payload index | 0.926 | 10.0 | 0.927 | 10.0 | **1.000** | 10.0 |
| OpenSearch, efficient filter | 0.940 | 10.0 | 0.743 | 10.0 | **1.000** | 10.0 |
| OpenSearch, bool filter (post-filter) | 0.509 | 5.12 | 0.098 | 0.98 | 0.010 | 0.10 |

- **Post-filtering collapses exactly as arithmetic says.** HNSW at `ef_search = 40`
  produces 40 candidates; 10% of them pass, so pgvector returns 3.9 rows instead of 10
  and 0.4 at 1%. OpenSearch's k-NN clause returns its top 10 and then the filter runs:
  5.1, 1.0 and 0.1 rows. Nothing errors; the result is just short.
- **pgvector's iterative scan fixes it**, and `relaxed_order` does better than
  `strict_order` here (0.949 against 0.908 at 10%, 0.964 against 0.899 at 1%). Every
  filtered query used the vector index (`plan` in the JSON); there is no B-tree on
  `bucket` for the planner to prefer.
- **IVFFlat does not collapse at 16 probes**: 16 lists hold about 15,000 rows, so even
  1% leaves 150 candidates and the iterative scan has nothing to add. Its recall at 1%
  (0.845) is lost to the lists it did not probe.
- **Qdrant and OpenSearch switch to exact search when the filter is very selective**:
  1.000 at 1%. The middle is their weak spot: Qdrant holds 0.93 at 50% and 10% (0.964
  unfiltered at the same `ef`), and OpenSearch's filtered graph walk drops to 0.743 at
  10%.

## 5. Concurrency

**Not measured** (see [Environment](#environment)). The harness runs 1, 2, 4, 8 and 16
client processes, each with its own connection, at each engine's operating point.

## 6. Updates while querying

**Not measured** (see [Environment](#environment)). The harness builds on 90% of the
corpus, inserts the remaining 38,156 rows from a separate process while one client
queries, and checks recall over the full corpus after the last acknowledged write and
again once the engine reports itself settled.

## 7. Embedding cost

One pass per dataset on the host GPU (Apple M5, PyTorch MPS), sentence-transformers,
batch 64, 512-token truncation (`results/embedding.json`):

| model | dims | dataset | documents | seconds | docs/s |
|---|---:|---|---:|---:|---:|
| bge-small-en-v1.5 | 384 | SciFact | 5,183 | 53.2 | 97 |
| bge-small-en-v1.5 | 384 | ArguAna | 8,674 | 58.4 | 149 |
| bge-small-en-v1.5 | 384 | args.me | 382,545 | 4,464.4 | 86 |
| bge-base-en-v1.5 | 768 | SciFact | 5,183 | 179.1 | 29 |
| bge-base-en-v1.5 | 768 | ArguAna | 8,674 | 202.0 | 43 |

bge-base costs 3.4–3.5× the embedding time and twice the vector memory of bge-small for
2.8–3.4 points of nDCG@10. The args.me pass shared the machine with the ArguAna quality
run for most of its 74 minutes; treat its rate as a lower bound.

## Validity notes

- **Recall and quality numbers do not depend on the machine's speed**; they hold for the
  battery-powered runs. Timings do, and none are reported from them.
- **Graph builds vary.** HNSW construction is multi-threaded in all three engines; two
  OpenSearch builds differed by 0.013 recall@10 at `ef_search = 40`, and quality runs
  differ by up to 0.003 nDCG@10 between rebuilds.
- **The ANN corpus is not the quality corpus.** It leaves out 986 near-duplicates of the
  ANN query set ([ADR 4](docs/adr/0004-datasets.md)); the Touché quality run uses all
  382,545 documents.
- **OpenSearch `post_filter`.** Placed beside a k-NN query, `post_filter` returned
  fewer rows than pass the filter among that query's own unfiltered top 10 (1 of 4 in
  one traced query; 2.2 against 5.2 on average over 50 queries on a 50,000-vector slice).
  The same filter in a `bool` query returns all of them, and that form is what the
  post-filter row measures. Not investigated further here.
- **Quality comparisons have no significance tests.** Differences of a few thousandths
  of nDCG@10 are noise; Touché's 49 topics make its column the noisiest.
