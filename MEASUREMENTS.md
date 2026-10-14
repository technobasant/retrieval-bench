# Measurements

Every number in the README comes from this file, and every number here comes from a
JSON file in [`results/`](results/) written by `rbench`. `rbench report` draws the charts
and writes [`results/tables.md`](results/tables.md) from the same files; the tables here
are taken from it.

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
| Power | mains, Low Power Mode off, checked before and after every timed run (`environment.power` and `power` in each `ann_*.json` / `churn_*.json`) |
| Round-trip floors | `SELECT 1` 0.15–0.25 ms, Qdrant `collection_exists` over gRPC 0.17 ms, OpenSearch `GET /` 0.28 ms (`floor_ms`) |

Part of this work ran on battery, where macOS switches on Low Power Mode: pgvector's p50
at `ef_search = 10` went from 1.26 ms to 5.65 ms between two runs. Those runs were
discarded, and the harness refuses to time anything unless on mains power
([ADR 3](docs/adr/0003-latency-measurement.md)). Every timing below was taken on mains
power.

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

## 2. Recall vs latency

1,000 ArguAna queries over 381,559 vectors, one client, recall@10 against exact kNN
(`results/ann_*.json`, `sweep`). Each point: a full warm-up pass, then five timed
passes interleaved across the sweep; p50, p95 and QPS are medians of the five.

![recall vs latency](results/recall_latency.png)

| `ef_search` | pgvector HNSW recall | p50 ms | p95 ms | Qdrant recall | p50 ms | p95 ms | OpenSearch recall | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.900 | 0.45 | 0.74 | 0.861 | 0.72 | 1.63 | 0.824 | 0.82 | 1.56 |
| 20 | 0.948 | 0.51 | 0.82 | 0.934 | 0.61 | 1.00 | 0.919 | 0.75 | 1.49 |
| 40 | **0.978** | **0.66** | **1.22** | **0.974** | **0.68** | **1.50** | **0.965** | **0.79** | **1.44** |
| 80 | 0.990 | 0.94 | 1.87 | 0.990 | 0.92 | 2.03 | 0.985 | 0.88 | 1.57 |
| 160 | 0.997 | 1.54 | 3.03 | 0.996 | 1.27 | 2.19 | 0.992 | 1.04 | 1.81 |
| 320 | 0.998 | 2.59 | 4.44 | 0.998 | 2.13 | 3.31 | 0.997 | 1.30 | 2.40 |
| 640 | 0.999 | 4.65 | 9.05 | 0.999 | 3.36 | 4.61 | 0.999 | 2.16 | 2.98 |

| IVFFlat `probes` (of 400 lists) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| recall@10 | 0.580 | 0.736 | 0.855 | 0.935 | **0.972** | 0.992 | 0.998 |
| p50 ms | 0.51 | 0.68 | 1.14 | 2.06 | **3.78** | 7.28 | 14.86 |
| p95 ms | 0.73 | 1.23 | 2.12 | 4.50 | **7.52** | 13.67 | 28.46 |

Single-client QPS is in `results/tables.md`; at the operating points it is 1,289
(pgvector HNSW), 1,177 (Qdrant), 1,110 (OpenSearch) and 218 (IVFFlat).

- **At recall@10 ≈ 0.97 the three HNSW engines are within 0.13 ms of each other at the
  median** (0.66, 0.68, 0.79 ms) and within 0.3 ms at p95, on top of round-trip floors of
  0.15–0.28 ms. On this corpus, in memory, single-node, HNSW latency does not separate
  them.
- **They diverge at high recall.** Past 0.99, pgvector's cost grows fastest: at
  `ef_search = 640`, p95 9.05 ms against 4.61 (Qdrant) and 2.98 (OpenSearch).
- **IVFFlat is 5.7× slower than pgvector's own HNSW at the same recall** (3.78 against
  0.66 ms) and builds 4× faster (section 3).
- **The same `ef_search` buys different recall**: 0.82 to 0.90 at 10. Below 20, Qdrant
  and OpenSearch get no faster; their median p50 at 10 is above their p50 at 20. Not
  explained here.

Operating points (smallest swept value with recall@10 ≥ 0.95), used for filtering,
concurrency and updates: **`ef_search = 40`** for all three HNSW engines,
**`probes = 16`** for IVFFlat.

Touché's 49 question-shaped topics at those points: pgvector HNSW 0.980, IVFFlat 0.986,
Qdrant 0.998, OpenSearch 0.990 — at least the recall of the long ArguAna arguments; with
49 queries, an indication rather than a figure.

![recall curve](results/recall_curve.png)

## 3. Build time and footprint

Median of three builds from scratch (`builds`, `build_median_s`). *Load* is getting rows
in (COPY and `VACUUM ANALYZE`; gRPC upload; bulk indexing with four threads); *index* is
building the graph or lists (`CREATE INDEX`; Qdrant from setting `m` to green; OpenSearch's
force-merge to one segment). OpenSearch also builds a graph per segment during load, so
its split is not comparable; compare totals.

| engine | load s | index s | total s | on disk | in memory |
|---|---:|---:|---:|---|---:|
| pgvector HNSW | 7.1 | 59.4 | **65.9** | index 739 MiB + table 597 MiB = 1,344 MiB with the primary key | 964 MiB |
| pgvector IVFFlat | 7.0 | 10.5 | **15.9** | index 598 MiB + table 597 MiB = 1,203 MiB | 955 MiB |
| Qdrant | 20.1 | 55.5 | **75.6** | collection directory 821 MiB (2 segments) | 462 MiB |
| OpenSearch | 64.9 | 28.9 | **90.7** | store 1,181 MiB (one segment), native graph 614 MiB | 3,820 MiB |

Raw vectors: 381,559 × 384 × 4 bytes = 559 MiB. Memory is `docker stats` after the runs,
which leaves out inactive page cache, so file-backed data an engine maps rather than
allocates is only partly counted; treat the column as a lower bound, Qdrant's especially.
OpenSearch starts from its fixed 2 GiB heap. pgvector stores every vector twice, in the
table and in the index.

Build times vary: OpenSearch's three force-merges took 25.8, 114.5 and 28.9 s, and
pgvector's first HNSW build (69.1 s) was its slowest.

## 4. Filtered search

The filter keeps rows with `bucket` below 50, 10 or 1, at each engine's operating point.
Recall is against exact kNN over the rows that pass; *rows* is the mean number returned
of the 10 asked for. Latency is p50 in ms.

![filtered](results/filtered.png)

| engine, strategy | 50% recall | rows | p50 | 10% recall | rows | p50 | 1% recall | rows | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pgvector HNSW, iterative scan off | 0.966 | 10.0 | 0.69 | 0.391 | 3.91 | 0.63 | 0.038 | 0.38 | 0.65 |
| pgvector HNSW, `relaxed_order` | 0.966 | 10.0 | 0.68 | **0.949** | 10.0 | 1.26 | **0.964** | 10.0 | 8.77 |
| pgvector HNSW, `strict_order` | 0.966 | 10.0 | 0.66 | 0.908 | 10.0 | 1.45 | 0.896 | 10.0 | 9.22 |
| pgvector IVFFlat, iterative scan off | 0.968 | 10.0 | 3.72 | 0.942 | 10.0 | 3.80 | 0.840 | 10.0 | 4.23 |
| pgvector IVFFlat, `relaxed_order` | 0.968 | 10.0 | 3.66 | 0.942 | 10.0 | 3.81 | 0.840 | 10.0 | 4.38 |
| Qdrant, payload index | 0.936 | 10.0 | 0.72 | 0.925 | 10.0 | 0.64 | **1.000** | 10.0 | 0.82 |
| OpenSearch, efficient filter | 0.942 | 10.0 | 0.84 | 0.745 | 10.0 | 0.81 | **1.000** | 10.0 | 1.01 |
| OpenSearch, bool filter (post-filter) | 0.511 | 5.13 | 0.82 | 0.099 | 0.98 | 0.70 | 0.010 | 0.10 | 0.74 |

- **Post-filtering collapses exactly as arithmetic says, and fast.** HNSW at
  `ef_search = 40` yields 40 candidates; 10% pass, so pgvector returns 3.9 rows instead
  of 10, and 0.4 at 1%. OpenSearch's k-NN clause returns its top 10, then the filter
  runs: 5.1, 1.0, 0.1 rows. Nothing errors, and the short answers come back as quickly as
  full ones.
- **pgvector's iterative scan restores recall and charges for it.** `relaxed_order`
  reaches 0.949 at 10% and 0.964 at 1%, at 1.9× and 13× the unfiltered p50 (0.66 ms);
  `strict_order` costs more and recalls less (0.908, 0.896). Every filtered query used
  the vector index (`plan` in the JSON); there is no B-tree on `bucket` to prefer.
- **IVFFlat does not collapse at 16 probes**: 16 lists hold about 15,000 rows, so even
  1% leaves 150 candidates and the iterative scan has nothing to add. Its recall at 1%
  (0.840) is lost to the lists it did not probe.
- **Qdrant and OpenSearch switch to exact search when the filter is very selective**:
  1.000 at 1% in about a millisecond. Their weak spot is the middle: Qdrant holds
  0.925–0.936 at 50% and 10% (0.974 unfiltered at the same `ef`), and OpenSearch's
  filtered graph walk drops to 0.745 at 10%, nearly a quarter below its unfiltered 0.965.

## 5. Concurrency

1, 2, 4, 8 and 16 client processes, one connection each, each running the 1,000
queries in its own rotation after 100 warm-up queries; three runs per level, medians
(`concurrency`).

![concurrency](results/concurrency.png)

| clients | pgvector HNSW QPS | p95 ms | Qdrant QPS | p95 ms | OpenSearch QPS | p95 ms | IVFFlat QPS | p95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,376 | 1.27 | 1,405 | 1.02 | 1,148 | 1.33 | 217 | 7.49 |
| 2 | 2,403 | 1.36 | 2,845 | 0.93 | 2,444 | 1.03 | 413 | 7.65 |
| 4 | 4,209 | 1.54 | 4,033 | 1.61 | 3,447 | 2.04 | **732** | 9.02 |
| 8 | 4,483 | 2.94 | **5,643** | 2.08 | **4,920** | 2.42 | 519 | 55.75 |
| 16 | 3,205 | 13.04 | 4,629 | 5.51 | 3,714 | 11.14 | 502 | 79.58 |

- **Qdrant scales furthest**: 5,643 QPS at 8 clients with p95 2.1 ms, 26% more than
  pgvector's 4,483 at the same point.
- **pgvector HNSW scales to 4 clients**, one per CPU (4,209 QPS, 3.1× one client), and
  then flattens.
- **Everything falls at 16.** The engines have 4 CPUs each, and the 16 client processes
  share the host with the Docker VM; how much of the drop is the client side is not
  separated here.
- **IVFFlat saturates at 4 clients** and its p95 jumps to 56 ms at 8: each query scans
  about 15,000 vectors.

## 6. Updates while querying

Build on the first 90% of rows (343,403), then insert the remaining 38,156 from a
separate process in batches of 500, through each engine's normal write path, while one
client queries at the operating point (`results/churn_*.json`). Recall *before* is
against exact kNN over the 90%; *after* is over the full corpus, right after the last
write was acknowledged and again once the engine says it has settled.

| engine | insert rows/s | p50 / p95 ms before | during inserts | after last ack | recall after ack | settle | p50 / p95 after settle | recall after settle |
|---|---:|---|---|---|---:|---:|---|---:|
| pgvector HNSW | 639 | 0.61 / 0.95 | 0.59 / 1.13 | 0.60 / 1.04 | 0.978 | 0 s | 0.57 / 0.91 | 0.978 |
| pgvector IVFFlat | 19,151 | 2.86 / 4.69 | 3.89 / 5.92 | 3.93 / 6.06 | 0.968 | 0 s | 4.27 / 8.47 | 0.968 |
| Qdrant | 15,921 | 0.66 / 0.94 | 1.18 / 3.38 | 2.30 / 3.77 | 0.971 | 86.1 s | 0.80 / 2.40 | 0.964 |
| OpenSearch (1 s refresh) | 3,086 | 1.20 / 1.97 | 1.15 / 3.05 | 1.57 / 3.60 | 0.965 | 0 s | 1.72 / 2.56 | 0.965 |

Before/after figures are one pass each, not five.

- **pgvector writes slowly and queries as if nothing happened.** Each insert updates the
  HNSW graph before it commits: 639 rows/s, a 60-second insert during which 84,797 queries
  ran with p50 unchanged. Everything acknowledged is searchable at once.
- **Qdrant ingests 25× faster and pays at query time.** New points land in a segment
  searched by brute force until the optimiser indexes it: p50 rose from 0.66 to 2.30 ms
  after the last insert, and took 86 s to come back to 0.80 ms.
- **OpenSearch sits between**: 3,086 rows/s, new rows searchable within the one-second
  refresh, query p95 up by about 1 ms while indexing.
- **IVFFlat takes inserts nearly for free** (19,151 rows/s), because a new row only joins
  its nearest list; the lists are not re-trained, so heavy churn would drift.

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

- **Graph builds vary.** HNSW construction is multi-threaded in all three engines. Three
  OpenSearch builds gave recall@10 0.949, 0.962 and 0.965 at `ef_search = 40`, Qdrant 0.964
  and 0.974; quality runs differ by up to 0.003 nDCG@10 between rebuilds. Recall gaps of a
  point between engines at one setting are inside that.
- **The client shares the machine.** Latency includes host-to-VM forwarding and a Python
  client; the floors in [Environment](#environment) show the size of that, and the
  16-client drop in section 5 may be partly the client.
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
