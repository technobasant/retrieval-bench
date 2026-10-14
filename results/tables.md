## Build and footprint

| engine | load s | index s | total s | sizes | container memory | floor ms |
|---|---:|---:|---:|---|---:|---:|
| pgvector-hnsw | 7.1 | 59.4 | 65.9 | index_bytes 739 MiB, table_bytes 597 MiB, total_bytes 1,344 MiB | 964 MiB | 0.15 |
| pgvector-ivfflat | 7.0 | 10.5 | 15.9 | index_bytes 598 MiB, table_bytes 597 MiB, total_bytes 1,203 MiB | 955 MiB | 0.25 |
| qdrant-hnsw | 20.1 | 55.5 | 75.6 | disk_bytes 821 MiB | 462 MiB | 0.17 |
| opensearch-hnsw | 64.9 | 28.9 | 90.7 | store_bytes 1,181 MiB, graph_memory_bytes 614 MiB | 3,820 MiB | 0.28 |

## Recall vs latency (single client)

| engine | knob | value | recall@10 | p50 ms | p95 ms | QPS |
|---|---|---:|---:|---:|---:|---:|
| pgvector-hnsw | ef | 10 | 0.900 | 0.45 | 0.74 | 1949 |
| pgvector-hnsw | ef | 20 | 0.948 | 0.51 | 0.82 | 1859 |
| pgvector-hnsw | ef | 40 | 0.978 | 0.66 | 1.22 | 1289 |
| pgvector-hnsw | ef | 80 | 0.990 | 0.94 | 1.87 | 886 |
| pgvector-hnsw | ef | 160 | 0.997 | 1.54 | 3.03 | 548 |
| pgvector-hnsw | ef | 320 | 0.998 | 2.59 | 4.44 | 346 |
| pgvector-hnsw | ef | 640 | 0.999 | 4.65 | 9.05 | 196 |
| pgvector-ivfflat | probes | 1 | 0.580 | 0.51 | 0.73 | 1709 |
| pgvector-ivfflat | probes | 2 | 0.736 | 0.68 | 1.23 | 1289 |
| pgvector-ivfflat | probes | 4 | 0.855 | 1.14 | 2.12 | 790 |
| pgvector-ivfflat | probes | 8 | 0.935 | 2.06 | 4.50 | 406 |
| pgvector-ivfflat | probes | 16 | 0.972 | 3.78 | 7.52 | 218 |
| pgvector-ivfflat | probes | 32 | 0.992 | 7.28 | 13.67 | 121 |
| pgvector-ivfflat | probes | 64 | 0.998 | 14.86 | 28.46 | 55 |
| qdrant-hnsw | ef | 10 | 0.861 | 0.72 | 1.63 | 1157 |
| qdrant-hnsw | ef | 20 | 0.934 | 0.61 | 1.00 | 1437 |
| qdrant-hnsw | ef | 40 | 0.974 | 0.68 | 1.50 | 1177 |
| qdrant-hnsw | ef | 80 | 0.990 | 0.92 | 2.03 | 873 |
| qdrant-hnsw | ef | 160 | 0.996 | 1.27 | 2.19 | 716 |
| qdrant-hnsw | ef | 320 | 0.998 | 2.13 | 3.31 | 427 |
| qdrant-hnsw | ef | 640 | 0.999 | 3.36 | 4.61 | 282 |
| opensearch-hnsw | ef | 10 | 0.824 | 0.82 | 1.56 | 1016 |
| opensearch-hnsw | ef | 20 | 0.919 | 0.75 | 1.49 | 1129 |
| opensearch-hnsw | ef | 40 | 0.965 | 0.79 | 1.44 | 1110 |
| opensearch-hnsw | ef | 80 | 0.985 | 0.88 | 1.57 | 1024 |
| opensearch-hnsw | ef | 160 | 0.992 | 1.04 | 1.81 | 808 |
| opensearch-hnsw | ef | 320 | 0.997 | 1.30 | 2.40 | 626 |
| opensearch-hnsw | ef | 640 | 0.999 | 2.16 | 2.98 | 435 |

## Filtered search at the operating point

| engine | strategy | keeps | recall@10 | rows returned | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| pgvector-hnsw | post | 50% | 0.966 | 10.00 | 0.69 | 1.70 |
| pgvector-hnsw | relaxed | 50% | 0.966 | 10.00 | 0.68 | 1.32 |
| pgvector-hnsw | strict | 50% | 0.966 | 10.00 | 0.66 | 1.18 |
| pgvector-hnsw | post | 10% | 0.391 | 3.91 | 0.63 | 1.09 |
| pgvector-hnsw | relaxed | 10% | 0.949 | 10.00 | 1.26 | 2.52 |
| pgvector-hnsw | strict | 10% | 0.908 | 10.00 | 1.45 | 3.33 |
| pgvector-hnsw | post | 1% | 0.038 | 0.38 | 0.65 | 1.17 |
| pgvector-hnsw | relaxed | 1% | 0.964 | 10.00 | 8.77 | 18.24 |
| pgvector-hnsw | strict | 1% | 0.896 | 10.00 | 9.22 | 18.81 |
| pgvector-ivfflat | post | 50% | 0.968 | 10.00 | 3.72 | 7.26 |
| pgvector-ivfflat | relaxed | 50% | 0.968 | 10.00 | 3.66 | 5.68 |
| pgvector-ivfflat | post | 10% | 0.942 | 10.00 | 3.80 | 6.21 |
| pgvector-ivfflat | relaxed | 10% | 0.942 | 10.00 | 3.81 | 6.33 |
| pgvector-ivfflat | post | 1% | 0.840 | 10.00 | 4.23 | 7.07 |
| pgvector-ivfflat | relaxed | 1% | 0.840 | 10.00 | 4.38 | 7.78 |
| qdrant-hnsw | default | 50% | 0.936 | 10.00 | 0.72 | 1.34 |
| qdrant-hnsw | default | 10% | 0.925 | 10.00 | 0.64 | 1.57 |
| qdrant-hnsw | default | 1% | 1.000 | 10.00 | 0.82 | 1.67 |
| opensearch-hnsw | efficient | 50% | 0.942 | 10.00 | 0.84 | 1.57 |
| opensearch-hnsw | post | 50% | 0.511 | 5.13 | 0.82 | 1.51 |
| opensearch-hnsw | efficient | 10% | 0.745 | 10.00 | 0.81 | 1.64 |
| opensearch-hnsw | post | 10% | 0.099 | 0.98 | 0.70 | 0.94 |
| opensearch-hnsw | efficient | 1% | 1.000 | 10.00 | 1.01 | 1.79 |
| opensearch-hnsw | post | 1% | 0.010 | 0.10 | 0.74 | 1.46 |

## Concurrency at the operating point

| engine | operating point | clients | QPS | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| pgvector-hnsw | ef=40 | 1 | 1376 | 0.62 | 1.27 |
| pgvector-hnsw | ef=40 | 2 | 2403 | 0.71 | 1.36 |
| pgvector-hnsw | ef=40 | 4 | 4209 | 0.80 | 1.54 |
| pgvector-hnsw | ef=40 | 8 | 4483 | 1.13 | 2.94 |
| pgvector-hnsw | ef=40 | 16 | 3205 | 2.36 | 13.04 |
| pgvector-ivfflat | probes=16 | 1 | 217 | 4.08 | 7.49 |
| pgvector-ivfflat | probes=16 | 2 | 413 | 4.31 | 7.65 |
| pgvector-ivfflat | probes=16 | 4 | 732 | 4.65 | 9.02 |
| pgvector-ivfflat | probes=16 | 8 | 519 | 7.33 | 55.75 |
| pgvector-ivfflat | probes=16 | 16 | 502 | 16.55 | 79.58 |
| qdrant-hnsw | ef=40 | 1 | 1405 | 0.65 | 1.02 |
| qdrant-hnsw | ef=40 | 2 | 2845 | 0.65 | 0.93 |
| qdrant-hnsw | ef=40 | 4 | 4033 | 0.85 | 1.61 |
| qdrant-hnsw | ef=40 | 8 | 5643 | 1.29 | 2.08 |
| qdrant-hnsw | ef=40 | 16 | 4629 | 2.52 | 5.51 |
| opensearch-hnsw | ef=40 | 1 | 1148 | 0.72 | 1.33 |
| opensearch-hnsw | ef=40 | 2 | 2444 | 0.76 | 1.03 |
| opensearch-hnsw | ef=40 | 4 | 3447 | 0.92 | 2.04 |
| opensearch-hnsw | ef=40 | 8 | 4920 | 1.39 | 2.42 |
| opensearch-hnsw | ef=40 | 16 | 3714 | 2.76 | 11.14 |

## Quality: scifact (5,183 docs, 300 queries)

| method | nDCG@10 | recall@100 |
|---|---:|---:|
| vector, exact kNN | 0.7127 | 0.9417 |
| vector, pgvector-hnsw | 0.7127 | 0.9417 |
| Postgres full-text, OR + ts_rank norm 1 | 0.6044 | 0.8572 |
| Postgres full-text, OR + ts_rank_cd | 0.3297 | 0.7557 |
| Postgres full-text, AND (websearch_to_tsquery) | 0.0724 | 0.0728 |
| vector, qdrant-hnsw | 0.7127 | 0.9417 |
| vector, opensearch-hnsw | 0.7127 | 0.9450 |
| BM25, OpenSearch | 0.6826 | 0.9282 |
| hybrid, OpenSearch native RRF | 0.7217 | 0.9683 |
| hybrid, RRF(exact vector, BM25) | 0.7258 | 0.9683 |
| hybrid, RRF(pgvector, Postgres ts_rank) | 0.6896 | 0.9483 |
| hybrid, RRF(pgvector, Postgres ts_rank_cd) | 0.5798 | 0.9450 |
| vector, exact kNN (bge-base) | 0.7404 | 0.9667 |
| hybrid, RRF(exact bge-base, BM25) | 0.7411 | 0.9733 |

## Quality: arguana (8,674 docs, 1,406 queries)

| method | nDCG@10 | recall@100 |
|---|---:|---:|
| vector, exact kNN | 0.6046 | 0.9879 |
| vector, pgvector-hnsw | 0.6035 | 0.9886 |
| Postgres full-text, OR + ts_rank norm 1 | 0.2744 | 0.7959 |
| vector, qdrant-hnsw | 0.6045 | 0.9879 |
| vector, opensearch-hnsw | 0.6050 | 0.9886 |
| BM25, OpenSearch | 0.4803 | 0.9587 |
| hybrid, OpenSearch native RRF | 0.5785 | 0.9900 |
| hybrid, RRF(exact vector, BM25) | 0.5824 | 0.9900 |
| hybrid, RRF(pgvector, Postgres ts_rank) | 0.4672 | 0.9829 |
| vector, exact kNN (bge-base) | 0.6383 | 0.9929 |
| hybrid, RRF(exact bge-base, BM25) | 0.6027 | 0.9900 |

## Quality: webis-touche2020 (382,545 docs, 49 queries)

| method | nDCG@10 | recall@100 |
|---|---:|---:|
| vector, exact kNN | 0.2616 | 0.4844 |
| vector, pgvector-hnsw | 0.2601 | 0.4844 |
| Postgres full-text, OR + ts_rank norm 1 | 0.1107 | 0.3526 |
| vector, qdrant-hnsw | 0.2603 | 0.4844 |
| vector, opensearch-hnsw | 0.2616 | 0.4844 |
| BM25, OpenSearch | 0.3364 | 0.5612 |
| hybrid, OpenSearch native RRF | 0.3370 | 0.5643 |
| hybrid, RRF(exact vector, BM25) | 0.3346 | 0.5643 |
| hybrid, RRF(pgvector, Postgres ts_rank) | 0.2422 | 0.4622 |
