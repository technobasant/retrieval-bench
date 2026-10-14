## Build and footprint

| engine | load s | index s | total s | sizes | container memory | floor ms |
|---|---:|---:|---:|---|---:|---:|
| pgvector-hnsw | – | – | – | index_bytes 739 MiB, table_bytes 597 MiB, total_bytes 1,344 MiB | 961 MiB | – |
| pgvector-ivfflat | – | – | – | index_bytes 598 MiB, table_bytes 597 MiB, total_bytes 1,203 MiB | 948 MiB | – |
| qdrant-hnsw | – | – | – | disk_bytes 821 MiB | 454 MiB | – |
| opensearch-hnsw | – | – | – | store_bytes 1,181 MiB, graph_memory_bytes 614 MiB | 3,627 MiB | – |

## Recall vs latency (single client)

| engine | knob | value | recall@10 | p50 ms | p95 ms | QPS |
|---|---|---:|---:|---:|---:|---:|
| pgvector-hnsw | ef | 10 | 0.895 | – | – | – |
| pgvector-hnsw | ef | 20 | 0.949 | – | – | – |
| pgvector-hnsw | ef | 40 | 0.979 | – | – | – |
| pgvector-hnsw | ef | 80 | 0.991 | – | – | – |
| pgvector-hnsw | ef | 160 | 0.997 | – | – | – |
| pgvector-hnsw | ef | 320 | 0.999 | – | – | – |
| pgvector-hnsw | ef | 640 | 0.999 | – | – | – |
| pgvector-ivfflat | probes | 1 | 0.618 | – | – | – |
| pgvector-ivfflat | probes | 2 | 0.760 | – | – | – |
| pgvector-ivfflat | probes | 4 | 0.871 | – | – | – |
| pgvector-ivfflat | probes | 8 | 0.941 | – | – | – |
| pgvector-ivfflat | probes | 16 | 0.975 | – | – | – |
| pgvector-ivfflat | probes | 32 | 0.991 | – | – | – |
| pgvector-ivfflat | probes | 64 | 0.999 | – | – | – |
| qdrant-hnsw | ef | 10 | 0.846 | – | – | – |
| qdrant-hnsw | ef | 20 | 0.924 | – | – | – |
| qdrant-hnsw | ef | 40 | 0.964 | – | – | – |
| qdrant-hnsw | ef | 80 | 0.986 | – | – | – |
| qdrant-hnsw | ef | 160 | 0.995 | – | – | – |
| qdrant-hnsw | ef | 320 | 0.998 | – | – | – |
| qdrant-hnsw | ef | 640 | 0.999 | – | – | – |
| opensearch-hnsw | ef | 10 | 0.812 | – | – | – |
| opensearch-hnsw | ef | 20 | 0.919 | – | – | – |
| opensearch-hnsw | ef | 40 | 0.962 | – | – | – |
| opensearch-hnsw | ef | 80 | 0.984 | – | – | – |
| opensearch-hnsw | ef | 160 | 0.995 | – | – | – |
| opensearch-hnsw | ef | 320 | 0.998 | – | – | – |
| opensearch-hnsw | ef | 640 | 0.999 | – | – | – |

## Filtered search at the operating point

| engine | strategy | keeps | recall@10 | rows returned | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| pgvector-hnsw | post | 50% | 0.967 | 10.00 | – | – |
| pgvector-hnsw | relaxed | 50% | 0.967 | 10.00 | – | – |
| pgvector-hnsw | strict | 50% | 0.967 | 10.00 | – | – |
| pgvector-hnsw | post | 10% | 0.391 | 3.92 | – | – |
| pgvector-hnsw | relaxed | 10% | 0.949 | 10.00 | – | – |
| pgvector-hnsw | strict | 10% | 0.908 | 10.00 | – | – |
| pgvector-hnsw | post | 1% | 0.038 | 0.38 | – | – |
| pgvector-hnsw | relaxed | 1% | 0.964 | 10.00 | – | – |
| pgvector-hnsw | strict | 1% | 0.899 | 10.00 | – | – |
| pgvector-ivfflat | post | 50% | 0.969 | 10.00 | – | – |
| pgvector-ivfflat | relaxed | 50% | 0.969 | 10.00 | – | – |
| pgvector-ivfflat | post | 10% | 0.947 | 10.00 | – | – |
| pgvector-ivfflat | relaxed | 10% | 0.947 | 10.00 | – | – |
| pgvector-ivfflat | post | 1% | 0.845 | 10.00 | – | – |
| pgvector-ivfflat | relaxed | 1% | 0.845 | 10.00 | – | – |
| qdrant-hnsw | default | 50% | 0.926 | 10.00 | – | – |
| qdrant-hnsw | default | 10% | 0.927 | 10.00 | – | – |
| qdrant-hnsw | default | 1% | 1.000 | 10.00 | – | – |
| opensearch-hnsw | efficient | 50% | 0.940 | 10.00 | – | – |
| opensearch-hnsw | post | 50% | 0.509 | 5.12 | – | – |
| opensearch-hnsw | efficient | 10% | 0.743 | 10.00 | – | – |
| opensearch-hnsw | post | 10% | 0.098 | 0.98 | – | – |
| opensearch-hnsw | efficient | 1% | 1.000 | 10.00 | – | – |
| opensearch-hnsw | post | 1% | 0.010 | 0.10 | – | – |

## Concurrency at the operating point

| engine | operating point | clients | QPS | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|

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
