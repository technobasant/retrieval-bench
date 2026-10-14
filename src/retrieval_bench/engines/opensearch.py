"""OpenSearch: k-NN (Faiss HNSW) plus BM25 on the same index, and native hybrid search.

Filter strategies:
  efficient  filter inside the knn clause; OpenSearch picks exact search over the
             filtered set or filtered HNSW traversal per segment.
  post       the knn clause in a bool query with the filter beside it: the classic
             top-k-then-filter that returns fewer than k hits when the filter is
             selective. (The `post_filter` parameter returned fewer rows still: 1 of
             the 4 passing rows of one traced query's top 10. Not explained here, and
             not what this strategy is meant to show.)
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray
from opensearchpy import OpenSearch, helpers

from .base import BuildStats, Query

URL = "http://localhost:19200"
RRF_PIPELINE = "rbench-rrf"


class OpenSearchEngine:
    def __init__(
        self,
        index: str = "docs",
        url: str = URL,
        m: int = 16,
        ef_construction: int = 100,
    ) -> None:
        self.index = index
        self.name = "opensearch-hnsw"
        self.m, self.ef_construction = m, ef_construction
        self.client = OpenSearch(hosts=[url], timeout=3600, http_compress=False)

    def strategies(self) -> list[str]:
        return ["efficient", "post"]

    def build(
        self,
        vectors: NDArray[np.float32],
        buckets: NDArray[np.int64],
        texts: list[str] | None = None,
    ) -> BuildStats:
        idx, n = self.index, vectors.shape[0]
        # Graph construction threads per segment. The default is 1; pgvector and Qdrant
        # build with every core they are given, so this matches the four-CPU limit.
        self.client.cluster.put_settings(
            body={"persistent": {"knn.algo_param.index_thread_qty": 4}}
        )
        if self.client.indices.exists(index=idx):
            self.client.indices.delete(index=idx)
        props: dict[str, Any] = {
            "vec": {
                "type": "knn_vector",
                "dimension": int(vectors.shape[1]),
                "method": {
                    "name": "hnsw",
                    "engine": "faiss",
                    "space_type": "innerproduct",
                    "parameters": {"m": self.m, "ef_construction": self.ef_construction},
                },
            },
            "bucket": {"type": "integer"},
        }
        if texts is not None:
            props["body"] = {"type": "text", "analyzer": "english"}
        self.client.indices.create(
            index=idx,
            body={
                "settings": {
                    "index": {
                        "knn": True,
                        "number_of_shards": 1,
                        "number_of_replicas": 0,
                        "refresh_interval": "-1",
                    }
                },
                "mappings": {"properties": props},
            },
        )

        def actions() -> Iterator[dict[str, Any]]:
            for i in range(n):
                doc: dict[str, Any] = {
                    "_index": idx,
                    "_id": str(i),
                    "vec": vectors[i].tolist(),
                    "bucket": int(buckets[i]),
                }
                if texts is not None:
                    doc["body"] = texts[i]
                yield doc

        t0 = time.perf_counter()
        # Four bulk threads, matching the four CPUs; a single stream manages ~750 docs/s.
        for ok, item in helpers.parallel_bulk(
            self.client, actions(), thread_count=4, chunk_size=500, request_timeout=3600
        ):
            if not ok:
                raise RuntimeError(item)
        self.client.indices.refresh(index=idx)
        load_s = time.perf_counter() - t0

        # Graphs are built per segment as segments are written, so some of the build
        # cost sits in load_s; force-merging to one segment rebuilds a single graph.
        t0 = time.perf_counter()
        self.client.indices.forcemerge(index=idx, max_num_segments=1, request_timeout=7200)
        self.client.indices.refresh(index=idx)
        index_s = time.perf_counter() - t0
        self.client.transport.perform_request("GET", f"/_plugins/_knn/warmup/{idx}")
        return BuildStats(
            load_s,
            index_s,
            self.sizes(),
            {
                "index_params": f"m = {self.m}, ef_construction = {self.ef_construction}",
                "segments": "1 (force-merged)",
            },
        )

    def sizes(self) -> dict[str, int]:
        # Store stats lag a fresh merge; flush first so the numbers include it.
        self.client.indices.flush(index=self.index)
        store = self.client.indices.stats(index=self.index, metric="store")
        stats = self.client.transport.perform_request("GET", "/_plugins/_knn/stats")
        graph_kb = sum(
            float(node.get("indices_in_cache", {}).get(self.index, {}).get("graph_memory_usage", 0))
            for node in stats["nodes"].values()
        )
        return {
            "store_bytes": int(store["_all"]["total"]["store"]["size_in_bytes"]),
            "graph_memory_bytes": int(graph_kb * 1024),
        }

    def insert(self, start: int, vectors: NDArray[np.float32], buckets: NDArray[np.int64]) -> None:
        actions = (
            {"_index": self.index, "_id": str(start + i), "vec": v.tolist(), "bucket": int(b)}
            for i, (v, b) in enumerate(zip(vectors, buckets, strict=True))
        )
        helpers.bulk(self.client, actions, chunk_size=500, request_timeout=600)

    def live(self) -> None:
        """Production refresh: new documents become searchable within a second."""
        self.client.indices.put_settings(
            index=self.index, body={"index": {"refresh_interval": "1s"}}
        )

    def settle(self) -> None:
        self.client.indices.refresh(index=self.index)

    def drop(self) -> None:
        self.client.indices.delete(index=self.index, ignore_unavailable=True)

    def ping(self) -> None:
        self.client.info()

    def search(self, q: Query) -> list[int]:
        knn: dict[str, Any] = {"vector": q.vector.tolist(), "k": q.k}
        if q.ef is not None:
            knn["method_parameters"] = {"ef_search": q.ef}
        query: dict[str, Any] = {"knn": {"vec": knn}}
        if q.bucket_lt is not None:
            flt = {"range": {"bucket": {"lt": q.bucket_lt}}}
            if q.strategy == "post":
                query = {"bool": {"must": [query], "filter": [flt]}}
            else:
                knn["filter"] = flt
        body: dict[str, Any] = {"size": q.k, "_source": False, "query": query}
        res = self.client.search(index=self.index, body=body, filter_path="hits.hits._id")
        return [int(h["_id"]) for h in res.get("hits", {}).get("hits", [])]

    def bm25(self, text: str, k: int) -> list[int]:
        body = {"size": k, "_source": False, "query": {"match": {"body": text}}}
        res = self.client.search(index=self.index, body=body, filter_path="hits.hits._id")
        return [int(h["_id"]) for h in res.get("hits", {}).get("hits", [])]

    def ensure_rrf_pipeline(self, rank_constant: int = 60) -> None:
        self.client.transport.perform_request(
            "PUT",
            f"/_search/pipeline/{RRF_PIPELINE}",
            body={
                "description": "Reciprocal rank fusion of BM25 and k-NN",
                "phase_results_processors": [
                    {
                        "score-ranker-processor": {
                            "combination": {"technique": "rrf", "rank_constant": rank_constant}
                        }
                    }
                ],
            },
        )

    def hybrid(self, text: str, vector: NDArray[np.float32], k: int, depth: int) -> list[int]:
        """Native hybrid query: BM25 and k-NN legs fused server-side by the RRF pipeline."""
        body = {
            "size": depth,
            "_source": False,
            "query": {
                "hybrid": {
                    "queries": [
                        {"match": {"body": text}},
                        {"knn": {"vec": {"vector": vector.tolist(), "k": depth}}},
                    ]
                }
            },
        }
        res = self.client.search(
            index=self.index,
            body=body,
            params={"search_pipeline": RRF_PIPELINE},
            filter_path="hits.hits._id",
        )
        return [int(h["_id"]) for h in res.get("hits", {}).get("hits", [])][:k]

    def close(self) -> None:
        self.client.close()
