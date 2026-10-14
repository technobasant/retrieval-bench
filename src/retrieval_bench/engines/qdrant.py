"""Qdrant over gRPC: HNSW with a payload index on `bucket`.

Bulk load follows Qdrant's guidance: upload with the graph disabled (m = 0), then set m
and time how long the optimiser takes to report the collection green. The payload
index exists before the graph is built, so Qdrant adds its filter-aware extra links,
and its query planner can switch to an exact scan over the payload index when a
filter is selective.
"""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .base import BuildStats, Query


class Qdrant:
    def __init__(
        self,
        collection: str = "docs",
        host: str = "localhost",
        port: int = 16333,
        grpc_port: int = 16334,
        m: int = 16,
        ef_construct: int = 100,
        payload_index: bool = True,
    ) -> None:
        self.collection = collection
        self.name = "qdrant-hnsw" if payload_index else "qdrant-hnsw-nopayloadidx"
        self.m, self.ef_construct, self.payload_index = m, ef_construct, payload_index
        self.client = QdrantClient(
            host=host, port=port, grpc_port=grpc_port, prefer_grpc=True, timeout=600
        )

    def strategies(self) -> list[str]:
        return ["default"]

    def build(
        self,
        vectors: NDArray[np.float32],
        buckets: NDArray[np.int64],
        texts: list[str] | None = None,
    ) -> BuildStats:
        c, n = self.collection, vectors.shape[0]
        if self.client.collection_exists(c):
            self.client.delete_collection(c)
        self.client.create_collection(
            c,
            vectors_config=qm.VectorParams(size=vectors.shape[1], distance=qm.Distance.DOT),
            hnsw_config=qm.HnswConfigDiff(m=0, ef_construct=self.ef_construct),
        )
        if self.payload_index:
            self.client.create_payload_index(
                c,
                "bucket",
                field_schema=qm.IntegerIndexParams(
                    type=qm.IntegerIndexType.INTEGER, lookup=False, range=True
                ),
                wait=True,
            )
        t0 = time.perf_counter()
        self.client.upload_collection(
            c,
            vectors=vectors,
            payload=({"bucket": int(b)} for b in buckets),
            ids=range(n),
            batch_size=512,
            wait=True,
        )
        load_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.client.update_collection(c, hnsw_config=qm.HnswConfigDiff(m=self.m))
        index_s = self._wait_green(t0)
        info = self.client.get_collection(c)
        notes = {
            "segments": str(info.segments_count),
            "indexed_vectors": str(info.indexed_vectors_count),
            "index_params": f"m = {self.m}, ef_construct = {self.ef_construct}",
        }
        return BuildStats(load_s, index_s, self.sizes(), notes)

    def sizes(self) -> dict[str, int]:
        from ..envinfo import du_bytes

        path = f"/qdrant/storage/collections/{self.collection}"
        return {"disk_bytes": du_bytes("rbench-qdrant", path)}

    def insert(self, start: int, vectors: NDArray[np.float32], buckets: NDArray[np.int64]) -> None:
        self.client.upsert(
            self.collection,
            points=qm.Batch(
                ids=list(range(start, start + len(vectors))),
                vectors=vectors.tolist(),
                payloads=[{"bucket": int(b)} for b in buckets],
            ),
            wait=True,
        )

    def settle(self) -> None:
        # New points land in an appendable segment searched by brute force until the
        # optimiser indexes it; wait for that.
        self._wait_green(time.perf_counter())

    def drop(self) -> None:
        self.client.delete_collection(self.collection)

    def ping(self) -> None:
        self.client.collection_exists(self.collection)

    def _wait_green(self, t0: float) -> float:
        """Seconds until the collection is green and the indexed count stops moving.

        The optimiser starts asynchronously, so a single green poll right after the
        update can be stale; three stable polls in a row end the wait, and the time
        recorded is the first of them.
        """
        last, stable, first_stable = -1, 0, 0.0
        while stable < 3:
            time.sleep(0.5)
            info = self.client.get_collection(self.collection)
            count = info.indexed_vectors_count or 0
            if info.status == qm.CollectionStatus.GREEN and count == last:
                if stable == 0:
                    first_stable = time.perf_counter()
                stable += 1
            else:
                stable = 0
            last = count
        return first_stable - t0

    def search(self, q: Query) -> list[int]:
        flt = None
        if q.bucket_lt is not None:
            flt = qm.Filter(must=[qm.FieldCondition(key="bucket", range=qm.Range(lt=q.bucket_lt))])
        res = self.client.query_points(
            self.collection,
            query=q.vector.tolist(),
            limit=q.k,
            query_filter=flt,
            search_params=qm.SearchParams(hnsw_ef=q.ef, exact=False),
            with_payload=False,
            with_vectors=False,
        )
        return [int(p.id) for p in res.points]

    def close(self) -> None:
        self.client.close()
