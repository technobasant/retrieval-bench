"""Engine adapters. `make` builds one by name so worker processes can reconnect."""

from __future__ import annotations

from .base import BuildStats, Engine, Query

ENGINES = ("pgvector-hnsw", "pgvector-ivfflat", "qdrant-hnsw", "opensearch-hnsw")


def make(name: str, collection: str = "docs") -> Engine:
    if name in ("pgvector-hnsw", "pgvector-ivfflat"):
        from .pgvector import PgVector

        index = name.split("-")[1]
        return PgVector(index=index, table=f"{collection}_{index}")
    if name in ("qdrant-hnsw", "qdrant-hnsw-nopayloadidx"):
        from .qdrant import Qdrant

        noidx = name.endswith("nopayloadidx")
        return Qdrant(collection=collection + ("_noidx" if noidx else ""), payload_index=not noidx)
    if name == "opensearch-hnsw":
        from .opensearch import OpenSearchEngine

        return OpenSearchEngine(index=collection)
    raise KeyError(name)


__all__ = ["ENGINES", "BuildStats", "Engine", "Query", "make"]
