"""PostgreSQL + pgvector: HNSW and IVFFlat, with 0.8's iterative index scans for filters.

Filter strategies:
  post     iterative scan off: the index returns ef_search (or probes x list) candidates,
           then the WHERE clause runs. Selective filters leave fewer than k rows.
  relaxed  iterative_scan = relaxed_order: keep scanning until k rows pass the filter
           (bounded by hnsw.max_scan_tuples / ivfflat.max_probes).
  strict   iterative_scan = strict_order (HNSW only): as relaxed, results kept in exact
           distance order.
"""

from __future__ import annotations

import time

import numpy as np
import psycopg
from numpy.typing import NDArray
from pgvector.psycopg import register_vector

from .base import BuildStats, Query

DSN = "postgresql://postgres:bench@localhost:15432/bench"
ITERATIVE = {"default": "off", "post": "off", "relaxed": "relaxed_order", "strict": "strict_order"}


class PgVector:
    def __init__(
        self,
        index: str = "hnsw",
        table: str | None = None,
        dsn: str = DSN,
        m: int = 16,
        ef_construction: int = 100,
        lists: int = 400,
    ) -> None:
        if index not in ("hnsw", "ivfflat"):
            raise ValueError(index)
        self.index = index
        self.name = f"pgvector-{index}"
        self.table = table or f"docs_{index}"
        self.m, self.ef_construction, self.lists = m, ef_construction, lists
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self._session: dict[str, str] = {}

    def _set(self, key: str, value: str) -> None:
        # SET takes no bind parameters; values come from this module, never from input.
        if self._session.get(key) != value:
            self.conn.execute(f"SET {key} = {value}")
            self._session[key] = value

    def strategies(self) -> list[str]:
        return ["post", "relaxed", "strict"] if self.index == "hnsw" else ["post", "relaxed"]

    def build(
        self,
        vectors: NDArray[np.float32],
        buckets: NDArray[np.int64],
        texts: list[str] | None = None,
    ) -> BuildStats:
        t, dim = self.table, vectors.shape[1]
        cols = f"id int PRIMARY KEY, bucket int NOT NULL, embedding vector({dim})"
        types = ["int4", "int4", "vector"]
        if texts is not None:
            cols += (
                ", body text, tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) "
                "STORED"
            )
            types.append("text")
        sql = psycopg.sql
        self.conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(t)))
        self.conn.execute(f"CREATE TABLE {t} ({cols})")

        t0 = time.perf_counter()
        names = "id, bucket, embedding" + (", body" if texts is not None else "")
        with (
            self.conn.cursor() as cur,
            cur.copy(f"COPY {t} ({names}) FROM STDIN WITH (FORMAT BINARY)") as copy,
        ):
            copy.set_types(types)
            for i in range(vectors.shape[0]):
                row: tuple[object, ...] = (i, int(buckets[i]), vectors[i])
                copy.write_row(row + ((texts[i],) if texts is not None else ()))
        if texts is not None:
            self.conn.execute(f"CREATE INDEX ON {t} USING gin (tsv)")
        self.conn.execute(f"VACUUM ANALYZE {t}")
        load_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        if self.index == "hnsw":
            with_ = f"m = {self.m}, ef_construction = {self.ef_construction}"
        else:
            with_ = f"lists = {self.lists}"
        self.conn.execute(
            f"CREATE INDEX {t}_vec ON {t} USING {self.index} (embedding vector_ip_ops) "
            f"WITH ({with_})"
        )
        index_s = time.perf_counter() - t0
        return BuildStats(load_s, index_s, self.sizes(), {"index_params": with_})

    def sizes(self) -> dict[str, int]:
        t = self.table
        row = self.conn.execute(
            "SELECT pg_relation_size(%s), pg_table_size(%s), pg_total_relation_size(%s)",
            (f"{t}_vec", t, t),
        ).fetchone()
        assert row is not None
        return {"index_bytes": row[0], "table_bytes": row[1], "total_bytes": row[2]}

    def _configure(self, q: Query) -> None:
        mode = ITERATIVE[q.strategy]
        if self.index == "hnsw":
            self._set("hnsw.ef_search", str(q.ef or 40))
            self._set("hnsw.iterative_scan", mode)
        else:
            if mode == "strict_order":
                raise ValueError("ivfflat supports relaxed_order only")
            self._set("ivfflat.probes", str(q.probes or 1))
            self._set("ivfflat.iterative_scan", mode)

    def _sql(self, q: Query) -> tuple[str, tuple[object, ...]]:
        where, args = "", tuple[object, ...]()
        if q.bucket_lt is not None:
            where, args = "WHERE bucket < %s", (q.bucket_lt,)
        sql = f"SELECT id FROM {self.table} {where} ORDER BY embedding <#> %s LIMIT %s"
        return sql, args + (q.vector, q.k)

    def search(self, q: Query) -> list[int]:
        self._configure(q)
        sql, args = self._sql(q)
        return [r[0] for r in self.conn.execute(sql, args)]

    def explain(self, q: Query) -> str:
        """The plan Postgres picks: the index, or a sequential scan plus sort."""
        self._configure(q)
        sql, args = self._sql(q)
        rows = self.conn.execute("EXPLAIN " + sql, args).fetchall()
        return "\n".join(r[0] for r in rows)

    def fts(self, text: str, k: int, ranker: str = "ts_rank") -> list[int]:
        """Postgres full-text search, three ways.

        ts_rank     terms ORed, ts_rank with length normalisation 1 (the best of the
                    variants measured here)
        ts_rank_cd  terms ORed, cover-density ranking, as most hybrid-search examples use
        and         websearch_to_tsquery: every term must match, so long queries miss
        """
        or_query = (
            "(SELECT replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery AS q)"
        )
        sql = {
            "ts_rank": f"SELECT id FROM {self.table}, {or_query} t "
            "WHERE tsv @@ t.q ORDER BY ts_rank(tsv, t.q, 1) DESC LIMIT %s",
            "ts_rank_cd": f"SELECT id FROM {self.table}, {or_query} t "
            "WHERE tsv @@ t.q ORDER BY ts_rank_cd(tsv, t.q) DESC LIMIT %s",
            "and": f"SELECT id FROM {self.table}, websearch_to_tsquery('english', %s) q "
            "WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s",
        }[ranker]
        return [r[0] for r in self.conn.execute(sql, (text, k))]

    def insert(self, start: int, vectors: NDArray[np.float32], buckets: NDArray[np.int64]) -> None:
        # Inserts go through the HNSW/IVFFlat index synchronously; nothing to settle.
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, bucket, embedding) VALUES (%s, %s, %s)",
                [
                    (start + i, int(b), v)
                    for i, (v, b) in enumerate(zip(vectors, buckets, strict=True))
                ],
            )

    def settle(self) -> None:
        return None

    def drop(self) -> None:
        self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")

    def ping(self) -> None:
        self.conn.execute("SELECT 1").fetchall()

    def close(self) -> None:
        self.conn.close()
