"""The contract every engine adapter implements.

Rows are addressed by their position in the embedded corpus (0..n-1) in every
engine, so results compare directly and map back to dataset ids in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Query:
    vector: NDArray[np.float32]
    k: int = 10
    ef: int | None = None  # HNSW search breadth: hnsw.ef_search / hnsw_ef / ef_search
    probes: int | None = None  # IVFFlat lists probed
    bucket_lt: int | None = None  # filter: keep rows whose bucket is below this
    strategy: str = "default"  # engine-specific filter strategy, see each adapter


@dataclass
class BuildStats:
    load_s: float
    index_s: float
    sizes: dict[str, int] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)


class Engine(Protocol):
    """A vector index under test. `name` identifies engine + index type in results."""

    name: str

    def build(
        self,
        vectors: NDArray[np.float32],
        buckets: NDArray[np.int64],
        texts: list[str] | None = None,
    ) -> BuildStats:
        """Create the collection from scratch, load rows, build the index."""
        ...

    def search(self, q: Query) -> list[int]:
        """Return row positions, best first."""
        ...

    def strategies(self) -> list[str]:
        """Filter strategies this engine offers (the first is its default)."""
        ...

    def sizes(self) -> dict[str, int]:
        """On-disk and in-memory footprint the engine itself reports."""
        ...

    def ping(self) -> None:
        """The cheapest round trip the client can make: the latency floor."""
        ...

    def insert(self, start: int, vectors: NDArray[np.float32], buckets: NDArray[np.int64]) -> None:
        """Add rows start..start+len-1 to a built collection, through the normal write path."""
        ...

    def settle(self) -> None:
        """Make every acknowledged write searchable and let background indexing finish."""
        ...

    def drop(self) -> None:
        """Delete the collection so the next engine starts with free memory."""
        ...

    def close(self) -> None: ...
