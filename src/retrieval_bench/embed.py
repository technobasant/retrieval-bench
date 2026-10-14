"""Embed each corpus and query set once; every engine then loads the same float32 arrays.

Vectors are L2-normalised, so inner product equals cosine and every engine can use
its inner-product (dot) metric on identical inputs.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import datasets


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    dim: int


# Revisions pinned to the commit on the Hugging Face hub; both models are MIT.
MODELS: dict[str, Model] = {
    "bge-small": Model("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384),
    "bge-base": Model("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", 768),
}
# BGE v1.5 recommends this prefix for short queries against passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_SEQ_LENGTH = 512


@dataclass(frozen=True)
class Embedded:
    ids: list[str]
    vectors: NDArray[np.float32]


def emb_dir(model: str, dataset: str) -> Path:
    return datasets.DATA_DIR / "emb" / model / dataset


def _encoder(model: str) -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    spec = MODELS[model]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = SentenceTransformer(spec.repo, revision=spec.revision, device=device)
    enc.max_seq_length = MAX_SEQ_LENGTH
    return enc


def _save(path: Path, ids: list[str], vecs: NDArray[np.float32], meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), vecs)
    path.with_suffix(".ids.json").write_text(json.dumps(ids))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def _load(path: Path) -> Embedded:
    ids = json.loads(path.with_suffix(".ids.json").read_text())
    vecs = np.load(path.with_suffix(".npy"), mmap_mode="r")
    return Embedded(ids, np.asarray(vecs, dtype=np.float32))


def query_ids_for(dataset: str) -> set[str] | None:
    """Only queries with test judgements are embedded; SciFact ships train queries too."""
    return set(datasets.load_qrels(dataset)) if dataset != "arguana" else None


def embed_dataset(model: str, dataset: str, batch_size: int = 64) -> dict[str, Any]:
    out = emb_dir(model, dataset)
    enc = _encoder(model)
    meta: dict[str, Any] = {"model": MODELS[model].repo, "revision": MODELS[model].revision}

    if not (out / "corpus.npy").exists():
        docs = list(datasets.iter_corpus(dataset))
        t0 = time.perf_counter()
        vecs = enc.encode(
            [d.body for d in docs],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        secs = time.perf_counter() - t0
        cmeta = meta | {"docs": len(docs), "seconds": round(secs, 1), "device": str(enc.device)}
        _save(out / "corpus", [d.id for d in docs], vecs, cmeta)

    if not (out / "queries.npy").exists():
        queries = datasets.load_queries(dataset, query_ids_for(dataset))
        qids = list(queries)
        t0 = time.perf_counter()
        qvecs = enc.encode(
            [QUERY_PREFIX + queries[q] for q in qids],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        secs = time.perf_counter() - t0
        _save(out / "queries", qids, qvecs, meta | {"queries": len(qids), "seconds": secs})

    return json.loads((out / "corpus.meta.json").read_text())  # type: ignore[no-any-return]


def load_corpus(model: str, dataset: str) -> Embedded:
    return _load(emb_dir(model, dataset) / "corpus")


def load_queries(model: str, dataset: str) -> Embedded:
    return _load(emb_dir(model, dataset) / "queries")
