"""Public retrieval datasets, downloaded on demand and never committed.

Each entry records the licence of the *original* source, checked by hand, because
the BEIR re-packaging tags every subset with one blanket licence. Only datasets
whose original licence allows publishing derived results are listed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx

DATA_DIR = Path("data")
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    licence: str
    source: str
    role: str


DATASETS: dict[str, DatasetInfo] = {
    "scifact": DatasetInfo(
        "scifact",
        "claims and annotations CC BY 4.0; abstracts ODC-By 1.0 (S2ORC)",
        "https://github.com/allenai/scifact/blob/master/LICENSE.md",
        "quality: hybrid vs vector vs BM25",
    ),
    "arguana": DatasetInfo(
        "arguana",
        "CC BY 4.0",
        "https://zenodo.org/records/3973258 (ArguAna Counterargs)",
        "quality: hybrid vs vector vs BM25; query set for ANN runs on the args.me corpus",
    ),
    "webis-touche2020": DatasetInfo(
        "webis-touche2020",
        "corpus CC BY 4.0 (args.me); topics and judgements CC BY 4.0 (Touché 2020)",
        "https://zenodo.org/records/4139439 and https://zenodo.org/records/6873564",
        "scale: ANN recall/latency, filtering, build cost (382k documents)",
    ),
}


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str

    @property
    def body(self) -> str:
        return f"{self.title}\n{self.text}" if self.title else self.text


def dataset_dir(name: str) -> Path:
    return DATA_DIR / name


def download(name: str) -> Path:
    """Fetch and unpack a BEIR zip into data/<name>/ unless it is already there."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    target = dataset_dir(name)
    if (target / "corpus.jsonl").exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", BEIR_URL.format(name=name), timeout=600, follow_redirects=True) as r:
        r.raise_for_status()
        payload = b"".join(r.iter_bytes())
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            # members look like "<name>/corpus.jsonl"; flatten to data/<name>/...
            rel = Path(*Path(member).parts[1:])
            if not rel.parts or member.endswith("/"):
                continue
            out = target / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(member))
    return target


def iter_corpus(name: str) -> Iterator[Doc]:
    with (dataset_dir(name) / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            yield Doc(str(row["_id"]), row.get("title") or "", row.get("text") or "")


def load_queries(name: str, ids: set[str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    with (dataset_dir(name) / "queries.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            qid = str(row["_id"])
            if ids is None or qid in ids:
                out[qid] = row["text"]
    return out


def load_qrels(name: str, split: str = "test") -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with (dataset_dir(name) / "qrels" / f"{split}.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def bucket(doc_id: str) -> int:
    """Synthetic metadata for filtered search: a stable 0..99 value per document.

    Derived from the id, not drawn from a seeded RNG, so every engine and every
    rerun sees the same value with no shared state. A filter `bucket < s` keeps
    about s% of the corpus.
    """
    return int.from_bytes(hashlib.sha1(doc_id.encode()).digest()[:4], "big") % 100
