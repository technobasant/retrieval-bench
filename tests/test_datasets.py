import json
from collections import Counter
from pathlib import Path

import pytest

from retrieval_bench import datasets


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    root = tmp_path / "toy"
    (root / "qrels").mkdir(parents=True)
    docs = [
        {"_id": "d1", "title": "Title one", "text": "Body one"},
        {"_id": "d2", "title": "", "text": "Body two"},
    ]
    (root / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n")
    queries = [{"_id": "q1", "text": "first"}, {"_id": "q2", "text": "second"}]
    (root / "queries.jsonl").write_text("\n".join(json.dumps(q) for q in queries) + "\n")
    (root / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t0\nq2\td2\t1\n"
    )
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path)
    return "toy"


def test_corpus_body_joins_title_and_text(tiny: str) -> None:
    docs = list(datasets.iter_corpus(tiny))
    assert [d.id for d in docs] == ["d1", "d2"]
    assert docs[0].body == "Title one\nBody one"
    assert docs[1].body == "Body two"


def test_queries_filtered_by_id(tiny: str) -> None:
    assert datasets.load_queries(tiny) == {"q1": "first", "q2": "second"}
    assert datasets.load_queries(tiny, {"q2"}) == {"q2": "second"}


def test_qrels_keep_grades_including_zero(tiny: str) -> None:
    assert datasets.load_qrels(tiny) == {"q1": {"d1": 2, "d2": 0}, "q2": {"d2": 1}}


def test_bucket_is_stable_and_roughly_uniform() -> None:
    assert datasets.bucket("doc-42") == datasets.bucket("doc-42")
    counts = Counter(datasets.bucket(f"doc-{i}") for i in range(100_000))
    assert set(counts) == set(range(100))
    # each bucket should hold about 1% of rows
    assert min(counts.values()) > 850 and max(counts.values()) < 1150


def test_unknown_dataset_is_rejected() -> None:
    with pytest.raises(KeyError):
        datasets.download("not-a-dataset")
