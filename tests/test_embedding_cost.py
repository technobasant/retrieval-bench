"""results/embedding.json is committed; a subset or interrupted embed must not shrink it."""

import json
from pathlib import Path
from typing import Any

import pytest

from retrieval_bench import cli, datasets, embed, experiments

COMMITTED = [
    {"model_key": "bge-small", "dataset": "scifact", "docs": 5183, "seconds": 53.2},
    {"model_key": "bge-small", "dataset": "arguana", "docs": 8674, "seconds": 58.4},
    {"model_key": "bge-small", "dataset": "webis-touche2020", "docs": 382545, "seconds": 4464.4},
    {"model_key": "bge-base", "dataset": "scifact", "docs": 5183, "seconds": 179.1},
    {"model_key": "bge-base", "dataset": "arguana", "docs": 8674, "seconds": 202.0},
]


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty data cache (a fresh checkout) and a results directory with the committed file."""
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiments, "RESULTS", tmp_path / "results")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "embedding.json").write_text(
        json.dumps({"runs": COMMITTED}, indent=2) + "\n"
    )
    return tmp_path


def cache(model: str, dataset: str, **meta: Any) -> None:
    out = embed.emb_dir(model, dataset)
    out.mkdir(parents=True)
    (out / "corpus.meta.json").write_text(json.dumps({"model": model} | meta))


def runs(workdir: Path) -> list[dict[str, Any]]:
    return json.loads((workdir / "results" / "embedding.json").read_text())["runs"]  # type: ignore[no-any-return]


def test_subset_run_updates_its_rows_and_keeps_the_rest(workdir: Path) -> None:
    cache("bge-small", "scifact", docs=5183, seconds=60.0, device="cpu")

    experiments.embedding_cost([("bge-small", "scifact")])

    got = runs(workdir)
    assert len(got) == len(COMMITTED)
    assert got[0] == {
        "model_key": "bge-small",
        "dataset": "scifact",
        "model": "bge-small",
        "docs": 5183,
        "seconds": 60.0,
        "device": "cpu",
    }
    assert got[1:] == COMMITTED[1:]


def test_rows_stay_in_declared_model_and_dataset_order(workdir: Path) -> None:
    # A model and a dataset the code does not know (an old file) sort after the known ones.
    odd = {"model_key": "retired-model", "dataset": "scifact", "seconds": 1.0}
    (workdir / "results" / "embedding.json").write_text(json.dumps({"runs": [odd, *COMMITTED]}))
    cache("bge-base", "webis-touche2020", docs=382545, seconds=9999.0)

    experiments.embedding_cost([("bge-base", "webis-touche2020")])

    keys = [(r["model_key"], r["dataset"]) for r in runs(workdir)]
    assert keys == [
        ("bge-small", "scifact"),
        ("bge-small", "arguana"),
        ("bge-small", "webis-touche2020"),
        ("bge-base", "scifact"),
        ("bge-base", "arguana"),
        ("bge-base", "webis-touche2020"),
        ("retired-model", "scifact"),
    ]


def test_pass_without_a_cached_pair_leaves_the_committed_row(workdir: Path) -> None:
    experiments.embedding_cost([("bge-base", "scifact")])  # nothing in the cache

    assert runs(workdir) == COMMITTED


def test_full_refresh_replaces_every_cached_pass(workdir: Path) -> None:
    for model, dataset in [("bge-small", "scifact"), ("bge-base", "arguana")]:
        cache(model, dataset, seconds=1.0)

    experiments.embedding_cost()

    got = {(r["model_key"], r["dataset"]): r["seconds"] for r in runs(workdir)}
    assert got[("bge-small", "scifact")] == 1.0
    assert got[("bge-base", "arguana")] == 1.0
    assert got[("bge-small", "arguana")] == 58.4  # not cached here, kept as committed
    assert len(got) == len(COMMITTED)


def test_first_run_with_no_file_writes_what_the_cache_holds(workdir: Path) -> None:
    (workdir / "results" / "embedding.json").unlink()
    cache("bge-small", "scifact", seconds=2.0)

    experiments.embedding_cost([("bge-small", "scifact")])

    assert [(r["model_key"], r["dataset"]) for r in runs(workdir)] == [("bge-small", "scifact")]


def test_interrupt_while_writing_leaves_the_committed_file_untouched(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = workdir / "results" / "embedding.json"
    before = path.read_bytes()
    cache("bge-small", "scifact", seconds=2.0)
    real_write_text = Path.write_text

    def interrupted(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        # Ctrl-C half way through the write: only a prefix reaches the disk.
        real_write_text(self, data[: len(data) // 2], *args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", interrupted)
        with pytest.raises(KeyboardInterrupt):
            experiments.embedding_cost([("bge-small", "scifact")])

    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["embedding.json"]  # no temp file


def test_unreadable_committed_file_is_not_overwritten(workdir: Path) -> None:
    path = workdir / "results" / "embedding.json"
    path.write_text('{"runs": [')
    cache("bge-small", "scifact", seconds=2.0)

    with pytest.raises(ValueError):
        experiments.embedding_cost([("bge-small", "scifact")])

    assert path.read_text() == '{"runs": ['


def test_cli_embed_refreshes_only_the_passes_it_ran(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[tuple[str, str]] = []

    def fake_embed(model: str, dataset: str, batch_size: int = 64) -> dict[str, Any]:
        ran.append((model, dataset))
        cache(model, dataset, seconds=3.0)
        return {}

    monkeypatch.setattr(embed, "embed_dataset", fake_embed)

    cli.main(["embed", "--model", "bge-base", "--dataset", "scifact"])

    assert ran == [("bge-base", "scifact")]
    got = runs(workdir)
    assert len(got) == len(COMMITTED)
    assert (
        next(r for r in got if (r["model_key"], r["dataset"]) == ("bge-base", "scifact"))["seconds"]
        == 3.0
    )
    assert [r for r in got if (r["model_key"], r["dataset"]) != ("bge-base", "scifact")] == [
        r for r in COMMITTED if (r["model_key"], r["dataset"]) != ("bge-base", "scifact")
    ]
