"""Charts (PNG) and markdown tables from results/*.json. Nothing here measures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
ORDER = ("pgvector-hnsw", "pgvector-ivfflat", "qdrant-hnsw", "opensearch-hnsw")
COLOURS = {
    "pgvector-hnsw": "#336791",
    "pgvector-ivfflat": "#7aa6c9",
    "qdrant-hnsw": "#dc244c",
    "opensearch-hnsw": "#005eb8",
}
MiB = 2**20


def _load(prefix: str) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{prefix}_*.json"))]


def _ann() -> dict[str, dict[str, Any]]:
    runs = {r["engine"]: r for r in _load("ann")}
    return {e: runs[e] for e in ORDER if e in runs}


def _save(fig: Any, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=140)
    plt.close(fig)


def chart_recall_latency(ann: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for name, run in ann.items():
        sweep = run["sweep"]
        rec = [p["recall"] for p in sweep]
        style = {"marker": "o", "color": COLOURS[name], "label": name}
        axes[0].plot(rec, [p["p50_ms"] for p in sweep], **style)
        axes[1].plot(rec, [p["p95_ms"] for p in sweep], **style)
        axes[2].plot(rec, [p["qps"] for p in sweep], **style)
        for p in sweep:
            axes[0].annotate(
                str(p["value"]),
                (p["recall"], p["p50_ms"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
                color=COLOURS[name],
            )
    titles = ("p50 latency (ms)", "p95 latency (ms)", "single-client QPS")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_xlabel("recall@10 vs exact kNN")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Recall vs latency, 381,559 x 384-d (args.me less near-duplicates), "
        "labels = ef_search / probes"
    )
    _save(fig, "recall_latency.png")


def chart_recall_curve(ann: dict[str, dict[str, Any]]) -> None:
    """Recall against the search knob; needs no timing, so it holds for untimed runs."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, run in ann.items():
        sweep = run["sweep"]
        xs = [p["value"] for p in sweep]
        ax.plot(
            xs,
            [p["recall"] for p in sweep],
            marker="o",
            color=COLOURS[name],
            label=f"{name} ({sweep[0]['knob']}), ArguAna queries",
        )
        topics = [p["extra"].get("recall_touche_topics") for p in sweep]
        if all(t is not None for t in topics):
            ax.plot(
                xs,
                topics,
                marker="x",
                linestyle="--",
                color=COLOURS[name],
                alpha=0.6,
                label=f"{name}, Touché topics",
            )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("ef_search (HNSW) or probes (IVFFlat)")
    ax.set_ylabel("recall@10 vs exact kNN")
    ax.axhline(0.95, color="grey", linewidth=0.8, linestyle=":")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Recall by search breadth, 381,559 x 384-d")
    _save(fig, "recall_curve.png")


def chart_concurrency(ann: dict[str, dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, run in ann.items():
        conc = run["concurrency"]
        clients = [c["clients"] for c in conc]
        op = run["operating_point"]
        label = f"{name} ({', '.join(f'{k}={v}' for k, v in op.items() if k in ('ef', 'probes'))})"
        axes[0].plot(
            clients, [c["qps"] for c in conc], marker="o", color=COLOURS[name], label=label
        )
        axes[1].plot(clients, [c["p95_ms"] for c in conc], marker="o", color=COLOURS[name])
    axes[0].set_title("throughput (QPS)")
    axes[1].set_title("p95 latency (ms)")
    for ax in axes:
        ax.set_xlabel("concurrent clients (processes)")
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Concurrency at each engine's recall@10 >= 0.95 operating point, 4 CPUs per engine"
    )
    _save(fig, "concurrency.png")


def chart_filtered(ann: dict[str, dict[str, Any]]) -> None:
    rows = [
        (f"{name}\n{p['extra']['strategy']}", name, p)
        for name, run in ann.items()
        for p in run["filtered"]
    ]
    labels = list(dict.fromkeys(r[0] for r in rows))
    sels = sorted({r[2]["extra"]["selectivity"] for r in rows}, reverse=True)
    fig, ax = plt.subplots(figsize=(13, 4.8))
    width = 0.8 / len(sels)
    shades = {50: 1.0, 10: 0.65, 1: 0.35}
    for j, sel in enumerate(sels):
        for i, label in enumerate(labels):
            match = [r for r in rows if r[0] == label and r[2]["extra"]["selectivity"] == sel]
            if not match:
                continue
            _, name, p = match[0]
            ax.bar(
                i + j * width,
                p["recall"],
                width,
                color=COLOURS[name],
                alpha=shades.get(sel, 0.5),
                label=f"{sel}% pass" if i == 0 else None,
            )
            ax.text(
                i + j * width,
                p["recall"] + 0.01,
                f"{p['returned']:.1f}",
                ha="center",
                fontsize=6,
                rotation=90,
            )
    ax.set_xticks([i + width * (len(sels) - 1) / 2 for i in range(len(labels))], labels, fontsize=7)
    ax.set_ylabel("recall@10 vs exact filtered kNN")
    ax.set_ylim(0, 1.15)
    ax.legend(title="filter keeps", fontsize=8)
    ax.set_title("Filtered search: bars = recall@10, numbers = mean rows returned (of 10)")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "filtered.png")


QUALITY_ROWS = (
    "BM25, OpenSearch",
    "Postgres full-text, OR + ts_rank norm 1",
    "Postgres full-text, OR + ts_rank_cd",
    "vector, exact kNN",
    "vector, exact kNN (bge-base)",
    "hybrid, RRF(exact vector, BM25)",
    "hybrid, OpenSearch native RRF",
    "hybrid, RRF(pgvector, Postgres ts_rank)",
    "hybrid, RRF(pgvector, Postgres ts_rank_cd)",
)


def chart_quality(quality: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.6))
    cmap = plt.get_cmap("tab10")
    colour = {row: cmap(j) for j, row in enumerate(QUALITY_ROWS)}
    width, centres, seen = 0.09, [], set()
    for i, q in enumerate(quality):
        rows = [r for r in QUALITY_ROWS if r in q["scores"]]
        left = i - width * (len(rows) - 1) / 2
        centres.append(i)
        for j, row in enumerate(rows):
            ax.bar(
                left + j * width,
                q["scores"][row]["ndcg@10"],
                width,
                color=colour[row],
                label=row if row not in seen else None,
            )
            seen.add(row)
    ax.set_xticks(centres, [q["dataset"] for q in quality])
    ax.set_ylabel("nDCG@10")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.set_title("Retrieval quality per dataset (bge-small unless marked)")
    _save(fig, "quality.png")


def _fmt_bytes(n: int) -> str:
    return f"{n / MiB:,.0f} MiB"


def tables(ann: dict[str, dict[str, Any]], quality: list[dict[str, Any]]) -> str:
    out: list[str] = []
    if ann:
        out += [
            "## Build and footprint",
            "",
            "| engine | load s | index s | total s | sizes | container memory | floor ms |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for name, run in ann.items():
            b = run["build_median_s"]
            sizes = ", ".join(f"{k} {_fmt_bytes(v)}" for k, v in run["sizes"].items())
            if not run.get("timed", True):
                out.append(
                    f"| {name} | – | – | – | {sizes} | {_fmt_bytes(run['memory_bytes'])} | – |"
                )
                continue
            out.append(
                f"| {name} | {b['load']:.1f} | {b['index']:.1f} | {b['total']:.1f} | "
                f"{sizes} | {_fmt_bytes(run['memory_bytes'])} | {run['floor_ms']:.2f} |"
            )
        out += [
            "",
            "## Recall vs latency (single client)",
            "",
            "| engine | knob | value | recall@10 | p50 ms | p95 ms | QPS |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for name, run in ann.items():
            for p in run["sweep"]:
                if not run.get("timed", True):
                    out.append(
                        f"| {name} | {p['knob']} | {p['value']} | {p['recall']:.3f} | – | – | – |"
                    )
                    continue
                out.append(
                    f"| {name} | {p['knob']} | {p['value']} | {p['recall']:.3f} | "
                    f"{p['p50_ms']:.2f} | {p['p95_ms']:.2f} | {p['qps']:.0f} |"
                )
        out += [
            "",
            "## Filtered search at the operating point",
            "",
            "| engine | strategy | keeps | recall@10 | rows returned | p50 ms | p95 ms |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for name, run in ann.items():
            for p in run["filtered"]:
                x = p["extra"]
                if not run.get("timed", True):
                    out.append(
                        f"| {name} | {x['strategy']} | {x['selectivity']}% | "
                        f"{p['recall']:.3f} | {p['returned']:.2f} | – | – |"
                    )
                    continue
                out.append(
                    f"| {name} | {x['strategy']} | {x['selectivity']}% | {p['recall']:.3f} | "
                    f"{p['returned']:.2f} | {p['p50_ms']:.2f} | {p['p95_ms']:.2f} |"
                )
        out += [
            "",
            "## Concurrency at the operating point",
            "",
            "| engine | operating point | clients | QPS | p50 ms | p95 ms |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for name, run in ann.items():
            op = ", ".join(
                f"{k}={v}" for k, v in run["operating_point"].items() if k in ("ef", "probes")
            )
            for c in run["concurrency"]:
                out.append(
                    f"| {name} | {op} | {c['clients']} | {c['qps']:.0f} | "
                    f"{c['p50_ms']:.2f} | {c['p95_ms']:.2f} |"
                )
    for q in quality:
        out += [
            "",
            f"## Quality: {q['dataset']} ({q['docs']:,} docs, {q['queries']:,} queries)",
            "",
            "| method | nDCG@10 | recall@100 |",
            "|---|---:|---:|",
        ]
        for label, s in q["scores"].items():
            out.append(f"| {label} | {s['ndcg@10']:.4f} | {s['recall@100']:.4f} |")
    return "\n".join(out) + "\n"


def render() -> None:
    ann = _ann()
    order = ("scifact", "arguana", "webis-touche2020")
    found = {q["dataset"]: q for q in _load("quality")}
    quality = [found[d] for d in order if d in found]
    timed = {k: v for k, v in ann.items() if v.get("timed", True)}
    if ann:
        chart_recall_curve(ann)
        chart_filtered(ann)
    if timed:
        chart_recall_latency(timed)
        chart_concurrency(timed)
    if quality:
        chart_quality(quality)
    (RESULTS / "tables.md").write_text(tables(ann, quality))
    print("wrote", sorted(p.name for p in RESULTS.glob("*.png")), "and tables.md")
