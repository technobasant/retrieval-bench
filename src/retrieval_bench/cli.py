"""rbench: download, embed, measure, report."""

from __future__ import annotations

import argparse
import json

from . import datasets, embed, envinfo, experiments


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rbench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the BEIR datasets into data/")
    p = sub.add_parser("embed", help="embed corpora and queries once (needs the embed extra)")
    p.add_argument("--model", default="bge-small", choices=sorted(embed.MODELS))
    p.add_argument("--dataset", action="append", choices=sorted(datasets.DATASETS))
    p = sub.add_parser("ann", help="build, sweep, filter and load-test one engine")
    p.add_argument("engine", choices=experiments.CONTAINER)
    p.add_argument("--queries", type=int, default=1000)
    p.add_argument("--builds", type=int, default=3)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--untimed", action="store_true", help="recall and sizes only (on battery)")
    p = sub.add_parser("churn", help="insert 10% of rows while querying (after ann)")
    p.add_argument("engine", choices=experiments.CONTAINER)
    p = sub.add_parser("quality", help="nDCG@10 and recall@100: BM25, vector, hybrid")
    p.add_argument("dataset", choices=sorted(datasets.DATASETS))
    sub.add_parser("report", help="charts and tables from results/*.json")
    sub.add_parser("smoke", help="tiny synthetic run against every engine (CI)")
    sub.add_parser("env", help="print the environment record")
    args = parser.parse_args(argv)

    if args.cmd == "download":
        for name in datasets.DATASETS:
            print(name, datasets.download(name))
    elif args.cmd == "embed":
        ran = []
        for name in args.dataset or list(datasets.DATASETS):
            print(name, embed.embed_dataset(args.model, name))
            ran.append((args.model, name))
        # Only the passes this run covered: rows for other models and datasets stay as committed.
        experiments.embedding_cost(ran)
    elif args.cmd == "ann":
        timed = not args.untimed
        print(experiments.ann(args.engine, args.queries, args.builds, args.reps, timed))
    elif args.cmd == "churn":
        print(experiments.churn(args.engine))
    elif args.cmd == "quality":
        print(experiments.quality(args.dataset))
    elif args.cmd == "report":
        from . import report

        report.render()
    elif args.cmd == "smoke":
        from . import smoke

        smoke.run()
    elif args.cmd == "env":
        print(json.dumps(envinfo.collect(), indent=2))


if __name__ == "__main__":
    main()
