"""Command line entry points for researchers and worker operators."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import coordinator, serving
from .core import (
    SPLITS,
    installed_domains,
    record_scenario,
    replay,
    run_episode,
    scenario,
    scenarios,
)
from .data import curate, generate_training, manifest, read_manifest, write_json
from .jobs import Queue, drain


def parser():
    domains = installed_domains()
    root = argparse.ArgumentParser(prog="verirl")
    subs = root.add_subparsers(dest="command", required=True)
    subs.add_parser("domains", help="list built-in environment modules")
    importer = subs.add_parser(
        "import-record", help="compile a source record into a portable task manifest"
    )
    importer.add_argument("domain", choices=domains)
    importer.add_argument("record", type=Path)
    importer.add_argument("out", type=Path)
    importer.add_argument("--split", choices=SPLITS, required=True)
    importer.add_argument("--seed", type=int, default=0)

    demo = subs.add_parser("run", help="run a single scenario and emit its trace")
    demo.add_argument("domain", choices=domains)
    demo.add_argument("--split", choices=SPLITS, default="validation")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--policy", default="reference")
    demo.add_argument("--out", type=Path)
    check = subs.add_parser("replay", help="verify every step of a saved trace")
    check.add_argument("trace", type=Path)
    for name in ("manifest", "curate"):
        sub = subs.add_parser(name)
        sub.add_argument("out", type=Path)
        sub.add_argument("--domains", nargs="+", choices=domains, default=domains)
        sub.add_argument("--count", type=int, default=16)
        sub.add_argument("--seed", type=int, default=0)
        if name == "manifest":
            sub.add_argument("--split", default="validation", choices=SPLITS)
        else:
            sub.add_argument(
                "--from-evaluations",
                type=Path,
                nargs="+",
                help="curate existing train-split output from verirl evaluate",
            )
    evaluate = subs.add_parser("evaluate", help="evaluate with one warm policy on a manifest")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--policy", default="reference")
    evaluate.add_argument("--out", type=Path, required=True)
    for name in ("submit", "status", "cancel", "worker", "coordinator"):
        sub = subs.add_parser(name)
        sub.add_argument("--db", type=Path, default=Path("jobs.sqlite"))
        if name == "submit":
            sub.add_argument("manifest", type=Path)
            sub.add_argument("--policy", default="reference")
            sub.add_argument("--experiment", default="default")
        if name in ("status", "cancel"):
            sub.add_argument("id")
        if name in ("worker", "submit"):
            sub.add_argument("--lane", default="cpu")
        if name == "worker":
            sub.add_argument("--coordinator")
            sub.add_argument("--timeout", type=float, default=120)
            sub.add_argument(
                "--poll", type=float, help="continue polling at this interval in seconds"
            )
        if name == "coordinator":
            sub.add_argument("--port", type=int, default=8090)
    server = subs.add_parser("serve")
    server.add_argument("--policy", default="sft")
    server.add_argument("--study", default="experiments/release")
    server.add_argument("--device", default="auto")
    server.add_argument("--port", type=int, default=8080)
    server.add_argument("--timeout", type=float, default=120)
    return root


def print_json(value):
    print(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False))


def check_destination(output: Path, inputs) -> None:
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError("output would overwrite an input file")


def work(queue, args):
    if args.poll is not None and not 0.1 <= args.poll <= 3600:
        raise ValueError("poll interval must be between 0.1 and 3600 seconds")
    while True:
        attempts = drain(queue, args.lane, args.timeout)
        if attempts or args.poll is None:
            print_json({"attempts": attempts})
        if args.poll is None:
            return
        time.sleep(args.poll)


def policy(name):
    if name == "reference":
        return None
    if name.startswith(("http://", "https://")):
        from .client import HTTPPolicy

        return HTTPPolicy(name)
    from .learning.policy import load_policy

    return load_policy(name)


def main(argv=None):
    args = parser().parse_args(argv)
    name = args.command
    if name == "domains":
        print_json(list(installed_domains()))
    elif name == "import-record":
        check_destination(args.out, [args.record])
        raw_record = json.loads(args.record.read_text(encoding="utf-8"))
        write_json(
            args.out, manifest([record_scenario(args.domain, args.split, args.seed, raw_record)])
        )
    elif name == "run":
        selected = policy(args.policy)
        trace = run_episode(scenario(args.domain, args.split, args.seed), selected)
        trace["policy"] = policy_metadata(args.policy, selected)
        if args.out:
            write_json(args.out, trace)
        else:
            print_json(trace)
    elif name == "replay":
        valid = replay(json.loads(args.trace.read_text(encoding="utf-8")))
        print_json({"valid": valid})
        return 0 if valid else 1
    elif name == "manifest":
        write_json(args.out, manifest(scenarios(args.split, args.count, args.seed, args.domains)))
    elif name == "curate":
        if args.from_evaluations:
            check_destination(args.out, args.from_evaluations)
            sources = [json.loads(p.read_text(encoding="utf-8")) for p in args.from_evaluations]
            traces = []
            for source in sources:
                for trace in source["traces"]:
                    if trace.get("policy", source["policy"]) != source["policy"]:
                        raise ValueError("trace policy differs from evaluation source")
                    traces.append({**trace, "policy": source["policy"]})
            write_json(args.out, {"sources": [s["policy"] for s in sources], **curate(traces)})
        else:
            write_json(args.out, generate_training(args.count, args.seed, args.domains))
    elif name == "evaluate":
        check_destination(args.out, [args.manifest])
        selected = policy(args.policy)
        rows = read_manifest(args.manifest)
        traces = [run_episode(row, selected) for row in rows]
        metadata = policy_metadata(args.policy, selected)
        for trace in traces:
            trace["policy"] = metadata
        write_json(
            args.out,
            {
                "policy": metadata,
                "traces": traces,
                "count": len(traces),
                "successes": sum(t["outcome"]["success"] for t in traces),
            },
        )
    elif name == "serve":
        serving.serve(args.policy, args.study, args.device, args.port, args.timeout)
    elif name == "worker" and args.coordinator:
        remote = coordinator.RemoteQueue(args.coordinator, os.environ["VERIRL_WORKER_TOKEN"])
        work(remote, args)
    else:
        queue = Queue(args.db)
        if name == "submit":
            ids = [
                queue.submit(row, args.policy, experiment=args.experiment, lane=args.lane)
                for row in read_manifest(args.manifest)
            ]
            print_json(ids)
        elif name == "worker":
            work(queue, args)
        elif name == "status":
            print_json(queue.status(args.id))
        elif name == "cancel":
            print_json({"cancelled": queue.cancel(args.id)})
        elif name == "coordinator":
            coordinator.serve(queue, os.environ["VERIRL_WORKER_TOKEN"], args.port)
    return 0


def policy_metadata(name, selected):
    model = getattr(selected, "model", None)
    return {
        "name": name,
        "served_model": model if isinstance(model, str) else None,
        "served_revision": getattr(selected, "release_version", getattr(selected, "version", None)),
    }


if __name__ == "__main__":
    sys.exit(main())
