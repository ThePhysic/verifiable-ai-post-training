"""Inspect source reuse and observable overlap on the frozen scenario manifest."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

from verirl.core import DOMAINS, digest, replay, run_episode
from verirl.data import validate_splits, write_json


def tokens(steps):
    text = " ".join(
        " ".join([o["instruction"], o["context"], *sorted(o["actions"])])
        for o in steps
    ).casefold()
    words = re.findall(r"[\w.-]+", text)
    return set(zip(words, words[1:], words[2:]))


def similarity(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/release/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/data-integrity.json"))
    args = parser.parse_args()
    frozen = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = [row for group in frozen["splits"].values() for row in group]
    validate_splits(rows)
    results = {}
    for domain in DOMAINS:
        signals = defaultdict(list)
        groups = defaultdict(set)
        for row in rows:
            if row["domain"] != domain:
                continue
            trace = run_episode(row)
            if not (trace["outcome"]["success"] and replay(trace)):
                raise RuntimeError(f"unsolved or unreplayable reference: {row['id']}")
            obs = [step["observation"] for step in trace["steps"]]
            # Sorting labels prevents a different permutation from concealing duplicate content.
            normalized = [{**o, "actions": sorted(o["actions"])} for o in obs]
            signals[row["split"]].append((digest(normalized), digest(normalized[0]), tokens(obs)))
            groups[row["split"]].add(row["group"])
        train = signals["train"]
        evals = signals["test"]
        nearest = [max(similarity(a[2], b[2]) for b in train) for a in evals]
        results[domain] = {"source_groups": {k: sorted(v) for k, v in groups.items()},
                           "solved_and_replayed": {k: len(v) for k, v in signals.items()},
                           "test_paths_matching_train": sum(a[0] in {b[0] for b in train} for a in evals),
                           "test_initial_states_matching_train": sum(a[1] in {b[1] for b in train} for a in evals),
                           "test_median_nearest_train_trigram_jaccard": statistics.median(nearest),
                           "test_max_nearest_train_trigram_jaccard": max(nearest)}
    write_json(args.out, {"manifest": digest(frozen), "domains": results})


if __name__ == "__main__":
    main()

