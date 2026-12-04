"""Measure shared public observations and complete reference paths across splits."""

from collections import defaultdict

from verirl.core import run_episode

from .study import digest, read, write


def overlap_results(root):
    manifest = read(root / "manifest.json")
    hits = {}
    paths = {}
    within = {}
    records = {}
    for split, specs in manifest["splits"].items():
        public = defaultdict(set)
        signatures = set()
        total = 0
        for spec in specs:
            trace = run_episode(spec)
            path = []
            for step in trace["steps"]:
                obs = step["observation"]
                label = obs["actions"][step["action"]]
                public[digest(obs)].add(label)
                path.append(
                    digest(
                        {
                            "instruction": obs["instruction"],
                            "context": obs["context"],
                            "menu": sorted(obs["actions"]),
                            "choice": label,
                        }
                    )
                )
                total += 1
            signatures.add(digest(path))
        paths[split] = signatures
        records[split] = set(public)
        within[split] = {
            "tasks": len(specs),
            "distinct_paths_ignoring_menu_order": len(signatures),
            "public_turns": total,
            "distinct_public_turns": len(public),
            "conflicting_reference_labels": sum(len(v) > 1 for v in public.values()),
        }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        hits[f"{left}-{right}"] = {
            "shared_unique_public_turns": len(records[left] & records[right]),
            "shared_complete_reference_paths_ignoring_menu_order": len(paths[left] & paths[right]),
        }
    rows = read(root / "demonstrations.json")
    prefs = read(root / "preferences.json")
    reference_domains = {s["domain"] for s in manifest["splits"]["train"]}
    supervised_domains = {r["scenario"].split("/", 1)[0] for r in rows}
    scope = (
        f"{len(reference_domains)} reference domains for splits. "
        f"{len(supervised_domains)} training domains for demonstrations and preferences."
    )
    if (len(reference_domains), len(supervised_domains)) == (4, 3):
        scope = "All four reference domains for splits. Three training domains for demonstrations and preferences."
    return {
        "scope": scope,
        "splits": within,
        "between": hits,
        "sft_rows": len(rows),
        "unique_sft_observations": len({digest(r["observation"]) for r in rows}),
        "preference_rows": len(prefs),
        "distinct_preferences": len(
            {digest([r["observation"], r["action"], r["rejected"]]) for r in prefs}
        ),
    }


def overlap_report(root):
    write(root / "overlap.json", overlap_results(root))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    overlap_report(p.parse_args().study)
