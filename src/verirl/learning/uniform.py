"""Descriptive uniform-action comparison for bounded menus on the frozen suite."""

import argparse
import random
from collections import Counter
from pathlib import Path

from verirl.core import run_episode

from .study import digest, read, write


def uniform_results(root):
    manifest = read(root / "manifest.json")
    reps = 16
    n, success = Counter(), Counter()
    for spec in manifest["splits"]["test"]:
        for i in range(reps):
            rng = random.Random(f"uniform-v1/{spec['id']}/{i}")
            verdict = run_episode(spec, lambda obs, rng=rng: rng.randrange(len(obs["actions"])))[
                "outcome"
            ]
            n[spec["domain"]] += 1
            success[spec["domain"]] += int(verdict["success"])
    return {
        "manifest_sha256": digest(manifest),
        "independent_draws_per_task": reps,
        "attempts": dict(n),
        "successes": dict(success),
        "sampling": "Uniformly over permitted actions at every visited public state.",
    }


def uniform_baseline(root):
    write(root / "uniform.json", uniform_results(root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    uniform_baseline(p.parse_args().study)
