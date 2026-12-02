"""Manifest integrity, cross-split checks, and execution-derived training views."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

from .core import digest, make_episode, replay, run_episode, scenario, scenarios


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def manifest(rows: list[dict]) -> dict:
    validate_splits(rows)
    return {
        "format": 1,
        "source": "versioned synthetic scenario generators",
        "count": len(rows),
        "sha256": digest(rows),
        "scenarios": rows,
    }


def validate_splits(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("empty manifest")
    seen = set()
    assignments: dict[tuple[str, str], str] = {}
    for row in rows:
        if row != scenario(row["domain"], row["split"], row["seed"]):
            raise ValueError("unrecognized scenario")
        if row["id"] in seen:
            raise ValueError(f"duplicate scenario {row['id']}")
        seen.add(row["id"])
        key = row["domain"], row["group"]
        if assignments.setdefault(key, row["split"]) != row["split"]:
            raise ValueError(f"source group crosses splits: {key}")


def read_manifest(path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["scenarios"]
    if doc != manifest(rows):
        raise ValueError("manifest integrity failure")
    return rows


def continuation_reward(spec: dict, past: list[dict], action: int) -> float:
    """Score one changed action with the same reference continuation policy."""
    episode = make_episode(spec)
    for step in past:
        episode.step(step["action"])
    episode.step(action)
    for _ in range(32):
        if episode.done:
            return episode.verify()["reward"]
        episode.step(episode.reference())
    raise ValueError("reference continuation exceeds curation budget")


def curate(traces: list[dict]) -> dict:
    """Project trusted synthetic training traces onto public SFT and preference views.

    Preferences pair completions or actions only after an identical public prefix.
    No test traces, verifier internals, or reward annotations enter model inputs.
    """
    demos = {}
    branches: dict[str, dict] = {}
    for trace in traces:
        if trace["scenario"]["split"] != "train" or not replay(trace):
            raise ValueError("curation requires replayable training trajectories")
        success = trace["outcome"]["success"]
        past: list[dict] = []
        for step in trace["steps"]:
            action = step["action"]
            if action is None:
                break
            record = {"history": list(past), "observation": step["observation"], "action": action}
            if success:
                demos[digest(record)] = record
            key = digest([trace["scenario"]["id"], past, step["observation"]])
            entry = branches.setdefault(
                key,
                {
                    "scenario": trace["scenario"],
                    "history": list(past),
                    "observation": step["observation"],
                    "actions": {},
                },
            )
            entry["actions"].setdefault(action, set()).add(success)
            past.append({"action": action, "observation": step["observation"]})
    pairs = {}
    for item in branches.values():
        for good, g_scores in item["actions"].items():
            for bad, b_scores in item["actions"].items():
                if g_scores != {True} or b_scores != {False}:
                    continue
                preferred = continuation_reward(item["scenario"], item["history"], good)
                rejected = continuation_reward(item["scenario"], item["history"], bad)
                if preferred > rejected:
                    pair = {
                        "history": item["history"],
                        "observation": item["observation"],
                        "chosen": good,
                        "rejected": bad,
                    }
                    pairs[digest(pair)] = pair
    return {"demonstrations": list(demos.values()), "preferences": list(pairs.values())}


def generate_training(count: int, seed: int, domains: list[str]) -> dict:
    rows = scenarios("train", count, seed, domains)
    traces = []
    for spec in rows:
        rng = random.Random(digest(spec))
        traces.append(run_episode(spec))
        traces.append(run_episode(spec, lambda obs: rng.randrange(len(obs["actions"]))))
    return {"manifest": manifest(rows), "trajectories": traces, **curate(traces)}
