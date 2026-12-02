"""Manifest integrity, cross-split checks, and execution-derived training views."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

from .core import digest, make_episode, replay, run_episode, scenarios, validate_scenario


def write_json(path: Path, data: object, *, sort_keys: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(
                data, handle, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=sort_keys
            )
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
        "source": (
            "versioned scenarios with embedded source records"
            if any("source" in r for r in rows)
            else "versioned synthetic scenario generators"
        ),
        "count": len(rows),
        "sha256": digest(rows),
        "scenarios": rows,
    }


def validate_splits(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("empty manifest")
    seen = set()
    assignments: dict[tuple[str, str], str] = {}
    records: dict[tuple[str, str, str], str] = {}
    for row in rows:
        validate_scenario(row)
        if row["id"] in seen:
            raise ValueError(f"duplicate scenario {row['id']}")
        seen.add(row["id"])
        key = row["domain"], row["group"]
        if assignments.setdefault(key, row["split"]) != row["split"]:
            raise ValueError(f"source group crosses splits: {key}")
        if "source" in row:
            source_key = row["domain"], row["source"]["schema"], row["source"]["sha256"]
            if records.setdefault(source_key, row["split"]) != row["split"]:
                raise ValueError("identical source record crosses splits")


def read_manifest(path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["scenarios"]
    if (
        type(doc.get("format")) is not int
        or type(doc.get("count")) is not int
        or doc != manifest(rows)
    ):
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
            break
        episode.step(episode.reference())
    if not episode.done:
        raise ValueError("reference continuation exceeds curation budget")
    return episode.verify()["reward"]


def curate(traces: list[dict]) -> dict:
    """Project trusted synthetic training traces onto public SFT and preference views.

    Preferences pair completions or actions only after an identical public prefix.
    No test traces, verifier internals, or reward annotations enter model inputs.
    """
    demos = {}
    branches: dict[str, dict] = {}
    sources = {}
    lineage: dict[str, set[str]] = {}
    for trace in traces:
        if trace["scenario"]["split"] != "train" or not replay(trace):
            raise ValueError("curation requires replayable training trajectories")
        success = trace["outcome"]["success"]
        source = {"scenario_id": trace["scenario"]["id"], "policy": trace.get("policy")}
        trace_id = digest([source, trace["steps"], trace["termination"], trace["outcome"]])
        sources[trace_id] = source
        past: list[dict] = []
        for step in trace["steps"]:
            action = step["action"]
            if action is None:
                break
            record = {"history": list(past), "observation": step["observation"], "action": action}
            if success:
                row_id = digest(record)
                demos[row_id] = record
                lineage.setdefault(row_id, set()).add(trace_id)
            key = digest([trace["scenario"]["id"], past, step["observation"]])
            entry = branches.setdefault(
                key,
                {
                    "scenario": trace["scenario"],
                    "history": list(past),
                    "observation": step["observation"],
                    "actions": {},
                    "sources": {},
                },
            )
            entry["actions"].setdefault(action, set()).add(success)
            entry["sources"].setdefault(action, set()).add(trace_id)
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
                    row_id = digest(pair)
                    pairs[row_id] = pair
                    lineage.setdefault(row_id, set()).update(
                        item["sources"][good], item["sources"][bad]
                    )
    return {
        "demonstrations": list(demos.values()),
        "preferences": list(pairs.values()),
        "provenance": {
            "trajectories": sources,
            "row_sources": {key: sorted(ids) for key, ids in lineage.items()},
        },
    }


def generate_training(count: int, seed: int, domains: list[str]) -> dict:
    rows = scenarios("train", count, seed, domains)
    traces = []
    for spec in rows:
        rng = random.Random(digest(spec))
        traces.append({**run_episode(spec), "policy": {"name": "reference"}})
        traces.append(
            {
                **run_episode(spec, lambda obs: rng.randrange(len(obs["actions"]))),
                "policy": {"name": "uniform", "seed": digest(spec)},
            }
        )
    return {"manifest": manifest(rows), "trajectories": traces, **curate(traces)}
