"""Versioned scenario registry, bounded execution and deterministic trace replay."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any, Protocol

DOMAINS = ("quant", "industrial", "software", "travel")
SPLITS = ("train", "validation", "test")
_MODULES = {name: f"verirl.domains.{name}" for name in DOMAINS}
VERSION = 1
Policy = Callable[[dict], int]


class Episode(Protocol):
    done: bool

    def observe(self) -> dict: ...
    def step(self, index: int) -> None: ...
    def verify(self) -> dict: ...
    def reference(self) -> int: ...


def register(domain: str, module: str) -> None:
    """Register a trusted, installed Python module before generating tasks."""
    if not domain.isidentifier() or domain in _MODULES:
        raise ValueError(f"invalid or duplicate domain: {domain}")
    _MODULES[domain] = module


def installed_domains() -> tuple[str, ...]:
    """Discover installed domain modules in command-line and worker processes."""
    for entry in entry_points(group="verirl.domains"):
        if entry.name not in _MODULES:
            register(entry.name, entry.value)
        elif _MODULES[entry.name] != entry.value:
            raise ValueError(f"conflicting domain entry point: {entry.name}")
    return tuple(_MODULES)


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def scenario(domain: str, split: str, seed: int) -> dict:
    if domain not in _MODULES:
        installed_domains()
    if split not in SPLITS or domain not in _MODULES or type(seed) is not int or seed < 0:
        raise ValueError("unknown domain, split or invalid seed")
    mod = import_module(_MODULES[domain])
    return {
        "id": f"{domain}/v{VERSION}/{split}/{seed}",
        "version": VERSION,
        "domain": domain,
        "seed": seed,
        "split": split,
        "group": mod.group(split, seed),
        "family": mod.family(split, seed),
    }


def scenarios(
    split: str, count_per_domain: int = 16, seed: int = 0, domains: Iterable[str] | None = None
) -> list[dict]:
    if count_per_domain < 1 or split not in SPLITS:
        raise ValueError("provide a valid split and a positive scenario count")
    return [
        scenario(domain, split, i)
        for domain in (installed_domains() if domains is None else domains)
        for i in range(seed, seed + count_per_domain)
    ]


def validate_scenario(spec: dict) -> None:
    expected = scenario(spec["domain"], spec["split"], spec["seed"])
    if "source" in spec:
        validate_source = getattr(import_module(_MODULES[spec["domain"]]), "source_scenario", None)
        if validate_source is None:
            raise ValueError("domain does not support embedded source records")
        expected = validate_source(expected, spec["source"])
    if canonical(expected) != canonical(spec):
        raise ValueError("scenario metadata does not match the registered generator")


def record_scenario(domain: str, split: str, seed: int, record: dict) -> dict:
    base = scenario(domain, split, seed)
    prepare = getattr(import_module(_MODULES[domain]), "record_scenario", None)
    if prepare is None:
        raise ValueError("domain does not support source record import")
    spec = prepare(base, record)
    validate_scenario(spec)
    return spec


def make_episode(spec: dict) -> Episode:
    validate_scenario(spec)
    return import_module(_MODULES[spec["domain"]]).build(copy.deepcopy(spec))


def public_observation(episode: Episode) -> dict:
    raw = episode.observe()
    obs = {key: copy.deepcopy(raw[key]) for key in ("instruction", "context", "actions")}
    if not all(isinstance(obs[k], str) for k in ("instruction", "context")):
        raise ValueError("invalid public text")
    if (
        not isinstance(obs["actions"], list)
        or not obs["actions"]
        or not all(isinstance(action, str) for action in obs["actions"])
    ):
        raise ValueError("invalid action menu")
    return obs


def outcome(episode: Episode) -> dict:
    result = episode.verify()
    if not _valid_verdict(result):
        raise ValueError("invalid verifier verdict")
    return copy.deepcopy(result)


def _valid_verdict(result: dict) -> bool:
    return (
        isinstance(result, dict)
        and type(result.get("success")) is bool
        and type(result.get("reward")) in (int, float)
        and 0 <= result["reward"] <= 1
        and isinstance(result.get("violations"), list)
        and all(isinstance(v, str) for v in result["violations"])
        and isinstance(result.get("components"), dict)
        and all(
            isinstance(k, str) and type(v) in (int, float, bool) and math.isfinite(v)
            for k, v in result["components"].items()
        )
    )


def _valid_budgets(max_actions: Any, time_limit: Any) -> bool:
    return (
        type(max_actions) is int
        and max_actions > 0
        and type(time_limit) in (int, float)
        and math.isfinite(time_limit)
        and time_limit > 0
    )


def run_episode(
    spec: dict, policy: Policy | None = None, *, max_actions: int = 32, time_limit: float = 120.0
) -> dict:
    """Run one episode. None selects the privileged reference demonstrator.

    Infrastructure exceptions propagate to the job runner, never earning a reward.
    Local policies are trusted callables. Remote clients receive public observations.
    """
    if not _valid_budgets(max_actions, time_limit):
        raise ValueError(
            "budgets require a positive integer action count and finite positive duration"
        )
    start = time.monotonic()
    spec = copy.deepcopy(spec)
    episode = make_episode(spec)
    steps: list[dict] = []
    termination = "completed"
    while not episode.done:
        if len(steps) >= max_actions or time.monotonic() - start >= time_limit:
            termination = "budget_exhausted"
            break
        obs = public_observation(episode)
        action = episode.reference() if policy is None else policy(copy.deepcopy(obs))
        if time.monotonic() - start >= time_limit:
            termination = "budget_exhausted"
            break
        if type(action) is not int or not 0 <= action < len(obs["actions"]):
            termination = "invalid_action"
            steps.append({"observation": obs, "action": None})
            break
        episode.step(action)
        steps.append({"observation": obs, "action": action})
    execution_seconds = time.monotonic() - start
    if execution_seconds >= time_limit:
        if termination == "invalid_action":
            steps.pop()
        termination = "budget_exhausted"
    verdict = (
        outcome(episode)
        if termination == "completed"
        else {"success": False, "reward": 0.0, "violations": [termination], "components": {}}
    )
    return {
        "trace_version": 2,
        "limits": {"max_actions": max_actions, "time_limit": time_limit},
        "execution_seconds": execution_seconds,
        "scenario": spec,
        "steps": steps,
        "outcome": verdict,
        "termination": termination,
        "elapsed_seconds": time.monotonic() - start,
    }


def replay(trace: dict) -> bool:
    """Re-execute the public path and verdict. Elapsed time is recorded telemetry."""
    if not isinstance(trace, dict) or not isinstance(trace.get("steps"), list):
        return False
    if not _valid_verdict(trace.get("outcome", {})):
        return False
    termination = trace.get("termination")
    version = trace.get("trace_version", 1)
    if type(version) is not int or version not in (1, 2):
        return False
    if version == 1 and ("limits" in trace or "execution_seconds" in trace):
        return False
    timed_out = False
    if version == 2:
        limits = trace.get("limits")
        duration = trace.get("execution_seconds", -1)
        total = trace.get("elapsed_seconds", -1)
        if (
            not isinstance(limits, dict)
            or not _valid_budgets(limits.get("max_actions"), limits.get("time_limit"))
            or type(duration) not in (int, float)
            or type(total) not in (int, float)
            or not (0 <= duration <= total < math.inf)
        ):
            return False
        step_count = len(trace["steps"])
        timed_out = duration >= limits["time_limit"]
        if step_count > limits["max_actions"] or (timed_out and termination != "budget_exhausted"):
            return False
        if (
            termination == "budget_exhausted"
            and not timed_out
            and step_count != limits["max_actions"]
        ):
            return False
    spec = trace.get("scenario")
    if not isinstance(spec, dict):
        return False
    try:
        episode = make_episode(spec)
    except (KeyError, TypeError, ValueError):
        return False
    for i, step in enumerate(trace["steps"]):
        if (
            not isinstance(step, dict)
            or "action" not in step
            or episode.done
            or public_observation(episode) != step.get("observation")
        ):
            return False
        action = step["action"]
        if action is None:
            if termination != "invalid_action" or i != len(trace["steps"]) - 1:
                return False
            break
        if type(action) is not int or not 0 <= action < len(step["observation"]["actions"]):
            return False
        episode.step(action)
    if termination == "completed":
        return episode.done and outcome(episode) == trace["outcome"]
    expected = {"success": False, "reward": 0.0, "violations": [termination], "components": {}}
    return (
        termination in ("invalid_action", "budget_exhausted")
        and (not episode.done or timed_out)
        and (
            termination != "invalid_action"
            or bool(trace["steps"])
            and trace["steps"][-1]["action"] is None
        )
        and trace["outcome"] == expected
    )
