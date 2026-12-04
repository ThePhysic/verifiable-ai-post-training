"""Paired frozen-benchmark evaluation with trace-level, reconstructible metrics."""

from __future__ import annotations

import gc
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from functools import partial

from .policy import load_policy
from .study import digest, read, write

TRACE_FIELDS = ("trace_version", "limits", "execution_seconds")


def timed_action(policy, durations, observation):
    start = time.monotonic()
    action = policy(observation)
    durations.append(time.monotonic() - start)
    return action


def valid_samples(rows, traces):
    from verirl.core import replay

    examples = {}
    for row in rows:
        examples.setdefault((row["domain"], row["success"]), row)
    if len(examples) != len(traces):
        return False
    for row, trace in zip(examples.values(), traces, strict=True):
        if (
            trace["scenario"]["id"] != row["id"]
            or [s["action"] for s in trace["steps"]] != row["actions"]
            or trace["termination"] != row.get("termination", "completed")
            or ("elapsed_s" in row and trace.get("elapsed_seconds") != row["elapsed_s"])
            or any(row[k] != trace.get(k) for k in TRACE_FIELDS if k in row)
            or any(row[k] != v for k, v in trace["outcome"].items())
            or not replay(trace)
        ):
            return False
    return True


def compact_episode(trace, tokens, durations):
    steps = trace["steps"]
    row = {
        **trace["scenario"],
        **trace["outcome"],
        "actions": [s["action"] for s in steps],
        "termination": trace["termination"],
        "elapsed_s": trace["elapsed_seconds"],
        "tokens": tokens,
        "inference_s": sum(durations),
        "action_latency_s": durations,
        **{k: trace[k] for k in TRACE_FIELDS if k in trace},
    }
    if row["domain"] == "travel":
        from verirl.domains.travel import request

        row["provider_condition"] = request(row["split"], row["seed"]).fault
        row["observed_timeout"] = any(
            "Provider timeout" in s["observation"]["context"] for s in steps
        )
    return row


def reconstruct_trace(spec, row):
    """Recreate public observations from the recorded action prefix and replay its verdict."""
    from verirl.core import make_episode, outcome, public_observation, replay

    if any(row[k] != v for k, v in spec.items()):
        raise ValueError("Benchmark scenario mismatch")
    episode = make_episode(spec)
    steps = []
    for action in row["actions"]:
        if episode.done:
            raise ValueError(f"Action after termination during replay: {spec['id']}")
        observation = public_observation(episode)
        steps.append({"observation": observation, "action": action})
        if action is not None:
            episode.step(action)
    trace = {
        "scenario": spec,
        "steps": steps,
        "termination": row["termination"],
        "outcome": {k: row[k] for k in ("success", "reward", "violations", "components")},
        **{k: row[k] for k in TRACE_FIELDS if k in row},
    }
    if "elapsed_s" in row:
        trace["elapsed_seconds"] = row["elapsed_s"]
    if not replay(trace):
        raise ValueError(f"Evaluation failed deterministic replay: {spec['id']}")
    if trace["termination"] == "completed":
        # Restore the verifier's component order for displays from sorted JSON artifacts.
        trace["outcome"] = outcome(episode)
    return trace


def validate_evaluation(record, variant, registry, manifest):
    """Verify every cached episode before resuming an evaluation or deriving reports."""
    from verirl.domains.travel import request

    entry = registry["variants"][variant]
    identity = digest(
        {"base": registry["base"], "revision": registry["revision"], "variant": entry}
    )
    if (
        record["variant"] != variant
        or record["variant_sha256"] != identity
        or record["manifest_sha256"] != digest(manifest)
    ):
        raise ValueError("Evaluation identity differs from frozen inputs")
    for spec, row in zip(manifest["splits"]["test"], record["episodes"], strict=True):
        steps = reconstruct_trace(spec, row)["steps"]
        times = row["action_latency_s"]
        timed_out = row["termination"] == "budget_exhausted"
        if (
            not len(steps) <= len(times) <= len(steps) + int(timed_out)
            or any(not math.isfinite(t) or t < 0 for t in times)
            or not math.isclose(sum(times), row["inference_s"], rel_tol=1e-12)
            or not math.isfinite(row["elapsed_s"])
            or row["elapsed_s"] < row["inference_s"]
            or type(row["tokens"]) is not int
            or row["tokens"] < len(times)
        ):
            raise ValueError("Inconsistent action timing or token telemetry")
        if spec["domain"] == "travel":
            condition = request(spec["split"], spec["seed"]).fault
            saw_timeout = any(
                "Provider timeout" in step["observation"]["context"] for step in steps
            )
            if (row["provider_condition"], row["observed_timeout"]) != (condition, saw_timeout):
                raise ValueError("Travel conditions differ from the replayed episode")


def evaluate(root, manifest, device):
    import torch

    from verirl.core import replay, run_episode

    registry = read(root / "registry.json")
    if digest(manifest) != registry["manifest_sha256"]:
        raise ValueError("Evaluation manifest does not match the registry")
    specs = manifest["splits"]["test"]
    for variant, entry in registry["variants"].items():
        out = root / entry["evaluation"]
        trace_path = root / "traces" / f"{variant}.json"
        reg_hash = digest(
            {"base": registry["base"], "revision": registry["revision"], "variant": entry}
        )
        if out.exists():
            old = read(out)
            validate_evaluation(old, variant, registry, manifest)
            if trace_path.is_file() and valid_samples(old["episodes"], read(trace_path)):
                continue
        policy = load_policy(variant, root, device)
        rows = []
        samples = []
        for spec in specs:
            durations = []
            before = policy.tokens

            trace = run_episode(spec, partial(timed_action, policy, durations))
            if not replay(trace):
                raise RuntimeError(f"Replay mismatch for {spec['id']}")
            verdict = trace["outcome"]
            row = compact_episode(trace, policy.tokens - before, durations)
            rows.append(row)
            if not any(
                t["scenario"]["domain"] == spec["domain"]
                and t["outcome"]["success"] == verdict["success"]
                for t in samples
            ):
                samples.append(trace)
        write(trace_path, samples)
        write(
            out,
            {
                "variant": variant,
                "variant_sha256": reg_hash,
                "manifest_sha256": digest(manifest),
                "device": policy.device,
                "episodes": rows,
            },
        )
        print(f"Evaluated {variant}: {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
        del policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def interval(p, n):
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize(rows):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    p = k / n
    violations = Counter(v for r in rows for v in r["violations"])
    unmet = Counter(name for r in rows for name, v in r["components"].items() if not v)
    tokens = sum(r["tokens"] for r in rows)
    sec = sum(r["inference_s"] for r in rows)
    return {
        "n": n,
        "successes": k,
        "rate": p,
        "wilson95": interval(p, n),
        "partial_completion_rate": sum(not r["success"] and r["reward"] > 0 for r in rows) / n,
        "violation_rate": sum(bool(r["violations"]) for r in rows) / n,
        "mean_reward": statistics.mean(r["reward"] for r in rows),
        "mean_actions": statistics.mean(len(r["actions"]) for r in rows),
        "tokens_per_success": tokens / k if k else None,
        "mean_input_tokens": tokens / n,
        "inference_seconds_per_success": sec / k if k else None,
        "mean_inference_seconds": sec / n,
        "violations": dict(violations),
        "unmet_components": dict(unmet),
    }


def paired(left, right):
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Paired comparison requires identical task IDs")
    groups = defaultdict(list)
    for a, b in zip(left, right):
        groups[a["domain"]].append(int(a["success"]) - int(b["success"]))
    rng = random.Random(412)
    samples = sorted(
        sum(sum(rng.choices(v, k=len(v))) for v in groups.values()) / len(left) for _ in range(2500)
    )
    return {
        "delta": sum(sum(v) for v in groups.values()) / len(left),
        "paired_bootstrap95": [samples[62], samples[-63]],
        "improved": sum(a["success"] and not b["success"] for a, b in zip(left, right)),
        "regressed": sum(b["success"] and not a["success"] for a, b in zip(left, right)),
    }


def reports(cfg, rows, manifest_sha256):
    by_domain = {}
    for name, episodes in rows.items():
        by_domain[name] = {"all": summarize(episodes)}
        for domain in cfg["evaluation_domains"]:
            by_domain[name][domain] = summarize([r for r in episodes if r["domain"] == domain])
    comparisons = [("prompted", "base"), ("sft-half", "sft"), ("rlvr-binary", "rlvr")]
    for i, seed in enumerate(cfg["seeds"]):
        suffix = "" if i == 0 else f"-{seed}"
        comparisons.extend(
            [
                ("sft" + suffix, "prompted"),
                ("dpo" + suffix, "sft" + suffix),
                ("rlvr" + suffix, "sft" + suffix),
            ]
        )
    deltas = {f"{a} vs {b}": paired(rows[a], rows[b]) for a, b in comparisons}
    metrics = {
        "variants": by_domain,
        "paired": deltas,
        "domains": cfg["evaluation_domains"],
        "manifest_sha256": manifest_sha256,
    }
    families = {
        name: {
            family: summarize([r for r in episodes if (r["domain"] + "/" + r["family"]) == family])
            for family in sorted({r["domain"] + "/" + r["family"] for r in episodes})
        }
        for name, episodes in rows.items()
    }
    sources = {
        name: {
            source: summarize([r for r in episodes if (r["domain"] + "/" + r["group"]) == source])
            for source in sorted({r["domain"] + "/" + r["group"] for r in episodes})
        }
        for name, episodes in rows.items()
    }
    faults = {
        name: {
            condition: summarize(subset)
            for condition in ("ok", "transient", "offline")
            if (subset := [r for r in episodes if r.get("provider_condition") == condition])
        }
        for name, episodes in rows.items()
    }
    return {
        "metrics.json": metrics,
        "task-families.json": families,
        "source-groups.json": sources,
        "travel-conditions.json": faults,
    }


def report(root, cfg):
    registry = read(root / "registry.json")
    manifest = read(root / "manifest.json")
    if digest(manifest) != registry["manifest_sha256"]:
        raise ValueError("Evaluation manifest does not match the registry")
    rows = {}
    for name, entry in registry["variants"].items():
        record = read(root / entry["evaluation"])
        validate_evaluation(record, name, registry, manifest)
        rows[name] = record["episodes"]
    for filename, contents in reports(cfg, rows, digest(manifest)).items():
        write(root / filename, contents)


if __name__ == "__main__":
    raise SystemExit("Use python -m verirl.learning.study evaluate or report")
