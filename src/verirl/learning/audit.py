"""Independently replay published model decisions and verify release provenance on CPU."""
from pathlib import Path

from verirl.core import make_episode, scenarios

from .evaluation import summarize, valid_samples
from .policy import BASE, REVISION, sha256
from .study import digest, read, verify_data


def audit(root, protocol=Path("experiments/protocol.json")):
    root = Path(root)
    registry = read(root / "registry.json")
    manifest = read(root / "manifest.json")
    cfg = read(protocol)
    if (registry["base"], registry["revision"]) != (BASE, REVISION) or digest(cfg) != manifest["protocol_sha256"]:
        raise ValueError("Release configuration differs from the frozen protocol")
    expected_names = {"base", "prompted", "sft-half", "rlvr-binary"}
    for i, seed in enumerate(cfg["seeds"]):
        expected_names.update(name if i == 0 else f"{name}-{seed}" for name in ("sft", "dpo", "rlvr"))
    if set(registry["variants"]) != expected_names:
        raise ValueError("Registry variants differ from the frozen study")
    for split, n in cfg["counts"].items():
        if manifest["splits"][split] != scenarios(split, n, cfg["scenario_seed"]):
            raise ValueError("Registered source groups differ from the frozen study")
    if digest(manifest) != registry["manifest_sha256"]:
        raise ValueError("Invalid manifest digest")
    verify_data(root, manifest)
    train = {r["id"]: r for r in manifest["splits"]["train"]}
    test = manifest["splits"]["test"]
    metrics = read(root / "metrics.json")
    if metrics["manifest_sha256"] != digest(manifest) or set(metrics["variants"]) != expected_names:
        raise ValueError("Metrics refer to a different experiment")
    episodes = 0
    samples = 0
    rollouts = 0
    for name, model in registry["variants"].items():
        if "adapter" in model:
            for filename, expected in model["files"].items():
                if sha256(root / model["adapter"] / filename) != expected:
                    raise ValueError(f"Changed adapter file in {name}")
            recorded = read(root / model["run"])
            expected_name = recorded["variant"] if recorded["seed"] == cfg["seeds"][0] else f"{recorded['variant']}-{recorded['seed']}"
            if (expected_name != name or recorded["seed"] not in cfg["seeds"]
                    or recorded["base"] != BASE or recorded["revision"] != REVISION
                    or recorded["manifest_sha256"] != digest(manifest)
                    or recorded["protocol_sha256"] != manifest["protocol_sha256"]
                    or recorded["weights_sha256"] != model["files"]["adapter_model.safetensors"]
                    or recorded["training_data"] != read(root / "data.json")):
                raise ValueError(f"Training provenance mismatch in {name}")
            if "parent_weights_sha256" in recorded:
                parent = root / Path(model["run"]).parent.parent / "sft/checkpoint/adapter_model.safetensors"
                if sha256(parent) != recorded["parent_weights_sha256"]:
                    raise ValueError(f"Incorrect SFT parent for {name}")
            if recorded["sampled_trajectories"]:
                trajectories = read(root / Path(model["run"]).parent / "rollouts.json")
                if len(trajectories) != recorded["sampled_trajectories"]:
                    raise ValueError("Incorrect online trajectory count")
                for row in trajectories:
                    ep = make_episode(train[row["scenario"]])
                    for index in row["actions"]:
                        ep.step(index)
                    v = ep.verify()
                    if not ep.done or (v["success"], v["reward"]) != (row["success"], row["reward"]):
                        raise ValueError("Online rollout reward is not reproducible")
                    rollouts += 1
        saved = read(root / model["evaluation"])
        variant_digest = digest({"base": registry["base"], "revision": registry["revision"], "variant": model})
        if saved["variant_sha256"] != variant_digest or saved["manifest_sha256"] != digest(manifest):
            raise ValueError(f"Evaluation identity mismatch in {name}")
        if metrics["variants"][name]["all"] != summarize(saved["episodes"]):
            raise ValueError("Summary differs from observed results")
        for spec, row in zip(test, saved["episodes"], strict=True):
            if any(spec[key] != row[key] for key in spec):
                raise ValueError("Benchmark scenario mismatch")
            ep = make_episode(spec)
            for index in row["actions"]:
                ep.step(index)
            if not ep.done or any(row[k] != value for k, value in ep.verify().items()):
                raise ValueError(f"Observed result cannot be reproduced for {name}: {spec['id']}")
            episodes += 1
        traces = read(root / "traces" / f"{name}.json")
        if not valid_samples(saved["episodes"], traces):
            raise ValueError("Representative traces differ from the recorded decisions")
        samples += len(traces)
    return {"evaluation_episodes": episodes, "sample_traces": samples, "online_trajectories": rollouts}


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("experiments/release"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/protocol.json"))
    args = parser.parse_args()
    print(json.dumps(audit(args.study, args.protocol), indent=2))
