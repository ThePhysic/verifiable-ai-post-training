"""Independently replay published model decisions and verify release provenance on CPU."""

from pathlib import Path

from verirl.core import make_episode

from .evaluation import reports, valid_samples, validate_evaluation
from .overlap import overlap_results
from .study import digest, model_registry, read, study_manifest, verify_data
from .uniform import uniform_results


def audit(root, protocol=Path("experiments/protocol.json")):
    root = Path(root)
    registry = read(root / "registry.json")
    manifest = read(root / "manifest.json")
    cfg = read(protocol)
    if study_manifest(cfg) != manifest:
        raise ValueError("Protocol or generated scenarios differ from the frozen study")
    verify_data(root, manifest, cfg)
    if model_registry(root, cfg, manifest) != registry:
        raise ValueError("Registry differs from the protocol and recorded training runs")
    train = {
        r["id"]: r for r in manifest["splits"]["train"] if r["domain"] in cfg["training_domains"]
    }
    rows = {}
    samples = 0
    rollouts = 0
    for name, model in registry["variants"].items():
        if name.startswith("rlvr"):
            path = root / Path(model["run"]).parent / "rollouts.json"
            for row in read(path):
                ep = make_episode(train[row["scenario"]])
                for index in row["actions"]:
                    ep.step(index)
                verdict = ep.verify()
                if not ep.done or (verdict["success"], verdict["reward"]) != (
                    row["success"],
                    row["reward"],
                ):
                    raise ValueError("Online rollout reward is not reproducible")
                rollouts += 1
        saved = read(root / model["evaluation"])
        validate_evaluation(saved, name, registry, manifest)
        rows[name] = saved["episodes"]
        traces = read(root / "traces" / f"{name}.json")
        if not valid_samples(rows[name], traces):
            raise ValueError("Representative traces differ from the recorded decisions")
        samples += len(traces)
    for filename, expected in reports(cfg, rows, digest(manifest)).items():
        if read(root / filename) != expected:
            raise ValueError(f"Reported results differ from observations: {filename}")
    for filename, calculate in (
        ("overlap.json", overlap_results),
        ("uniform.json", uniform_results),
    ):
        if (root / filename).exists() and read(root / filename) != calculate(root):
            raise ValueError(f"Supplementary study results differ from replay: {filename}")
    return {
        "evaluation_episodes": sum(map(len, rows.values())),
        "sample_traces": samples,
        "online_trajectories": rollouts,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("experiments/release"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/protocol.json"))
    args = parser.parse_args()
    print(json.dumps(audit(args.study, args.protocol), indent=2))
