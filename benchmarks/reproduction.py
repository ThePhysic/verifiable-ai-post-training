"""Compare independently produced checkpoints, decisions and outcomes for one protocol."""

import argparse
import hashlib
import json
from pathlib import Path

from verirl.data import write_json
from verirl.learning.audit import audit
from verirl.learning.study import digest, read


def compare(reference, repeat, protocol):
    reports = [audit(root, protocol) for root in (reference, repeat)]
    if reports[0] != reports[1]:
        raise ValueError("Releases cover different cohorts")

    files = ("manifest.json", "data.json", "demonstrations.json", "preferences.json")
    inputs = {}
    for name in files:
        original = digest(read(reference / name))
        if digest(read(repeat / name)) != original:
            raise ValueError(f"Input mismatch: {name}")
        inputs[name] = original

    registry = read(reference / "registry.json")
    rerun = read(repeat / "registry.json")
    if registry != rerun:
        raise ValueError("Registry or checkpoint file hashes differ")
    policies = {}
    decision_fields = (
        "id",
        "domain",
        "split",
        "seed",
        "version",
        "family",
        "group",
        "actions",
        "success",
        "reward",
        "violations",
        "components",
        "tokens",
        "termination",
    )
    for name, entry in registry["variants"].items():
        pair = []
        for root in (reference, repeat):
            rows = read(root / entry["evaluation"])["episodes"]
            pair.append([{k: row[k] for k in decision_fields} for row in rows])
        if digest(pair[0]) != digest(pair[1]):
            raise ValueError(f"Held-out actions or outcomes differ: {name}")
        result = {
            "episodes": len(pair[0]),
            "successes": sum(r["success"] for r in pair[0]),
            "decisions_sha256": digest(pair[0]),
        }
        if "adapter" in entry:
            model = Path(entry["adapter"]) / "adapter_model.safetensors"
            a, b = ((root / model).read_bytes() for root in (reference, repeat))
            if a != b:
                raise ValueError(f"Adapter bytes differ: {name}")
            result["adapter_sha256"] = hashlib.sha256(a).hexdigest()
            runs = Path(entry["run"]).parent
            rollouts = runs / "rollouts.json"
            if (reference / rollouts).is_file():
                before, after = (read(root / rollouts) for root in (reference, repeat))
                if digest(before) != digest(after):
                    raise ValueError(f"Online decisions differ: {name}")
                result["rollouts_sha256"] = digest(before)
        policies[name] = result
    return {
        "upstream_revision": registry["revision"],
        "inputs": inputs,
        "audit_counts": reports[0],
        "policies": policies,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("experiments/protocol.json"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    comparison = compare(args.reference, args.repeat, args.protocol)
    if args.out:
        write_json(args.out, comparison)
    else:
        print(json.dumps(comparison, indent=2))
