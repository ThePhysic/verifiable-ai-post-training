"""Run the frozen-manifest Qwen experiment with restartable, isolated training arms."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

from .policy import BASE, REVISION, Policy, sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_data(root, manifest):
    metadata = read(root / "data.json")
    for filename, field in (("demonstrations.json", "sft_sha256"), ("preferences.json", "pairs_sha256")):
        if digest(read(root / filename)) != metadata[field]:
            raise ValueError(f"Training data checksum mismatch: {filename}")
    if metadata["source_manifest_sha256"] != digest(manifest):
        raise ValueError("Training examples refer to a different manifest")


def freeze(root, cfg):
    from verirl.core import scenarios

    manifests = {}
    groups = set()
    for split, count in cfg["counts"].items():
        rows = scenarios(split, count_per_domain=count, seed=cfg["scenario_seed"])
        domains = set(cfg["evaluation_domains"])
        if {r["domain"] for r in rows} != domains:
            raise ValueError("Incomplete benchmark domain coverage")
        if any(sum(r["domain"] == d for r in rows) != count for d in domains):
            raise ValueError("Unexpected domain counts")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate IDs in {split}")
        cohort = {(r["domain"], r["group"]) for r in rows}
        if groups & cohort:
            raise ValueError("Scenario source groups span multiple splits")
        groups.update(cohort)
        manifests[split] = rows
    manifest = {"protocol_sha256": digest(cfg), "splits": manifests}
    target = root / "manifest.json"
    if target.exists() and read(target) != manifest:
        raise ValueError("Refusing to replace a frozen manifest")
    write(target, manifest)


def demonstrations(root, cfg, manifest):
    from verirl.core import make_episode

    rows = []
    prefs = []
    rng = random.Random(cfg["scenario_seed"])
    split = [s for s in manifest["splits"]["train"] if s["domain"] in cfg["training_domains"]]
    for scenario in split:
        episode = make_episode(scenario)
        actions = []
        examples = []
        while not episode.done:
            obs = episode.observe()
            action = episode.reference()
            examples.append({"scenario": scenario["id"], "observation": obs, "action": action})
            actions.append(action)
            episode.step(action)
        verdict = episode.verify()
        if not verdict["success"]:
            raise ValueError(f"Reference demonstration failed for {scenario['id']}")
        rows.extend(examples)
        for turn, example in enumerate(examples):
            alternatives = list(set(range(len(example["observation"]["actions"]))) - {actions[turn]})
            rng.shuffle(alternatives)
            for alternative in alternatives:
                branch = make_episode(scenario)
                for action in actions[:turn]:
                    branch.step(action)
                branch.step(alternative)
                while not branch.done:
                    branch.step(branch.reference())
                outcome = branch.verify()
                if verdict["reward"] > outcome["reward"] + 1e-8:
                    prefs.append({**example, "rejected": alternative, "preferred_reward": verdict["reward"],
                                  "rejected_reward": outcome["reward"]})
                    break
    if not prefs:
        raise ValueError("No verifier-grounded preference pairs")
    write(root / "demonstrations.json", rows)
    write(root / "preferences.json", prefs)
    write(root / "data.json", {"synthetic": True, "train_scenarios": len(split), "demonstrations": len(rows),
                               "preferences": len(prefs), "sft_sha256": digest(rows), "pairs_sha256": digest(prefs),
                               "source_manifest_sha256": digest(manifest)})


def seed_all(seed):
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(root, cfg, manifest, seed, variant, device):
    import torch
    import torch.nn.functional as F

    if variant not in {"sft", "sft-half", "dpo", "rlvr", "rlvr-binary"}:
        raise ValueError(variant)
    output = root / "runs" / str(seed) / variant
    done = output / "run.json"
    identity = {"seed": seed, "variant": variant, "manifest_sha256": digest(manifest), "protocol_sha256": digest(cfg)}
    identity["training_data"] = read(root / "data.json")
    sft = variant.startswith("sft")
    source = output.parent / "sft"
    if not sft:
        parent = read(source / "run.json")
        parent_digest = sha256(source / "checkpoint/adapter_model.safetensors")
        if (parent.get("weights_sha256") != parent_digest or parent.get("variant") != "sft"
                or any(parent.get(key) != identity[key] for key in ("seed", "manifest_sha256", "protocol_sha256", "training_data"))):
            raise ValueError("SFT parent identity or weights do not match this experiment")
        identity["parent_weights_sha256"] = parent_digest
    if done.exists():
        existing = read(done)
        if any(existing[key] != value for key, value in identity.items()):
            raise ValueError("Prior run belongs to different experiment")
        if sha256(output / "checkpoint/adapter_model.safetensors") != existing["weights_sha256"]:
            raise ValueError("Saved weights differ from the completed run")
        if not (output / "checkpoint/adapter_config.json").is_file() or not (output / "curve.json").is_file():
            raise ValueError("Completed run is missing a checkpoint configuration or learning curve")
        return
    start = time.monotonic()
    seed_all(seed)
    policy = Policy(device)
    policy.model.eval()
    dpo = variant == "dpo"
    if sft:
        policy.new_adapter()
    else:
        policy.attach(source / "checkpoint", trainable=True)
    policy.model.eval()  # Gradients are enabled; dropout is zero in every arm.
    lr = cfg["sft_lr" if sft else "dpo_lr" if dpo else "rl_lr"]
    params = [p for p in policy.model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    history = []
    counts = {"optimizer_steps": 0, "sampled_trajectories": 0, "zero_reward_variance_groups": 0}
    if policy.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    if sft or dpo:
        data = read(root / ("demonstrations.json" if sft else "preferences.json"))
        if variant == "sft-half":
            ids = {s["id"] for domain in cfg["training_domains"] for s in
                   [r for r in manifest["splits"]["train"] if r["domain"] == domain][::2]}
            data = [r for r in data if r["scenario"] in ids]
        counts["distinct_training_scenarios_available"] = len({r["scenario"] for r in data})
        batch_size = cfg["sft_batch" if sft else "dpo_batch"]
        if dpo:
            ref_margins = []
            with torch.no_grad():
                for i in range(0, len(data), batch_size):
                    batch = data[i:i+batch_size]
                    logits = policy.logits([row["observation"] for row in batch])
                    ref_margins.extend(float(logits[j, r["action"]] - logits[j, r["rejected"]])
                                       for j, r in enumerate(batch))
        for step in range(cfg["sft_steps" if sft else "dpo_steps"]):
            indices = rng.choices(range(len(data)), k=batch_size)
            batch = [data[i] for i in indices]
            logits = policy.logits([r["observation"] for r in batch])
            chosen = torch.tensor([r["action"] for r in batch], device=policy.device)
            if sft:
                loss = F.cross_entropy(logits, chosen)
            else:
                rejected = [r["rejected"] for r in batch]
                margins = logits[range(batch_size), chosen] - logits[range(batch_size), rejected]
                reference = torch.tensor([ref_margins[i] for i in indices], device=policy.device)
                loss = -F.logsigmoid(cfg["beta"] * (margins - reference)).mean()
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"], error_if_nonfinite=True)
            optim.step()
            counts["optimizer_steps"] += 1
            history.append({"step": step + 1, "loss": float(loss.detach()), "elapsed_s": time.monotonic()-start})
    else:
        from verirl.core import make_episode

        tasks = [s for s in manifest["splits"]["train"] if s["domain"] in cfg["training_domains"]]
        group = cfg["rollout_group"]
        rollouts = []
        for step in range(cfg["rl_steps"]):
            task = rng.choice(tasks)
            episodes = [make_episode(task) for _ in range(group)]
            paths = [[] for _ in episodes]
            with torch.no_grad():
                while any(not ep.done for ep in episodes):
                    live = [i for i, ep in enumerate(episodes) if not ep.done]
                    observations = [episodes[i].observe() for i in live]
                    probs = policy.logits(observations).softmax(-1)
                    sampled = probs.multinomial(1).flatten().tolist()
                    for i, obs, action in zip(live, observations, sampled):
                        paths[i].append((obs, action))
                        episodes[i].step(action)
            verdicts = [ep.verify() for ep in episodes]
            rewards = torch.tensor([float(v["success"] if variant == "rlvr-binary" else v["reward"])
                                    for v in verdicts], device=policy.device)
            rollouts.extend({"step": step+1, "scenario": task["id"], "actions": [a for _, a in path],
                             "reward": v["reward"], "success": v["success"]} for path, v in zip(paths, verdicts))
            advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
            loss_val = 0.0
            if rewards.max() > rewards.min():
                optim.zero_grad()
                experiences = [(obs, action, advantages[i]) for i, path in enumerate(paths) for obs, action in path]
                for i in range(0, len(experiences), cfg["sft_batch"]):
                    batch = experiences[i:i+cfg["sft_batch"]]
                    logp = policy.logits([o for o, _, _ in batch]).log_softmax(-1)
                    terms = [logp[j, a] * adv for j, (_, a, adv) in enumerate(batch)]
                    loss = -torch.stack(terms).sum() / group
                    loss.backward()
                    loss_val += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"], error_if_nonfinite=True)
                optim.step()
                counts["optimizer_steps"] += 1
            else:
                counts["zero_reward_variance_groups"] += 1
            counts["sampled_trajectories"] += group
            history.append({"step": step+1, "reward": float(rewards.mean()), "loss": loss_val,
                            "elapsed_s": time.monotonic()-start})
        write(output / "rollouts.json", rollouts)
    policy.model.save_pretrained(output / "checkpoint", safe_serialization=True, save_embedding_layers=False)
    # PEFT generates a platform-dependent card; the release carries its own shared model card.
    auto_card = output / "checkpoint/README.md"
    auto_card.unlink(missing_ok=True)
    write(output / "curve.json", history)
    from importlib.metadata import version
    packages = {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")}
    write(done, {**identity, **counts, "trainable_parameters": sum(p.numel() for p in params),
                 "input_tokens_processed_including_reference": policy.tokens, "lr": lr, "elapsed_s": time.monotonic()-start,
                 "libraries": packages, "platform": platform.platform(), "python": platform.python_version(),
                 "device": policy.device, "hardware": torch.cuda.get_device_name() if policy.device.startswith("cuda") else platform.machine(),
                 "peak_cuda_bytes_allocated": torch.cuda.max_memory_allocated() if policy.device.startswith("cuda") else None,
                 "base": BASE, "revision": REVISION, "weights_sha256": sha256(output / "checkpoint/adapter_model.safetensors")})
    print(f"Finished {seed} {variant} in {time.monotonic()-start:.1f}s", flush=True)


def register(root, cfg, manifest):
    variants = {"base": {"guided": False}, "prompted": {"guided": True}}
    for seed in cfg["seeds"]:
        arms = ["sft", "dpo", "rlvr"]
        if seed == cfg["seeds"][0]:
            arms += ["sft-half", "rlvr-binary"]
        for variant in arms:
            run = Path("runs") / str(seed) / variant
            info = read(root / run / "run.json")
            if info["manifest_sha256"] != digest(manifest) or info["protocol_sha256"] != digest(cfg):
                raise ValueError("Run provenance mismatch")
            checkpoint = run / "checkpoint"
            files = {name: sha256(root / checkpoint / name) for name in ("adapter_model.safetensors", "adapter_config.json")}
            if files["adapter_model.safetensors"] != info["weights_sha256"]:
                raise ValueError("Weights differ from run record")
            name = variant if seed == cfg["seeds"][0] else f"{variant}-{seed}"
            variants[name] = {"guided": True, "adapter": checkpoint.as_posix(), "files": files,
                              "run": (run / "run.json").as_posix(), "evaluation": f"evaluation/{name}.json"}
    for name in ("base", "prompted"):
        variants[name]["evaluation"] = f"evaluation/{name}.json"
    write(root / "registry.json", {"base": BASE, "revision": REVISION, "license": "Apache-2.0",
                                   "manifest_sha256": digest(manifest), "variants": variants})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "prepare", "train", "evaluate", "report"])
    parser.add_argument("--study", type=Path, default=Path("experiments/release"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/protocol.json"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = args.study
    cfg = read(args.protocol)
    if args.stage == "freeze":
        freeze(root, cfg)
        return
    manifest = read(root / "manifest.json")
    if digest(cfg) != manifest["protocol_sha256"]:
        raise ValueError("Protocol differs from the frozen manifest")
    if args.stage == "prepare":
        demonstrations(root, cfg, manifest)
    elif args.stage == "train":
        import torch
        verify_data(root, manifest)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(4)
        for seed in cfg["seeds"]:
            arms = ["sft", "dpo", "rlvr"]
            if seed == cfg["seeds"][0]:
                arms.extend(["sft-half", "rlvr-binary"])
            for variant in arms:
                train(root, cfg, manifest, seed, variant, args.device)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        register(root, cfg, manifest)
    else:
        from .evaluation import evaluate, report
        if args.stage == "evaluate":
            evaluate(root, manifest, args.device)
        else:
            report(root, cfg)


if __name__ == "__main__":
    main()
