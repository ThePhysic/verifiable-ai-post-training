"""Regenerate the report figures from measured run and benchmark records."""
import argparse
from pathlib import Path

from verirl.learning.study import read


def plot(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    registry = read(root / "registry.json")
    report = read(root / "metrics.json")
    metrics = report["variants"]
    runs = [(Path(entry["run"]), read(root / entry["run"]))
            for entry in registry["variants"].values() if "run" in entry]
    colors = ["#125c7c", "#c87925"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, variant, field in zip(axes, ("sft", "dpo", "rlvr"), ("loss", "loss", "reward")):
        arms = [(path, info) for path, info in runs if info["variant"] == variant]
        for j, (run, info) in enumerate(arms):
            rows = read(root / run.parent / "curve.json")
            ax.plot([r["step"] for r in rows], [r[field] for r in rows], color=colors[j % len(colors)], alpha=.8,
                    label=f"Seed {info['seed']}")
        ax.set(title=variant.upper(), xlabel="Sampled update group" if variant == "rlvr" else "Optimizer step",
               ylabel="Mean terminal reward" if variant == "rlvr" else "Training loss")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)
    names = ["base", "prompted", "sft", "dpo", "rlvr"]
    domains = report["domains"]
    fig, axes = plt.subplots(1, len(domains), figsize=(3 * len(domains), 4), squeeze=False,
                             layout="constrained", sharey=True)
    for ax, domain in zip(axes[0], domains):
        for i, name in enumerate(names):
            cell = metrics[name][domain]
            p = cell["rate"]
            lo, hi = cell["wilson95"]
            ax.errorbar(i, p, yerr=[[max(0,p-lo)], [max(0,hi-p)]], fmt="o", capsize=3, color=colors[0])
        ax.set(xticks=range(len(names)), xticklabels=names, ylim=(-.03, 1.04),
               title=f"{domain.capitalize()} (n={metrics['base'][domain]['n']})")
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].set_ylabel("Verified success fraction")
    seed = read(root / registry["variants"]["sft"]["run"])["seed"]
    fig.suptitle(f"Frozen test scenarios · seed {seed} · 95% Wilson intervals")
    fig.savefig(out / "training-endpoints.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    plot(args.study, args.out)
