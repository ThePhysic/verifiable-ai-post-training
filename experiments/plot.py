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
    metrics = read(root / "metrics.json")["variants"]
    colors = ["#125c7c", "#c87925"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, variant, field in zip(axes, ("sft", "dpo", "rlvr"), ("loss", "loss", "reward")):
        for j, suffix in enumerate(("", "-7602")):
            run = Path(registry["variants"][variant+suffix]["run"])
            rows = read(root / run.parent / "curve.json")
            ax.plot([r["step"] for r in rows], [r[field] for r in rows], color=colors[j], alpha=.8,
                    label=f"Seed {run.parent.parent.name}")
        ax.set(title=variant.upper(), xlabel="Sampled update group" if variant == "rlvr" else "Optimizer step",
               ylabel="Mean terminal reward" if variant == "rlvr" else "Training loss")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)
    names = ["base", "prompted", "sft", "dpo", "rlvr"]
    domains = ["quant", "industrial", "software", "travel"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, domain in zip(axes, domains):
        for i, name in enumerate(names):
            cell = metrics[name][domain]
            p = cell["rate"]
            lo, hi = cell["wilson95"]
            ax.errorbar(i, p, yerr=[[max(0,p-lo)], [max(0,hi-p)]], fmt="o", capsize=3, color=colors[0])
        ax.set(xticks=range(len(names)), xticklabels=names, ylim=(-.03, 1.04), title=domain.capitalize())
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Verified success fraction")
    fig.suptitle("Frozen test scenarios · 24 per domain · seed 7601 · 95% Wilson intervals")
    fig.savefig(out / "training-endpoints.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    plot(args.study, args.out)
