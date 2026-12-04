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
    runs = [
        (Path(entry["run"]), read(root / entry["run"]))
        for entry in registry["variants"].values()
        if "run" in entry
    ]
    colors = ["#125c7c", "#c87925"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, variant, field in zip(axes, ("sft", "dpo", "rlvr"), ("loss", "loss", "reward")):
        arms = [(path, info) for path, info in runs if info["variant"] == variant]
        for j, (run, info) in enumerate(arms):
            rows = read(root / run.parent / "curve.json")
            ax.plot(
                [r["step"] for r in rows],
                [r[field] for r in rows],
                color=colors[j % len(colors)],
                alpha=0.8,
                label=f"Seed {info['seed']}",
            )
        ax.set(
            title=variant.upper(),
            xlabel="Sampled update group" if variant == "rlvr" else "Optimizer step",
            ylabel="Mean terminal reward" if variant == "rlvr" else "Training loss",
        )
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(out / "training-curves.png", dpi=160)
    plt.close(fig)
    names = ["base", "prompted", "sft", "dpo", "rlvr"]
    domains = report["domains"]
    fig, axes = plt.subplots(
        1,
        len(domains),
        figsize=(3 * len(domains), 4),
        squeeze=False,
        layout="constrained",
        sharey=True,
    )
    for ax, domain in zip(axes[0], domains):
        for i, name in enumerate(names):
            cell = metrics[name][domain]
            p = cell["rate"]
            lo, hi = cell["wilson95"]
            ax.errorbar(
                i, p, yerr=[[max(0, p - lo)], [max(0, hi - p)]], fmt="o", capsize=3, color=colors[0]
            )
        ax.set(
            xticks=range(len(names)),
            xticklabels=names,
            ylim=(-0.03, 1.04),
            title=f"{domain.capitalize()} (n={metrics['base'][domain]['n']})",
        )
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Verified success fraction")
    seed = read(root / registry["variants"]["sft"]["run"])["seed"]
    fig.suptitle(f"Frozen test scenarios · seed {seed} · 95% Wilson intervals")
    fig.savefig(out / "training-endpoints.png", dpi=160)
    plt.close(fig)
    first_seed = read(root / registry["variants"]["sft"]["run"])["seed"]
    plot_summary(report, runs, first_seed, out)


def plot_summary(report, runs, first_seed, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    remaining = {info["seed"] for _, info in runs if info["variant"] == "sft"} - {first_seed}
    if len(remaining) != 1:
        return
    second_seed = remaining.pop()
    main_seeds = [(first_seed, ""), (second_seed, f"-{second_seed}")]

    colors = ("#146760", "#8f4c16")
    markers = ("o", "s")
    fig, (rates, changes) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for ax in (rates, changes):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", color="#dce4e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
    rates.set_title("Verified task success", loc="left", fontweight="bold")
    changes.set_title("Change versus the comparison policy", loc="left", fontweight="bold")

    labels = ["Base", "Guided prompt", "SFT", "SFT + DPO", "SFT + RLVR"]
    names = ["base", "prompted", "sft", "dpo", "rlvr"]
    variants = report["variants"]
    rates.set_yticks(range(len(names)), labels)
    for index, name in enumerate(names):
        for position, (_, suffix) in enumerate(main_seeds):
            if index < 2 and position > 0:
                continue
            point = variants[name + suffix if index >= 2 else name]["all"]
            y = index if index < 2 else index + (-0.14 if position == 0 else 0.14)
            color = "#505f6b" if index < 2 else colors[position]
            low, high = point["wilson95"]
            value = point["rate"]
            rates.errorbar(
                value,
                y,
                xerr=[[value - low], [high - value]],
                fmt=markers[position],
                color=color,
                capsize=3,
                linewidth=1.45,
                markersize=5,
            )
    rates.xaxis.set_major_formatter(PercentFormatter(1))
    rates.set_xlim(left=0)
    size = variants["base"]["all"]["n"]
    rates.set_xlabel(f"{size} held-out tasks per policy · 95% Wilson intervals")

    changes.axvline(0, color="#6c7c87", linewidth=1)
    changes.set_yticks(range(3), ["SFT vs guided", "DPO vs SFT", "RLVR vs SFT"])
    for position, (seed, suffix) in enumerate(main_seeds):
        for index, (left, right) in enumerate(
            (("sft", "prompted"), ("dpo", "sft"), ("rlvr", "sft"))
        ):
            right_name = right if index == 0 else right + suffix
            point = report["paired"][f"{left}{suffix} vs {right_name}"]
            low, high = [v * 100 for v in point["paired_bootstrap95"]]
            delta = point["delta"] * 100
            changes.errorbar(
                delta,
                index + (-0.12 if position == 0 else 0.12),
                xerr=[[delta - low], [high - delta]],
                fmt=markers[position],
                color=colors[position],
                capsize=3,
                linewidth=1.45,
                markersize=5,
                label=f"Seed {seed}" if index == 0 else None,
            )
    changes.legend(frameon=False, loc="upper right")
    changes.set_ylim(2.65, -0.75)
    changes.set_xlabel("Percentage points · paired 95% bootstrap intervals")
    fig.savefig(output / "benchmark-summary.png", dpi=240)
    fig.savefig(output / "benchmark-summary.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    plot(args.study, args.out)
