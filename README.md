# VeriRL · Verifiable language-model post-training

[![Verify](https://github.com/ThePhysic/verifiable-ai-post-training/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/ThePhysic/verifiable-ai-post-training/actions/workflows/checks.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/Python-3.11%E2%80%933.12-3776AB)](pyproject.toml)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-EE4C2C)](experiments/requirements.txt)

VeriRL tests how open-weight post-training changes tool use in quantitative research, industrial operations, defensive software correctness, and travel servicing. A model selects an action from the current tool menu, the simulator executes it, and a verifier checks the resulting state and evidence.

**Supervised fine-tuning raised verified completions from 9/96 to 28/96 and 23/96 across two training seeds.** Direct preference optimization (DPO) and reinforcement learning from verifiable rewards (RLVR) showed inconsistent incremental gains. A fresh run reproduced all eight Qwen2.5-0.5B-Instruct adapters byte for byte and matched all 960 held-out decisions on the tested stack. [Research report](reports/training.md) · [Reproduction evidence](reports/reproduction.json)

**[Open the public trajectory explorer](https://thephysic.github.io/verifiable-ai-post-training/)** · [CPU quick start](#cpu-quick-start) · [Study and implementation map](#study-and-implementation-map)

## Results on the frozen benchmark

| Policy | Seed 7601 | Seed 7602 |
|---|---:|---:|
| Original instruction model | 8/96 | Same baseline |
| Guided prompt | 9/96 | Same baseline |
| Supervised fine-tuning (SFT) | **28/96** | **23/96** |
| SFT + DPO | 29/96 | 19/96 |
| SFT + RLVR | 26/96 | 27/96 |

The paired SFT gains were **+19.8** and **+14.6 percentage points**. The paired intervals for DPO and RLVR crossed zero relative to their SFT parents. The study measures bounded action selection on synthetic workflows with shared templates. Quantitative, industrial, and travel evaluations hold out source groups. Software correctness was held out of all training. [Domain results, ablations, and limitations](reports/training.md#held-out-outcomes)

![Two-panel benchmark figure showing higher SFT success rates and paired DPO and RLVR intervals crossing zero.](reports/benchmark-summary.png)

The left panel shows 95% Wilson intervals for success. The right panel shows paired 95% bootstrap intervals conditional on the benchmark's source groups. [Vector PDF](reports/benchmark-summary.pdf) · [Recorded metrics](experiments/release/metrics.json) · [Figure source](experiments/plot.py)

## Inspect a recorded decision

Compare all ten evaluated policies, filter by domain or task family, and open a success or failure to inspect its tool responses and verifier scores. Every displayed path was reconstructed from recorded actions and the frozen environment.

[![Explorer screenshot showing the model comparison, a training curve, and a recorded travel episode](reports/explorer-overview.png)](https://thephysic.github.io/verifiable-ai-post-training/)

[Public demo](https://thephysic.github.io/verifiable-ai-post-training/) · [Expanded episode screenshot](reports/explorer-episode.png) · [Offline HTML](reports/explorer.html) · [Explorer guide](docs/explorer.md)

## CPU quick start

Activate a Python 3.11 or 3.12 virtual environment and run these commands from the checkout. The CPU install needs no Docker, accelerator, or model weights.

```sh
python -m pip install .
verirl run travel --split validation --seed 7 --out travel-trace.json
verirl replay travel-trace.json
python -m verirl.learning.audit
```

`verirl run` executes the reference policy in the simulator. `verirl replay` checks that trace and prints `{"valid": true}`. The release audit replays recorded model choices, checks derived results, and prints the summary below.

```json
{
  "evaluation_episodes": 960,
  "sample_traces": 76,
  "online_trajectories": 384
}
```

**Fresh model inference** loads the pinned Qwen weights and makes new decisions on the current environment. On a CPU host, run the following from the checkout.

```sh
python -m pip install ".[learning]"
verirl run travel --split validation --seed 7 --policy sft
```

[Training and reproduction](docs/model-card.md#reproduce-the-study) · [Model registry](experiments/release/registry.json) · [HTTP deployment](docs/deployment.md)

## Architecture and original work

```mermaid
flowchart LR
    A[Records and seeded tasks] --> B[Simulators and verifiers]
    B --> C[Public tool trajectories]
    C --> D[SFT, DPO, and online RLVR]
    B -->|Verified rewards| D
    D --> E[Frozen evaluation and adapter registry]
    E --> F[Explorer and inference service]
```

- **Executable tasks and verifiers.** Four domain modules test numerical evidence, constraints, and final state through a shared scenario, observation, and replay interface. [Environment API](docs/platform.md) · [Domain design](docs/domains.md)
- **Post-training from execution.** The study derives demonstrations and counterfactual preferences from verified paths and uses terminal outcomes for online multi-turn updates. [Training implementation](src/verirl/learning/study.py) · [Model card](docs/model-card.md)
- **Auditable execution.** The release auditor regenerates study inputs and metrics. The project includes lease-fenced workers, a versioned HTTP action service, and isolated verification of controlled Python and C/C++ fixtures. [Audit implementation](src/verirl/learning/audit.py) · [Worker evidence](reports/infrastructure.json) · [Serving measurements](reports/serving.md)

Previous portfolio work informed replay, worker isolation, adapter integration, and state accounting. The repository records the reuse decisions and credits upstream Qwen, PyTorch, Transformers, and PEFT. [Reuse assessment](docs/domains.md#portfolio-source-assessment) · [Attribution](NOTICE.md) · [Rights and upstream licensing](LICENSE)

## Study and implementation map

| If you want to… | Start here |
|---|---|
| Evaluate the conclusions | [Technical report](reports/training.md), [frozen protocol](experiments/protocol.json), [derived metrics](experiments/release/metrics.json) |
| Inspect the data and splits | [Dataset card](docs/dataset-card.md), [overlap audit](experiments/release/overlap.json), [frozen manifest](experiments/release/manifest.json) |
| Follow a task from input to verdict | [Mean reversion, industrial records, and travel](docs/domains.md), [defensive software verification](docs/software-correctness.md), [domain source](src/verirl/domains) |
| Reproduce or deploy a model | [Model card](docs/model-card.md), [reproduction comparison](benchmarks/reproduction.py), [serving guide](docs/deployment.md) |
| Extend or maintain the platform | [Architecture and CLI](docs/platform.md), [runnable domain extension](examples/extend.py), [CI checks](.github/workflows/checks.yml) |
