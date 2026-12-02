# Verifiable AI Post-Training & Reinforcement Learning Platform

This repository connects open-weight language-model training to executable tasks in quantitative research, industrial operations, software correctness and travel servicing. Each model decision selects a tool with concrete arguments from a shuffled menu. The tool changes the simulation, and a verifier checks the outcome. The release includes a frozen benchmark, eight trained Qwen2.5-0.5B-Instruct LoRA adapters, their training records, and the decisions that produced each reported score.

**Research result.** Supervised fine-tuning increased verified task completions from 9/96 for the prompted baseline to 28/96 and 23/96 across two training seeds. The incremental effect of preference optimization and online reinforcement learning changed direction across seeds. The strongest claim this study supports is improved bounded tool selection after supervised training on these synthetic workflows. [Research report](reports/training.md) · [Study protocol](experiments/protocol.json) · [Model card](docs/model-card.md)

| Policy | Quantitative /24 | Industrial /24 | Software /24 | Travel /24 | Overall /96 |
|---|---:|---:|---:|---:|---:|
| Original instruction model | 0 | 1 | 6 | 1 | 8 |
| Guided prompt | 0 | 3 | 5 | 1 | 9 |
| SFT, seed 7601 | 7 | 4 | 9 | 8 | 28 |
| SFT → DPO, seed 7601 | 10 | 5 | 7 | 7 | 29 |
| SFT → RLVR, seed 7601 | 9 | 3 | 6 | 8 | 26 |
| SFT, seed 7602 | 6 | 3 | 3 | 11 | 23 |
| SFT → DPO, seed 7602 | 9 | 2 | 0 | 8 | 19 |
| SFT → RLVR, seed 7602 | 11 | 3 | 4 | 9 | 27 |

Every row uses the same 96 scenarios. Software was held out of training entirely. The other three domains hold out source groups. Shared workflow templates, small sample sizes and partial reuse of intermediate public states limit generalization. The report gives paired uncertainty estimates, the half-dataset and binary-reward ablations, failure analysis and measured compute. [Source and overlap audit](docs/dataset-card.md) · [Per-policy results](experiments/release/evaluation) · [Offline trajectory explorer](reports/explorer.html)

## Reproduce a verified outcome

Use Python 3.11 or 3.12. From this checkout, activate a fresh virtual environment and run the following commands. These checks use the bundled fixture evidence and run on CPU.

```sh
python -m pip install .
verirl domains
verirl run travel --split validation --seed 7 --out travel-trace.json
verirl replay travel-trace.json
python -m verirl.learning.audit
```

The first run uses a privileged reference demonstrator. Replay reconstructs public observations and the verdict. The release audit replays the **recorded model actions** and checks artifact provenance. To actually run a trained model, install the learning dependencies, download or cache the pinned base weights, and select an adapter. The two commands below execute a fresh model trajectory and start a loopback inference service, respectively.

```sh
python -m pip install '.[learning]'
verirl run travel --split validation --seed 7 --policy sft
verirl serve --policy sft --device auto
```

To reproduce training, follow the model card's commands for freezing, preparing, training, evaluating and reporting into a fresh study directory. The original benchmark and protocol were committed at `378d58b` before training. The base weights are available from the upstream model repository. Checkpoint hashes, model identity and per-run configurations live alongside the release. [Model card and reproduction](docs/model-card.md) · [Registry](experiments/release/registry.json) · [Serving guide](docs/deployment.md)

## Follow a domain from input to evidence

| Domain | What to inspect |
|---|---|
| Quantitative research | Follow a mean-reversion hypothesis through lag construction, three walk-forward folds, turnover costs and a HAC interval. The separate research-program interface lets a researcher submit a numerical specification and audit the reported finding. [Protocol and example](docs/domains.md) |
| Industrial operations | Compile raw inspection sheets and movement records into executable batch disposition and reconciliation tasks. Inspect source selection, duplicate scanner events, evidence values and independent state checks. [Record compiler and worked example](docs/domains.md) |
| Defensive software verification | Inspect the owned Python, C and C++ edit catalog, isolated Linux audit, sanitizer configuration, hidden-oracle checks, throughput and reset measurements. Two fresh executions of the catalog produced the same evidence digest. [Software verification](docs/software-correctness.md) |
| Travel intelligence | Trace policy-specific refunds and rebooking against simulated reservation, inventory and ledger state. Compare how the same request resolves under different partner rules, including tool failure and escalation. [Partner example](docs/domains.md) · [Serving measurements](experiments/release/service-benchmark.json) |

## Platform and engineering evidence

- Explore trajectory steps, choices, scores and learning curves locally by opening the downloaded HTML report. The report is self-contained and uses measured release artifacts. [Explorer guide](docs/explorer.md)
- Inspect the interface between environment state, model execution, independent verification, training data, adapters and inference. Add a trusted domain to the registry by running `python examples/extend.py`. [Architecture and interfaces](docs/platform.md) · [Runnable extension](examples/extend.py)
- Submit durable jobs, run workers locally or through the coordinator, or reproduce a worker-loss recovery. The benchmark records final-state verification and rejects a stale worker's result. [Execution measurements](reports/infrastructure.json)
- Run `python -m pip install '.[dev]'` and `python -m pytest -q` for the local test suite. CI additionally runs linting, formatting checks, type checking, release replay and an installed-package smoke test. [CI workflow](.github/workflows/checks.yml)

The implementation was informed by five existing portfolio projects. Their domain, isolation and training decisions are documented with inspected revisions. The fine-tuning project at `eee7a4a6bedcbe3a3b092e1b8ec72207e42e52d7` supplied a compatible cached checkpoint and CUDA environment for the measured study. Its PEFT training and Transformers adapter loader informed the model integration here. The new constrained policy, verifier-based training objectives and public action service are independently installable. The remaining reuse decisions and earlier unstable PPO results are documented in the domain and software reports. [Domain reuse assessment](docs/domains.md) · [Defensive infrastructure assessment](docs/software-correctness.md)
