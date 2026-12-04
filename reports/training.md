# Does verified execution feedback improve tool selection?

[Project overview](../README.md) · [Public trajectory explorer](https://thephysic.github.io/verifiable-ai-post-training/) · [Model card](../docs/model-card.md) · [Dataset card](../docs/dataset-card.md)

An independent local rerun from release commit `bb04ecc` regenerated the frozen inputs, retrained all eight adapters from the pinned base on the same RTX 4060, and ran all ten policies on the held-out scenarios. The adapter weight files matched byte for byte. All 960 action sequences, verdicts and input-token counts matched, as did the 384 sampled online training trajectories. This establishes repeatability on the tested hardware and software stack. The comparison excludes execution times. To compare two completed study directories, run `python benchmarks/reproduction.py experiments/release reproduced`. [Comparison digests and counts](reproduction.json)

Supervised fine-tuning improved verified completion on this synthetic benchmark at both training seeds. The original model solved 8 of 96 frozen tasks. Adding guidance to the original prompt yielded 9 successes. Training rank-4 LoRA adapters on verified demonstrations yielded 28 and 23 successes. Additional DPO or online reinforcement learning produced different behaviors across domains and seeds. Neither follow-up method yielded a consistent aggregate gain over its SFT starting point.

## Experiment

Qwen2.5-0.5B-Instruct chose a letter identifying the next available tool from the public state. Each action changed the environment before the next decision. A trusted verifier scored final state, supporting evidence, constraint satisfaction, and required operations. The simulator executed the numerical calculations, record updates, and software test lookups. The measured capability is selection and sequencing of structured tools. This experiment does not measure independent program synthesis, unconstrained argument generation, or performance on real operational records.

We froze the protocol and source-separated task manifest before updating weights. Training used 72 scenarios across quantitative research, industrial operations and travel. The 202 demonstrated decisions contained 173 distinct public observations. The 104 preference decisions contained 100 distinct pairs. DPO used only alternatives whose executed terminal reward was lower under a common reference continuation. The models received the public observation as input and a selected action as their training target. For online RLVR, four sampled trajectories from the same scenario shared a group-relative terminal reward baseline. A second training seed repeated all three primary treatments. Neither seed received software demonstrations. [Frozen protocol](../experiments/protocol.json) · [Study inputs](../experiments/release/manifest.json) · [Model card and training details](../docs/model-card.md)

The 96 test tasks include 24 per domain with market, site, software-contract and partner groups absent from training. The held-out groups reuse workflow templates. Seven distinct public states appeared in both train and test. Zero complete reference paths crossed from train to test when menu order was ignored. Within test, the 96 tasks yielded 95 distinct complete reference paths under that comparison. The study used fixed checkpoints, identical tool menus and greedy evaluation throughout. The prompted model and all trained adapters shared the same prompt. [Overlap audit](../experiments/release/overlap.json) · [Dataset card](../docs/dataset-card.md)

## Held-out outcomes

Each domain cell counts verified successes out of 24. The final column shows a 95% Wilson interval for success across the 96 benchmark tasks.

| Policy | Seed | Quant | Industrial | Software | Travel | Total / 96 | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | — | 0 | 1 | 6 | 1 | 8 | 4.3–15.6% |
| Original with guidance | — | 0 | 3 | 5 | 1 | 9 | 5.0–16.9% |
| SFT | 7601 | 7 | 4 | 9 | 8 | 28 | 21.0–38.9% |
| SFT + DPO | 7601 | 10 | 5 | 7 | 7 | 29 | 21.9–40.0% |
| SFT + RLVR | 7601 | 9 | 3 | 6 | 8 | 26 | 19.2–36.7% |
| SFT | 7602 | 6 | 3 | 3 | 11 | 23 | 16.5–33.4% |
| SFT + DPO | 7602 | 9 | 2 | 0 | 8 | 19 | 13.1–28.9% |
| SFT + RLVR | 7602 | 11 | 3 | 4 | 9 | 27 | 20.1–37.8% |
| SFT, half scenarios | 7601 | 0 | 2 | 7 | 6 | 15 | 9.7–24.2% |
| SFT + binary RLVR | 7601 | 10 | 3 | 9 | 8 | 30 | 22.9–41.1% |

![Verified success rates with Wilson intervals for the first seed](training-endpoints.png)

[Both-seed benchmark and paired-effect figure (PDF)](benchmark-summary.pdf)

A separate, descriptive uniform-action policy solved 115 of 1,536 rollouts across the same 96 tasks, or 7.5%. Each task received 16 seeded draws. The sample size for the model comparisons remains 96 tasks. One uniformly chosen action per step can solve some of these bounded-menu simulations by chance. [Uniform baseline](../experiments/release/uniform.json)

### Paired comparisons

We resampled paired test cases within each domain 2,500 times. Entries are percentage-point changes in success with 95% bootstrap intervals. These intervals describe sampling variation among cases within the four benchmark domains. They hold the small set of tested source groups fixed, ignore between-run variability within a seed, and have no correction for multiple comparisons. The two seeds characterize observed variation and provide limited evidence about future training runs.

| Comparison | Seed 7601 | Seed 7602 |
|---|---:|---:|
| SFT minus prompted | +19.8 [11.5, 29.2] | +14.6 [5.2, 24.0] |
| DPO minus SFT | +1.0 [−8.3, 10.4] | −4.2 [−12.5, 4.2] |
| RLVR minus SFT | −2.1 [−10.4, 6.3] | +4.2 [−3.1, 11.5] |

For seed 7601, SFT converted 22 prompted failures into successes and lost three prompted successes. DPO then gained 11 cases and lost ten relative to the same SFT parent. Aggregate similarity conceals those exchanges. The SFT run reduced the fraction of tasks with a recorded constraint violation from 72.9% for the prompted baseline to 44.8%. The scope of this metric is the violations each verifier explicitly emits. [Paired results and per-domain metrics](../experiments/release/metrics.json)

### Generalization and failures

- **Quantitative research.** Both original prompts solved zero complete tasks. The two SFT policies solved seven and six. Seed 7601 SFT chose the specified feature incorrectly on ten tasks and produced an unsupported finding on twelve. It satisfied the walk-forward, fee-inclusive method check across the test set. Successful research episodes require the reported conclusion to agree with the audited interval, including when the hypothesis lacks support.
- **Industrial operations.** The best primary run solved five of 24 held-out plant tasks. Seed 7601 SFT missed the required evidence value eleven times, and the final workflow-state check failed twelve times. These outcomes support a limited claim about transfer to unseen record configurations.
- **Software correctness.** Cross-domain transfer varied from nine successful patches for seed 7601 SFT to zero for seed 7602 DPO. The latter exhausted the action budget on 22 software tasks and submitted without a passing revision-specific test on the other two. Training can degrade a previously demonstrated behavior even when the software domain receives no gradient updates.
- **Travel.** Seed 7601 SFT resolved eight cases, including all three offline-provider tasks, but only one of eight transient-failure tasks. Seed 7602 SFT resolved eleven, including two transient cases and zero offline cases. Seed 7601 SFT also had sixteen failures of the cash settlement check. These small subgroups illustrate the distinction between choosing a fallback and completing the correct transaction for the partner.

The episode records retain action indices and all verifier components. Representative full traces include the observation before each action and can be replayed without model weights. [Held-out scenario families](../experiments/release/task-families.json) · [Source-group outcomes](../experiments/release/source-groups.json) · [Travel conditions](../experiments/release/travel-conditions.json) · [SFT traces](../experiments/release/traces/sft.json)

## Ablations and resource use

Using half the distinct training scenarios at the same 64 optimizer steps reduced success from 28 to 15, a paired difference of −13.5 points [−24.0, −4.2]. The alternating scenario selection also removes one of two training sources per domain. This treatment changes both sample count and source diversity. It cannot isolate an effect of dataset size alone.

Replacing the composite terminal reward with binary success raised seed 7601 performance from 26 to 30. Four previously failed cases improved and zero regressed, giving +4.2 points [1.0, 8.3] on this task sample. The binary experiment had 16 zero-variance groups of 32, compared with six under the composite reward for the same seed. In these groups the policy gradient was zero. A sparse reward yielded fewer optimizer updates and a higher endpoint on one seed. More independent training runs and source groups would be needed to establish a general advantage.

![Measured training loss and sampled group reward by training seed](training-curves.png)

The eight runs processed 466,783 unpadded input tokens including DPO reference scoring and RL rescores. Summed training-arm elapsed time was 286.6 seconds on one 8 GB RTX 4060 Laptop GPU. Peak PyTorch allocation across the runs was 2,052,486,144 bytes. SFT used 64 updates of four sampled decisions, DPO used 36 updates of four verified pairs, and the RL experiments sampled 32 groups of four environments. These are unequal training budgets. Attribution to a particular optimization algorithm includes the effects of its data, number of updates and sampled actions. No cloud compute was purchased. Electricity, hardware amortization and an equivalent cloud price were unmeasured.

On the frozen suite, the original, prompted and seed 7601 SFT policies required respectively 5,503, 5,701 and 1,735 input tokens per successful task, including tokens from failed attempts. Their in-process inference times per verified success were 2.08, 1.81 and 0.64 seconds. These measurements depend on prompt lengths, action counts, hardware, and the probability of finishing. The loopback HTTP benchmark separately measures request latency, throughput, and full validation episodes. [Per-run costs and weights](../experiments/release/registry.json) · [Model deployment](../docs/deployment.md)

In the warmed HTTP service, base solved 4/32 validation tasks and SFT solved 5/32. Median request latency was 44.9 ms for base and 53.7 ms for SFT. Their p95 latencies were 84.0 and 75.3 ms, and sequential throughput was 19.5 and 18.1 actions per second. These 98 and 96 action requests came from the same 32 tasks with different model-selected paths. The service recorded each model's revision and remained ready after rejecting an over-budget input. [HTTP benchmark](../experiments/release/service-benchmark.json)

## Reproduction and evidence

The CPU release audit regenerates the frozen manifest, demonstrations and preference pairs. It checks adapter digests, SFT parentage, rollout groups and learning-curve consistency. It replays 960 held-out action sequences, 384 online training rollouts and 76 representative full traces. It then recomputes domain, task-family, source-group and travel-condition results, paired comparisons, and the published overlap and uniform-policy checks. Timing, memory and token totals are recorded measurements. Re-running model inference requires the pinned Qwen weights. Floating-point implementation differences can affect near-tied actions across hardware or library versions.

```bash
python -m verirl.learning.audit
python -m verirl.learning.study report
python experiments/plot.py
```

Install the figure dependencies with `python -m pip install ".[figures]"`. The model card gives the commands for an independent output directory and the training dependencies. [Pinned base checkpoint file digests](../experiments/base-checkpoint.json) · [Training and evaluation instructions](../docs/model-card.md)
