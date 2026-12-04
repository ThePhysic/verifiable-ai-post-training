# Qwen action-policy adapters

[Project overview](../README.md) · [Results and limitations](../reports/training.md) · [Dataset card](dataset-card.md) · [Deployment](deployment.md)

The adapters select an environment tool from a bounded menu. Each decision is one output token from Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The policy applies the model's chat template, computes the next-token logits for the letters assigned to available actions, then samples during reinforcement learning or takes the largest logit during evaluation. Illegal action tokens have zero probability. The interface measures action selection on public state, including error recovery. It does not evaluate unrestricted code generation, natural-language explanations or tool argument synthesis.

### Model and data

The original language model weights come from Qwen under Apache-2.0. The registry pins the upstream revision. Only the project's rank-4 LoRA updates to attention query/value projections are distributed here. Each checkpoint has 270,336 trainable parameters. The study uses bfloat16 base weights on CUDA with floating-point adapter updates. On CPU, inference uses float32 and may make different choices on close logits. The 2,048-token limit covers each complete rendered observation. The model receives current public task state on each turn. It receives no private reasoning, reference action, verifier state or hidden expected results as prompt inputs.

The demonstrator produces labels for SFT from 72 synthetic training scenarios across three domains. DPO compares an action chosen by a verified demonstration to a divergent action from the same state. The experiment executes both branches and uses the reference policy for the remainder of the counterfactual. Only pairs with strictly lower terminal reward on the rejected branch are retained. Online RL starts with the corresponding seed's SFT weights. Four sampled multi-turn executions share one task. The update weights each action's log probability by its group's standardized terminal reward and skips groups with identical returns. This is an on-policy group-relative REINFORCE update with one gradient update per informative group. No learned critic or clipped multi-epoch objective is used.

### Loading a checkpoint

Install the optional model dependencies and run from a checkout. The first use downloads the pinned Hugging Face snapshot, unless it is already in the local cache.

```python
from verirl.core import run_episode, scenario
from verirl.learning.policy import load_policy

policy = load_policy("sft", "experiments/release")
trace = run_episode(scenario("travel", "validation", 17), policy)
print(trace["outcome"])
```

The register includes `base`, `prompted`, `sft`, `dpo`, `rlvr`, `sft-half`, `rlvr-binary`, and the three main adapters with a `-7602` suffix for the second seed. The unqualified trained names identify seed 7601, selected in advance. All trained variants use the same prompt as `prompted`. All variants use identical tool menus and greedy evaluation. The registry contains each adapter's byte hashes and paths to its run and evaluation. Run records identify the data manifest, system, elapsed time, trainable parameters and training token consumption. The runtime checks the adapter files before loading.

### Reproduce the study

Use the pinned packages in `experiments/requirements.txt` on a PyTorch-compatible device. The measured runs used Python 3.12 with PyTorch 2.6.0+cu124, Transformers 4.51.3 and PEFT 0.15.2. Prefer a separate output directory for a new run. The shipped artifacts can be inspected offline using Python's standard library.

```bash
python -m verirl.learning.study freeze --study reproduced
python -m verirl.learning.study prepare --study reproduced
python -m verirl.learning.study train --study reproduced --device cuda
python -m verirl.learning.study evaluate --study reproduced --device cuda
python -m verirl.learning.study report --study reproduced
python -m verirl.learning.overlap --study reproduced
python -m verirl.learning.uniform --study reproduced
python -m verirl.learning.audit --study reproduced
python -m verirl.learning.service_benchmark --study reproduced --device cuda
```

The training command resumes between completed arms. The evaluation command resumes between completed variants. A partially completed arm or variant starts again. Both study arms sharing a seed start DPO and RLVR from the same SFT adapter. Synthetic generator groups separate market conditions, industrial sites, software source contracts and travel policies across train, validation and test. Frozen validation scenarios are also used for end-to-end serving measurements. Test outcomes do not select checkpoints, prompts, or hyperparameters.

### Intended use and limitations

Use the adapters to study choices, constraint violations, and execution cost inside these simulations. Benchmark scope is limited to a small set of synthetic workflow templates and a finite action set. A model can learn the wording and structure of those templates. The holdout measures transfer across the source groups defined in this release. The software domain was held out of training entirely for this study. Serving examples run on loopback with simulated state. Human review and separate validation would be needed for decisions affecting real people, funds or physical operations.

[Original model card and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
