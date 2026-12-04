# Offline study explorer

The public explorer displays recorded trajectories from the frozen study. The same self-contained HTML works offline from a checkout with JavaScript enabled. Its provenance links resolve against the adjacent study files. [Public demo](https://thephysic.github.io/verifiable-ai-post-training/) · [Offline HTML](../reports/explorer.html) · [Research report](../reports/training.md)

Use the domain and task-family filters to select a held-out cohort. The benchmark table reports verified successes, denominators and Wilson 95% intervals for every registered model on that same cohort. Select a table row or the model dropdown to inspect a variant. Use the outcome filter to find individual successes or failures. This filter affects the episode list only, keeping the benchmark denominator visible. Each episode includes its source group, measured model inference time, token count, initial instruction, successive public tool responses, available actions, chosen actions, verifier components and violations.

The training panel shows optimizer steps for supervised and preference training. Each RL point represents a sampled rollout group, including groups where equal rewards led to a skipped update. The RL reward curve shows the observed group mean. Links identify the model registry, frozen benchmark manifest, per-model evaluation, run record and curve files. The interval estimates describe variation across the selected generated scenarios, which can share a generator family.

Regenerate the report from the project root after the entire evaluation has completed.

```bash
python -m verirl.explorer --study experiments/release --out reports/explorer.html
```

Generation uses the core package and Python standard library. It requires no model download or accelerator. Every recorded action sequence re-executes on its frozen task, recovering observations for all held-out episodes. Generation fails on an incomplete or mismatched manifest, model identity, task, termination reason or verifier verdict. It writes the measured latency and token counts from the original evaluation; replay itself performs no inference.

## GitHub Pages bundle

Create the same static bundle in a new directory from a checkout.

```sh
python -m pip install .
python experiments/build_demo.py --out dist/pages
python -m http.server 8000 --directory dist/pages
```

The build runs the release audit and packages the explorer, recorded test decisions, curves, and JSON provenance for the synthetic v1 study. Checkpoint paths in the registry refer to files in the research checkout. The Pages workflow uploads the constructed bundle after manual dispatch from `main`. [Build script](../experiments/build_demo.py) · [Deployment workflow](../.github/workflows/pages.yml)
