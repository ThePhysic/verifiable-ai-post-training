# Offline study explorer

Open [the study explorer](../reports/explorer.html) in a browser with JavaScript enabled. It works from a local checkout with the network disconnected. The HTML embeds the selected study's data and uses local browser controls and canvas plots. Provenance links open the adjacent release files in the checkout.

Use the domain and task-family filters to select a held-out cohort. The benchmark table reports verified successes, denominators and Wilson 95% intervals for every registered model on that same cohort. Select a table row or the model dropdown to inspect a variant. Use the outcome filter to find individual successes or failures. This filter affects the episode list only, keeping the benchmark denominator visible. Each episode includes its source group, measured model inference time, token count, initial instruction, successive public tool responses, available actions, chosen actions, verifier components and violations.

The training panel plots each recorded optimizer step from the selected run and exposes the underlying numeric table. The RL curves show observed group-mean episode reward. The model registry, frozen benchmark manifest, per-model evaluation, run record and curve files are linked within the interface. The interval estimates describe variation across the selected generated scenarios; scenarios can share a generator family.

Regenerate the report from the project root after the entire evaluation has completed.

```bash
python -m verirl.explorer --study experiments/release --out reports/explorer.html
```

Generation uses the core package and Python standard library. It requires no model download or accelerator. Every recorded action sequence re-executes on its frozen task, recovering observations for all held-out episodes. Generation fails on an incomplete or mismatched manifest, model identity, task, termination reason or verifier verdict. It writes the measured latency and token counts from the original evaluation; replay itself performs no inference.
