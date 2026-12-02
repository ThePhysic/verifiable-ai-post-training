# Platform architecture and operation

```mermaid
flowchart LR
  S[Versioned source records] --> E[Domain episode]
  E --> O[Public state and tool menu]
  O --> M[Language model or reference policy]
  M -->|action index| E
  E --> V[Independent outcome checks]
  V --> T[Recorded trajectories]
  T --> D[Curated demonstrations and preferences]
  D --> L[LoRA training]
  E -->|online group rollouts| L
  L --> R[Model registry]
  R --> H[Inference service]
  H -->|same public interface| O
  R --> B[Frozen evaluation and reports]
```

## Environment interface

`scenario(domain, split, seed)` resolves the task ID, generator version, task family and source group. `make_episode(spec)` checks the metadata and instantiates fresh state. `episode.observe()` exposes the instruction, current context and a finite ordered list of action descriptions. Selecting an index invokes that tool with the displayed parameters. Subsequent observations contain the tool's effect. The study uses stateful, constrained action selection. The separate quantitative research-program interface accepts explicit feature and fold specifications.

`run_episode(spec, policy)` copies the public observation for each decision. It records every observation and selected index, the termination reason, elapsed time, and the final verifier components. A malformed action fails the task. A crashing evaluator or unavailable model raises an infrastructure error for the job layer. The reference policy has privileged access and is used for demonstrations and validation. Untrusted policies run behind a public observation interface. Importing arbitrary Python callbacks into the verifier process gives those callbacks host privileges.

Develop an environment in its own module. Provide `group(split, seed)`, `family(split, seed)`, and `build(spec)`. The returned object implements `observe()`, `step(index)`, `reference()`, `verify()` and a `done` flag. Design content-dependent options, keep answers on the verifier side, put a finite bound on turns and validate completed state independently. Register a trusted module at process startup with `verirl.core.register` or distribute an entry point so new CLI and worker processes discover it.

New trajectories record their action limit, soft execution deadline and measured execution duration through the final tool call. Replay checks the recorded cutoff against those limits. Original release trajectories predate these fields. Their public decisions and verifier outcomes can be replayed; their original wall-clock deadlines cannot be independently reconstructed.

```toml
[project.entry-points."verirl.domains"]
warehouse = "warehouse_sim.tasks"
```

A new generator version needs its own reproducible source revision and freshly frozen manifest. Retain the old revision to replay earlier results. The bundled v1 study is pinned in Git.

## Data collection and evaluation

Run the examples from the repository root after installing the package. The reference workflows and telemetry tools require only the Python standard library.

```sh
verirl manifest cases.json --domains travel industrial --split validation --count 4
verirl evaluate cases.json --policy reference --out validation.json
verirl run travel --split validation --seed 7 --out example.json
verirl replay example.json
verirl curate training.json --domains quant travel --count 8
```

To collect trajectories from a supplied industrial record, run `verirl import-record industrial batch.json tasks.json --split train --seed 2`. The compiler retains only the allowed record fields and binds the source digest to the task ID. The resulting manifest can be evaluated or queued on another worker without access to the original file. A combined manifest rejects identical source records assigned to different splits. [Industrial input example](domains.md)

To collect demonstrations from a registered model or permitted teacher, prepare a **train** manifest and pass a registered policy name or a compatible inference endpoint to `evaluate --policy`. The HTTP adapter sends the three public observation fields to the specified server's `/action` endpoint. It expects an action index and served model identity. Record the teacher revision, terms and collection conditions before using its data. Pass saved evaluation files to `verirl curate training.json --from-evaluations teacher.json reference.json`. Curation replays trajectories, filters for successful demonstrations, deduplicates training examples and scores divergent choices under the same reference continuation before accepting a preference. The released study uses generated reference demonstrations; teacher collection is an additional API path.

Curated rows contain only public training fields. The accompanying `provenance.row_sources` map links each canonical row digest to source trajectory IDs. `provenance.trajectories` resolves each ID to the source scenario and recorded policy identity. Legacy standalone traces may lack policy metadata. Evaluation exports retain the collection policy alongside their traces.

## Parallel execution

```sh
verirl submit cases.json --db research.sqlite --experiment validation-v1
verirl worker --db research.sqlite --lane cpu
verirl status JOB_ID --db research.sqlite
```

Run multiple worker processes for concurrent tasks. Submission prints stable IDs derived from the scenario, experiment, policy, lane and retry limit. A transaction grants each running attempt a time-limited lease. Only its current holder can commit a result. Stable IDs deduplicate resubmission. Another worker reclaims expired work and execution errors use a bounded retry budget. Cancellation fences later writes; an active subprocess can continue until its execution timeout. Jobs and results survive restarts. Use a new experiment ID for changed configurations, model weights or source revisions.

For separate hosts, keep the SQLite file on the coordinator host. Set a shared high-entropy `VERIRL_WORKER_TOKEN` in each process environment. Run `verirl coordinator --db research.sqlite --port 8090`, forward its loopback port through an authenticated tunnel, and run `verirl worker --coordinator http://localhost:8090 --lane cpu --poll 2` at the worker. Workers must have matching trusted source and artifact versions. GPU jobs can be sent to a separate lane. The poll interval keeps a worker available for new jobs and expired leases. Omitting it drains available jobs once. A soft policy deadline bounds in-process research episodes. The queue additionally uses a hard subprocess timeout. The Linux fixture verifier independently enforces its container limits. Only the bounded, project-authored source catalog is accepted by that verifier.

## Benchmarks

`python benchmarks/execution.py --out locally-measured.json` starts a new temporary queue and times sixteen verified reference tasks at one and four concurrent workers. It also kills a worker immediately after a claim, recovers the job from its expired lease and checks that a late result cannot overwrite it. The Windows release run measured 3.84 and 13.35 completed tasks per second. Recovery took 1.31 seconds including the configured lease wait. This short local run includes process startup, coordinator replay and cached software scoring. Fresh Linux compilation and model inference have their own measurements. [Execution measurements](../reports/infrastructure.json) · [Linux fixture measurements](software-correctness.md)

Monitor model readiness, error counts, inference time and model version through the service endpoints. The caller owns task completion, which requires the environment verifier after the final action. Failure counts in the durable queue distinguish execution errors from valid low-scoring model results.

