# Executable quantitative, industrial and travel tasks

The shared study trains a model to select a tool and its arguments from a shuffled menu at each turn. The chosen action executes against the current state. The next observation exposes the simulated tool response. A verifier checks the resulting state, audit evidence and constraints. Each episode permits at most eight selections. The experiments measure bounded tool selection, calculation, interpretation and recovery. Free-form code synthesis and open-ended scientific discovery require separate experiments.

All source records, price histories, partners, customer requests, provider calls and financial settlements in these modules are synthetic. The source generators use the Python standard library and require no credentials. Group assignments depend on the domain and split. Random menus and source records derive from explicit seeds. Task templates are shared across splits. Held-out results therefore measure transfer to previously unseen settings within these task families.

## Quantitative research

An episode starts with 241 synthetic close-to-close returns in basis points from an autoregressive process with random persistence and venue-dependent volatility. The research request specifies a contrarian position based on the last close or the sum of three previous closes. The agent chooses a lag, executes a backtest and records the finding. It can reselect a feature or revise its design before submitting. Invalid candidate methods include using a contemporaneous outcome as a feature, pooled calibration, and omitting fees.

The benchmark evaluates periods 61–120, 121–180 and 181–240 using zero-based indexing. At each fold start the simulator sets the threshold to the median absolute signal from the preceding history. An absolute signal above that threshold opens a unit position opposite the signal. Each fold starts and ends flat. The model pays a fee for each unit of turnover, including a reversal and final liquidation. The analysis reports mean net basis points per period, three fold means, and an approximate 95% interval using a Bartlett HAC variance estimate with lag four. A positive, negative or inconclusive finding can each earn full credit. The synthetic generator and small number of folds limit statistical interpretation.

Training markets A and B use volatility scales 9 and 17. Validation market C uses 14. Test markets D and E use 22 and 11. Venue fees vary between one and three basis points. An engineer can obtain the input data with `quant.market(split, seed)` and run the numerical kernel independently with `quant.backtest`.

### Submitting a research program

In addition to the model's finite-action benchmark, the research interface accepts a user-authored mathematical expression, position direction, calibration/evaluation schedule, cost assumption, and HAC lag in JSON. A leaf reads a lagged return from one to sixteen periods back. Operators combine child signals by sum, mean or difference. Only this grammar is executable. The example program sums three lagged returns and tests reversal in the assigned market.

```bash
python -m verirl.domains.research run --split train --seed 2 --program docs/domains-three-close.json --report three-close-result.json
python -m verirl.domains.research audit --split train --seed 2 --program docs/domains-three-close.json --report three-close-result.json
```

The result contains the market and program hashes, each learned threshold, every out-of-sample position, fold means, uncertainty limits and conclusion. The audit independently computes the stipulated research outcome using the environment's numerical kernel, replays the submission to bind its full evidence to its program and checks the declared protocol. A user may run an alternative hypothesis or fee schedule and inspect the result. Acceptance by the benchmark requires the assigned point-in-time signal, the three prespecified folds, the venue fee, net performance and the requested uncertainty estimator. Parameterization supports reproducible alternative designs while keeping the evaluation criterion fixed. Exit codes are 0 for success, 1 for a rejected submission and 2 for an execution/input error.

The research audit compares dataset and program hashes, fold indices, positions and sample counts exactly. For replayed floating-point statistics and thresholds it allows a relative and absolute tolerance of `1e-12` to accommodate rounding differences between supported Python runtimes on the same dataset.

## Industrial operations

`industrial.source_records(split, seed)` emits a source bundle containing opening inventory, signed scanner movements and transaction IDs, a physical count, and an inspection sheet with sample size, defect count and signoff. `industrial.compile_batch` projects only the required typed columns into immutable fields. Conflicting transaction repeats and impossible counts invalidate the bundle. Unselected fields such as operator names never enter observations. Repeated identical scans are counted once.

```python
from pathlib import Path
from verirl.core import replay, run_episode, scenario
from verirl.data import manifest, read_manifest, write_json
from verirl.domains.industrial import record_scenario

records = {
    "opening": 20,
    "moves": [{"scan": 8, "units": 5}, {"scan": 8, "units": 5}],
    "counted": 26, "sample": 50, "defects": 2, "signed": True,
}
spec = record_scenario(scenario("industrial", "train", 2), records)
path = Path("record-cases.json")
write_json(path, manifest([spec]))
trace = run_episode(read_manifest(path)[0])
assert trace["outcome"]["success"] and replay(trace)
print(trace["scenario"]["source"]["sha256"])
```

The stock-reconciliation task compiles these source records into an operational decision. The initial physical inventory is 26, the deduplicated ledger balance is 25, and West permits an adjustment of one unit. With the same inspection records the quality-disposition task requires a signed sheet, compares defects per thousand against its SOP, and records a release, hold or signature request. An agent must select the primary evidence, enter a source-backed value and choose the correct workflow state. It may revisit its evidence before filing. Grouped splits withhold plant SOPs and combinations of count tolerances, defect limits and repeat-scan behavior. The example accepts schema-compliant records for local simulation. Production data ingestion and free-text redaction would need domain-specific review.

The stored scenario includes the sanitized numeric and Boolean source fields, the `batch-v1` schema, and a SHA-256 fingerprint of the canonical record. The fingerprint also forms part of the task ID. Canonicalization sorts movement rows and retains repeated scans. Reordering rows or changing a discarded operator field preserves source identity. Changing a recorded quantity creates a distinct source. Manifest validation checks the source descriptor when loading it. The manifest and trace retain the operational quantities on the research host; the model receives only each public observation. The study's released scenarios use their original seeded generators.

## Travel intelligence

For custom records, a cancellation fee can consume the entire refundable fare. Taxes remain refundable under this simulation's rules. The refund menu lists each distinct settlement once. The simulator snapshots flight inventory when constructing the request and requires a unique provider identifier for every flight.

Refund and disruption workflows operate on an isolated booking, integer-cent payment settlement, seat inventory snapshot, and explicit partner configuration. Refunds depend on departure time, partner cutoff, cancellation fee and elite status. Disruption servicing chooses the lowest surcharge that meets capacity, deadline and partner cost limits. Arrival and flight number resolve price ties. Servicing an unavailable provider requires appropriate escalation. A transient lookup failure permits a retry.

The same synthetic request for a 10,000-cent fare and 2,000 cents in taxes, departing in 30 hours with elite status, refunds 12,000 cents under Juniper and 2,000 cents under Birch. The integrity casebook executes both outcomes and also tries the other partner's settlement. Separate cases book at the arrival boundary, overrun the deadline, consume a sold-out seat, and escalate prematurely. The verifier reconstructs the eligible outcome from the immutable request and partner policy and checks the resulting reservation, cash settlement, selected itinerary and all remaining seat counts.

The training split contains Juniper and Birch, validation uses Alder, and test uses Cedar and Aspen. Each has a distinct policy configuration. The Python interface permits paired-policy evaluation with `travel.Travel(spec, partner, request)`. Provider responses, money movements and inventory are simulated. The generator produces no identifying passenger fields. Each episode owns fresh inventory and settlement state.

## Verifier integrity

Reproduce the fixed, manually labeled casebook from the installed package.

```bash
python -m verirl.domains.integrity
```

The casebook selects actions explicitly without invoking an oracle policy. Each valid and invalid expectation is encoded independently of the verifier's decision. Its measured counts are below.

| Domain | Valid cases | Invalid cases | False accepts | False rejects |
|---|---:|---:|---:|---:|
| Quantitative research | 2 | 5 | 0 | 0 |
| Industrial operations | 6 | 3 | 0 | 0 |
| Travel | 6 | 5 | 0 | 0 |

These 27 targeted probes cover known failure modes. They do not estimate field error rates. Separate numerical tests check a known turnover charge, invariance of past-fold results under a future-period perturbation, malformed programs and tampered evidence. Additional tests check deterministic replay in each split, data minimization and source validation. [Full casebook outcomes](domains-casebook.json)

## Portfolio source assessment

| Existing project and inspected revision | Implementation inspected | Decision |
|---|---|---|
| high-performance-trading-simulator, `82fce428153fa0f1c4560dd40a1818d4c19f63ff` | `include/hpts/engine.hpp` models account state, maker/taker trade events, integer prices and ordered snapshots. | Adopt explicit turnover accounting and deterministic replay. This benchmark needs statistical return series and walk-forward analysis, so it ships a small independent numerical kernel. |
| visual-inspection-platform, `6e2c4c66243da6cc0a6cd6eb628d9dd086741ad0` | `packages/backend/src/acceptance.ts` fingerprints requests, detects conflicting idempotency keys and validates model references with MongoDB and TypeScript contracts. | Adapt the identity-plus-content consistency rule for scanner records. The batch compiler handles unit counts and signed sheets and has no dependency on the image pipeline or its database. |
| callflow-rl-environments, `4a0ff14d4d7e22b906d7164fe239ab48d475c2e0` | `src/callflow_rl/verifiers/state.py` checks final bookings, slot capacity and immutable definitions against the original scenario. `artifacts/experiments/RESULTS.md` records shaped PPO held-out successes of 50/200, 0/200 and 0/200 across three seeds. | Adapt the independent final-state check to separate partner policies, settlement and inventory. Retain the earlier instability as research context. Those numeric-action PPO experiments used different tasks and policies and do not serve as a directly comparable language-model baseline. |
