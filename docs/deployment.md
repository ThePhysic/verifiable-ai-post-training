# Deploying a registered action policy

The HTTP service keeps one model and its tokenizer warm in a supervised child process. Point `--study` at the release registry and choose a variant such as `base`, `prompted`, `sft`, `dpo`, or `rlvr`. Each response carries the variant and a SHA-256 version identifier computed from the pinned model revision, verified adapter file hashes, prompt and decoder configuration. The inference child reports the identity after it loads the policy. An operator can compare it with the registry using `verirl.learning.policy.release_version`.

## Start the service

Install the model dependencies in a Python 3.11+ environment. Supply the pinned Qwen base checkpoint in the Hugging Face cache or allow its initial download. The adapters and registry are relative to the study directory. The `auto` device selects CUDA where available and CPU otherwise. Use an explicit `--device cpu` or `--device cuda` to select a deployment environment.

```sh
python -m pip install -e '.[learning]'
verirl serve --policy sft --study experiments/release --device auto --port 8080 --timeout 120
```

On Linux with a systemd user manager, a sample unit starts the same loopback service on login and restarts it after process failure. Its default installation is a checkout at `~/verifiable-ai-post-training` with a virtual environment in `.venv` and a prepopulated default Hugging Face cache. Adjust the unit's working directory and executable when using another checkout or environment. [User service unit](../infrastructure/serving.service)

```sh
install -Dm644 infrastructure/serving.service ~/.config/systemd/user/verirl.service
systemctl --user daemon-reload
systemctl --user enable --now verirl.service
curl --fail http://127.0.0.1:8080/ready
```

## Request contract and operational data

Send only an instruction, public task context, and available action labels to `POST /action`. The response includes the zero-based action index, measured input token count, and loaded policy identity. A client executes the chosen action in the environment and passes its new observation on the next request. The environment's private verifier determines verified success. The service returns 400 for invalid or over-budget input, 429 while another call owns the model, 504 when model execution exceeds the timeout, and 503 on worker failure. A subsequent request can reload a failed worker.

```sh
curl --fail -H 'Content-Type: application/json' http://127.0.0.1:8080/action \
  -d '{"instruction":"Read the booking rule.","context":"Simulated reservation.","actions":["Inspect policy","Finish"]}'
```

`GET /health` indicates HTTP process availability, `GET /ready` indicates model-worker availability, and `GET /metrics` returns process-lifetime counters, timing, and the active model version. Access logging is suppressed and the service stores aggregate counters in memory. Run release scenarios with synthetic identifiers. Before accepting operational records, the calling application must remove sensitive content and construct authorized partner-specific observations. The checks on observation schema, size, and permitted actions do not perform free-text identity redaction. Keep partner applications and their data under separate access control. For consequential requests, the calling workflow owns escalation and human review.

The released endpoint binds to the loopback interface. It has a single inference slot, a 2,048-token model context limit, 26 candidate actions at most, a 256 KiB request body ceiling, and an operator-configured execution timeout. Deploy multiple processes or hosts only after measuring the resulting resource use. For this research release the measured unit of work is one constrained action. A multi-step task consumes a separate prompt forward pass at each step.

Readiness requires a live worker and its completed model-loading handshake. During a reload, clients can check readiness again before sending observations. The `requests` counter covers calls admitted to the model slot. Its `errors` counter includes over-budget inputs and worker failures. `busy_requests` counts calls rejected while the slot was occupied, and `invalid_observations` counts decoded requests rejected by schema validation. Body decoding and transport failures occur before admission. The collection client expects a nonempty model name and revision on every action response and stops if that identity changes.

## Reproduce the HTTP benchmark

```sh
python -m verirl.learning.service_benchmark --study experiments/release --device cuda
```

The benchmark launches each real variant on an ephemeral loopback port, verifies its identity and readiness, checks rejection of an oversized prompt, and performs one warm-up request. It then executes the same 32 frozen validation scenarios in sequence under each policy. Latency uses client-side wall time per HTTP action request. Throughput includes environment transitions. Startup, warm-up, and the expected rejection are excluded from the timed window. The report includes counts by domain, token totals, and measured wall seconds per verified success. Multiplying seconds per success by the operator's effective compute price per second gives a marginal serving estimate at this utilization. Charging for startup, idle capacity, storage, and deployment overhead requires additional inputs. [Machine-readable measurements](../experiments/release/service-benchmark.json)
