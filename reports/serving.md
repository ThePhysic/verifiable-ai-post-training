# Serving cost and task reliability

The baseline completed four of 32 validation tasks and the supervised adapter completed five on the same scenarios. Median request latency was 44.9 ms for the baseline and 53.7 ms for SFT. Both deployments used Qwen2.5-0.5B-Instruct on one NVIDIA GeForce RTX 4060 Laptop GPU with PyTorch 2.6.0+cu124. Each model had a dedicated warm worker and processed one request at a time. [Complete benchmark records](../experiments/release/service-benchmark.json)

| Measured quantity | Base | SFT |
|---|---:|---:|
| Successful tasks / total | 4 / 32 | 5 / 32 |
| Timed action requests | 98 | 96 |
| Median / P95 action latency | 44.9 / 84.0 ms | 53.7 / 75.3 ms |
| Sequential action requests per second | 19.47 | 18.12 |
| Input tokens | 12,019 | 14,596 |
| Input tokens per verified success | 3,005 | 2,919 |
| Warm wall seconds per verified success | 1.259 | 1.060 |
| Cold worker startup | 17.56 s | 15.75 s |
| Peak CUDA tensor allocation | 964.6 MiB | 966.5 MiB |

Eight cases represented each of the four domains. The baseline solved two industrial and two travel cases. SFT solved two quantitative, one software, and two travel cases. With eight cases per domain, one changed outcome moves a domain's success rate by 12.5 percentage points. The baseline used the basic prompt and SFT used the guided prompt in its release configuration. The prompted-baseline comparisons in the frozen study address the effect of training under a matched prompt.

Each successful call selects one action label from the environment's menu. Longer guidance and the sequence of observations changed the input-token workload. Both models rejected a request with a 4,096-word context with HTTP 400, remained ready, then served a warm-up request and all measured action requests. Model-version fingerprints reconstructed from the registry matched each response. Server metrics include these two preflight requests. Client latency, token, and quality statistics start after warm-up.

Seconds per success divides the full serial evaluation window by the number of verified successes, including time spent on unsuccessful tasks. At a hypothetical compute rate of one currency unit per GPU-hour, these measurements correspond to 0.000350 and 0.000294 units per success during the warm window. The project incurred no metered cloud charge for this local run. The estimate omits electricity, idle time, startup and operations, and the sample is too small to establish a stable economic advantage. [Deployment and reproduction](../docs/deployment.md)
