"""Measure the released HTTP endpoint on complete validation episodes."""

import argparse
import json
import math
import platform
import statistics
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from verirl.core import make_episode, run_episode
from verirl.serving import Engine, handler

from .policy import release_version
from .study import digest, read, write


def request_action(base, name, version, durations, token_counts, obs):
    t = time.perf_counter()
    req = Request(base + "/action", json.dumps(obs).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as res:
        answer = json.load(res)
    if answer["model"] != name or answer["model_version"] != version:
        raise ValueError("Unexpected serving identity")
    durations.append(time.perf_counter() - t)
    token_counts.append(answer["input_tokens"])
    return answer["action"]


def check_ready(base, version):
    with urlopen(base + "/ready", timeout=5) as res:
        state = json.load(res)
    if not state["ready"] or state["model_version"] != version:
        raise RuntimeError("Service did not become ready")


def benchmark(root, device):
    import torch

    registry = read(root / "registry.json")
    manifest = read(root / "manifest.json")
    if digest(manifest) != registry["manifest_sha256"]:
        raise ValueError("Study manifest differs from the registered release")
    cases = manifest["splits"]["validation"]
    use_cuda = device.startswith("cuda") or (device == "auto" and torch.cuda.is_available())
    hardware = (
        torch.cuda.get_device_name(device if device != "auto" else None)
        if use_cuda
        else platform.machine()
    )
    results = {}
    for name in ("base", "sft"):
        version = release_version(registry, name)
        engine = Engine(name, str(root), device, 120)
        start = time.perf_counter()
        try:
            engine.start()
            startup = time.perf_counter() - start
            with ThreadingHTTPServer(("127.0.0.1", 0), handler(engine)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}"
                durations = []
                token_counts = []
                action = partial(request_action, base, name, version, durations, token_counts)

                try:
                    check_ready(base, version)
                    oversized = {
                        "instruction": "choose",
                        "context": " record" * 4096,
                        "actions": ["read"],
                    }
                    try:
                        action(oversized)
                    except HTTPError as exc:
                        if exc.code != 400:
                            raise
                        exc.close()
                    else:
                        raise RuntimeError("Over-budget model input was accepted")
                    check_ready(base, version)
                    action(make_episode(cases[0]).observe())
                    durations.clear()
                    token_counts.clear()
                    start = time.perf_counter()
                    outcomes = [run_episode(s, action)["outcome"]["success"] for s in cases]
                    elapsed = time.perf_counter() - start
                    with urlopen(base + "/metrics", timeout=5) as res:
                        metrics = json.load(res)
                    if (
                        metrics["model_version"] != version
                        or metrics["requests"] != len(durations) + 2
                    ):
                        raise RuntimeError("Service counters disagree with the client")
                finally:
                    server.shutdown()
                    thread.join()
            k = sum(outcomes)
            latencies = sorted(durations)
            results[name] = {
                "n_episodes": len(cases),
                "successes": k,
                "n_requests": len(durations),
                "validation_manifest_sha256": digest(cases),
                "model_version": version,
                "input_tokens": sum(token_counts),
                "selected_action_labels": len(durations),
                "input_tokens_per_success": sum(token_counts) / k if k else None,
                "oversized_input_http_status": 400,
                "domain_successes": {
                    d: {
                        "n": sum(s["domain"] == d for s in cases),
                        "successes": sum(
                            ok for s, ok in zip(cases, outcomes, strict=True) if s["domain"] == d
                        ),
                    }
                    for d in sorted({s["domain"] for s in cases})
                },
                "latency_median_s": statistics.median(durations),
                "latency_p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1],
                "sequential_requests_per_second": len(durations) / elapsed,
                "elapsed_s": elapsed,
                "startup_s": startup,
                "seconds_per_success": elapsed / k if k else None,
                "device": device,
                "hardware": hardware,
                "torch": torch.__version__,
                "python": platform.python_version(),
                "base_revision": registry["revision"],
                "adapter_sha256": registry["variants"][name]
                .get("files", {})
                .get("adapter_model.safetensors"),
                "metrics_including_warmup_and_rejection": metrics,
            }
        finally:
            engine.close()
    write(root / "service-benchmark.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("experiments/release"))
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    benchmark(args.study, args.device)
