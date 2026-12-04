"""Measure reference execution, queue scaling and recovery on this host."""

import argparse
import multiprocessing
import platform
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verirl.core import DOMAINS, make_episode, replay, run_episode, scenarios
from verirl.data import write_json
from verirl.jobs import Queue, drain


def abandon(path, sender):
    sender.send(Queue(path).claim("cpu", 1))
    sender.close()
    time.sleep(30)


def recovery(path, spec):
    queue = Queue(path)
    job = queue.submit(spec)
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    process = ctx.Process(target=abandon, args=(path, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(20):
            raise RuntimeError("worker failed to claim")
        first = receiver.recv()
    finally:
        process.kill()
        process.join()
        process.close()
        receiver.close()
    start = time.perf_counter()
    time.sleep(1.05)
    if drain(queue) != 1:
        raise RuntimeError("lost attempt did not get reclaimed")
    record = queue.status(job)
    stale = queue.finish(job, first["lease"], None, "late result")
    if stale or record["tries"] != 2 or not replay(record["result"]):
        raise RuntimeError("recovery validation failed")
    return {
        "tries": record["tries"],
        "state": record["state"],
        "late_result_accepted": stale,
        "worker_killed_after_claim": True,
        "recovery_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/infrastructure.json"))
    args = parser.parse_args()
    rows = scenarios("validation", 4, seed=5000)
    init = {}
    for domain in DOMAINS:
        group = [s for s in rows if s["domain"] == domain]
        times = []
        for spec in group * 16:
            start = time.perf_counter()
            make_episode(spec)
            times.append(time.perf_counter() - start)
        init[domain] = {
            "n": len(times),
            "median_ms": statistics.median(times) * 1000,
            "p95_ms": sorted(times)[int(0.95 * (len(times) - 1))] * 1000,
        }
    scaling = []
    with tempfile.TemporaryDirectory() as tmp:
        for workers in (1, 4):
            queue = Queue(Path(tmp) / f"{workers}.sqlite")
            ids = [queue.submit(row) for row in rows]
            start = time.perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                attempts = sum(pool.map(lambda _: drain(queue), range(workers)))
            elapsed = time.perf_counter() - start
            traces = [queue.status(job)["result"] for job in ids]
            if attempts != len(rows) or not all(
                t and replay(t) and t["outcome"]["success"] for t in traces
            ):
                raise RuntimeError("unexpected queue result")
            scaling.append(
                {
                    "workers": workers,
                    "attempts": attempts,
                    "seconds": elapsed,
                    "tasks_per_second": len(rows) / elapsed,
                }
            )
        failure = recovery(Path(tmp) / "recovery.sqlite", rows[0])
    write_json(
        args.out,
        {
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "reference_policy": True,
            "task_count": len(rows),
            "initialization": init,
            "queue": scaling,
            "failure_injection": failure,
            "example": run_episode(rows[-1]),
        },
    )


if __name__ == "__main__":
    main()
