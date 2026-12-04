"""Measure fresh Linux process isolation and local reset + reference replay."""

import argparse
import json
import math
import platform
import statistics
import subprocess
import time
import uuid
from pathlib import Path

from verirl.domains.software import build
from verirl.fixtures.audit import IMAGE, container_command, write_json

PROBE = """
import json,os,pathlib
status=dict(line.split(':',1) for line in pathlib.Path('/proc/self/status').read_text().splitlines())
point=pathlib.Path('/work/marker')
fresh=not point.exists()
point.write_text('new')
root_readonly=bool(os.statvfs('/').f_flag & os.ST_RDONLY)
cg=pathlib.Path('/sys/fs/cgroup')
print(json.dumps(dict(uid=os.getuid(),caps=int(status['CapEff'],16),
                      no_new_privileges=int(status['NoNewPrivs']),
                      seccomp=int(status['Seccomp']),interfaces=sorted(os.listdir('/sys/class/net')),
                      fresh=fresh,root_readonly=root_readonly,pids=(cg/'pids.max').read_text().strip(),
                      memory=(cg/'memory.max').read_text().strip(),cpu=(cg/'cpu.max').read_text().strip())))
"""


def quantiles(values):
    return {
        "n": len(values),
        "unit": "seconds",
        "median": statistics.median(values),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    durations = []
    constrained = None
    for _ in range(8):
        name = "verirl-profile-" + uuid.uuid4().hex
        start = time.perf_counter()
        try:
            raw = subprocess.check_output(container_command(name, PROBE), timeout=30, text=True)
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["docker", "rm", "-f", name], check=False, capture_output=True, timeout=20
            )
            raise
        durations.append(time.perf_counter() - start)
        constrained = json.loads(raw)
        quota, period = map(int, constrained["cpu"].split())
        if not (
            constrained["uid"] == 65534
            and constrained["caps"] == 0
            and constrained["no_new_privileges"] == 1
            and constrained["seccomp"] == 2
            and constrained["interfaces"] == ["lo"]
            and constrained["fresh"]
            and constrained["root_readonly"]
            and int(constrained["pids"]) == 48
            and int(constrained["memory"]) == 384 * 1024**2
            and quota == period
        ):
            raise RuntimeError(f"Unexpected execution profile: {constrained}")
    resets, replays = [], []
    for seed in range(600):
        split = ("train", "validation", "test")[(seed // 6) % 3]
        start = time.perf_counter()
        episode = build({"seed": seed, "split": split})
        resets.append(time.perf_counter() - start)
        while not episode.done:
            episode.observe()
            episode.step(episode.reference())
        if not episode.verify()["success"]:
            raise RuntimeError("Unexpected replay result")
        replays.append(time.perf_counter() - start)
    write_json(
        args.report,
        {
            "image": IMAGE,
            "python": platform.python_version(),
            "host": platform.system(),
            "observed_container_profile": constrained,
            "fresh_container_and_probe": quantiles(durations),
            "cached_episode_initialization": quantiles(resets),
            "cached_reference_replay": quantiles(replays),
        },
    )


if __name__ == "__main__":
    main()
