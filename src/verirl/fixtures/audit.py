"""Re-execute the owned finite patch catalog in constrained Linux containers."""

import argparse
import base64
import json
import os
import statistics
import subprocess
import tempfile
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

from .catalog import CASES, CONTRACTS, LANGUAGES, digest, oracle, source

IMAGE = "python@sha256:5f0cc9bc924d72614831d2b1575de5d7c4114609a0d42ca60dfc2f0abca10dd6"
CACHE = Path(__file__).with_name("observations.json")
DRIVER = """
import json,pathlib,subprocess,sys
job=json.load(sys.stdin)
lang=job['language']
filename={'c':'unit.c','cpp':'unit.cpp','python':'unit.py'}[lang]
pathlib.Path(filename).write_text(job['source'])
if lang=='python':
    subprocess.run([sys.executable,'-I','-m','py_compile',filename],check=True,timeout=8)
    run=[sys.executable,'-I',filename]
else:
    cc,std=('gcc','c17') if lang=='c' else ('g++','c++17')
    subprocess.run([cc,'-std='+std,'-O1','-Wall','-Wextra','-Werror','-fanalyzer',
                    '-fno-omit-frame-pointer','-fsanitize=address,undefined',
                    '-fno-sanitize-recover=all','-no-pie',filename,'-o','unit'],
                   check=True,timeout=12)
    run=['./unit']
subprocess.run(run,input=job['cases'].encode(),check=True,timeout=5)
"""


@cache
def evidence_key(contract, language, index):
    return digest(
        [
            2,
            contract,
            language,
            source(contract, language, index),
            IMAGE,
            DRIVER,
            CASES,
            oracle(contract),
        ]
    )


def lookup(table, contract, language, index):
    """Read only evidence bound to this exact harness, corpus, source and oracle."""
    key = evidence_key(contract, language, index)
    row = table.get(key, {})
    if row.get("digest") != digest([key, row.get("observations")]):
        raise RuntimeError(
            "Missing or damaged fixture evidence; rebuild with verirl.fixtures.audit"
        )
    try:
        values = json.loads(zlib.decompress(base64.b64decode(row["observations"], validate=True)))
    except (ValueError, zlib.error) as error:
        raise RuntimeError("Unreadable software evidence") from error
    if len(values) != len(CASES) or any(type(n) is not int for n in values):
        raise RuntimeError("Incomplete fixture evidence")
    return tuple(values)


@lru_cache(maxsize=1)
def load_table():
    return json.loads(CACHE.read_text(encoding="utf-8"))


@cache
def observations(contract, language, index):
    return lookup(load_table(), contract, language, index)


def container_command(container, script, *, interactive=False):
    return [
        "docker",
        "run",
        "--rm",
        *(["-i"] if interactive else []),
        "--pull=never",
        "--platform=linux/amd64",
        "--name",
        container,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--cpus=1",
        "--memory=384m",
        "--memory-swap=384m",
        "--pids-limit=48",
        "--ulimit",
        "fsize=2097152:2097152",
        "--ulimit",
        "cpu=15:15",
        "--log-driver=none",
        "--tmpfs",
        "/work:rw,exec,nosuid,nodev,size=48m,uid=65534,gid=65534",
        "-w",
        "/work",
        "-e",
        "TMPDIR=/work",
        "-e",
        "ASAN_OPTIONS=detect_leaks=0",
        "--entrypoint",
        "python",
        IMAGE,
        "-I",
        "-c",
        script,
    ]


def execute(spec):
    contract, language, index = spec
    container = "verirl-fixture-" + uuid.uuid4().hex
    command = container_command(container, DRIVER, interactive=True)
    payload = {
        "language": language,
        "source": source(*spec),
        "cases": "".join(f"{x} {k}\n" for x, k in CASES),
    }
    start = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            input=json.dumps(payload),
            check=False,
            capture_output=True,
            text=True,
            timeout=40,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", container], check=False, capture_output=True, timeout=20
        )
        raise
    if result.returncode or result.stderr or len(result.stdout) > 8192:
        raise RuntimeError(f"Isolated audit failed for {spec}: {result.stderr[:2048]}")
    values = tuple(map(int, result.stdout.splitlines()))
    if len(values) != len(CASES):
        raise RuntimeError(f"Missing output for {spec}")
    packed = base64.b64encode(zlib.compress(json.dumps(values).encode())).decode()
    key = evidence_key(*spec)
    row = {"observations": packed, "digest": digest([key, packed])}
    return (
        key,
        row,
        {
            "contract": contract,
            "language": language,
            "index": index,
            "passed": sum(a == b for a, b in zip(values, oracle(contract), strict=True)),
            "tests": len(CASES),
            "seconds": time.perf_counter() - start,
        },
    )


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as tmp:
        json.dump(value, tmp, sort_keys=True, indent=2)
        tmp.write("\n")
    os.replace(tmp.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    if args.output.resolve() == args.report.resolve():
        parser.error("evidence and timing report require separate output paths")
    specs = [(c, lang, i) for c in CONTRACTS for lang in LANGUAGES for i in range(4)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(execute, specs))
    elapsed = time.perf_counter() - start
    table = {key: row for key, row, _ in results}
    checks = [stat for _, _, stat in results]
    # The known-good implementation must agree with the mathematical specification.
    # Every deliberately incorrect edit must be distinguished by at least one case.
    if any((r["passed"] == r["tests"]) != (r["index"] == 0) for r in checks):
        raise RuntimeError("Regression corpus did not distinguish the owned control edits")
    info = subprocess.check_output(
        ["docker", "version", "--format", "{{.Server.Version}}"], text=True
    ).strip()
    write_json(args.output, table)
    write_json(
        args.report,
        {
            "backend": "linux/amd64 Docker",
            "engine": info,
            "image": IMAGE,
            "workers": args.workers,
            "catalog_digest": digest(table),
            "wall_seconds": elapsed,
            "candidates_per_second": len(checks) / elapsed,
            "median_container_seconds": statistics.median(c["seconds"] for c in checks),
            "sources": checks,
        },
    )


if __name__ == "__main__":
    main()
