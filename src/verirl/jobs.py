"""Transactional experiment queue for single-host and coordinator-backed workers."""

from __future__ import annotations

import json
import random
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path

from .core import Policy, canonical, digest, replay, run_episode, validate_scenario

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
    id TEXT PRIMARY KEY, payload TEXT NOT NULL, lane TEXT NOT NULL,
    state TEXT NOT NULL, tries INTEGER NOT NULL DEFAULT 0,
    max_tries INTEGER NOT NULL, lease TEXT, expires REAL, result TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS pending_jobs ON jobs(lane, state, expires);
"""


class Queue:
    def __init__(self, path: Path | str):
        self.path = str(path)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.executescript(SCHEMA)

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            with db:
                yield db

    def submit(
        self,
        spec: dict,
        policy: str = "reference",
        max_tries: int = 2,
        experiment: str = "default",
        lane: str = "cpu",
    ) -> str:
        if (
            type(max_tries) is not int
            or not 1 <= max_tries <= 10
            or not all(isinstance(value, str) and value for value in (lane, experiment, policy))
        ):
            raise ValueError("invalid job configuration")
        if not isinstance(spec, dict) or not {"domain", "split", "seed"} <= spec.keys():
            raise ValueError("invalid scenario definition")
        validate_scenario(spec)
        payload = {
            "scenario": spec,
            "policy": policy,
            "experiment": experiment,
            "lane": lane,
            "max_tries": max_tries,
        }
        if policy not in ("reference", "random"):
            from .learning.policy import release_version

            registry = json.loads(
                Path("experiments/release/registry.json").read_text(encoding="utf-8")
            )
            payload["model_version"] = release_version(registry, policy)
        job = digest(payload)
        with self.transaction() as db:
            db.execute(
                "INSERT OR IGNORE INTO jobs(id,payload,lane,max_tries,state) "
                "VALUES(?,?,?,?,'pending')",
                (job, canonical(payload).decode(), lane, max_tries),
            )
        return job

    def claim(self, lane: str, lease_seconds: float = 150.0) -> dict | None:
        if not isinstance(lane, str) or not lane:
            raise ValueError("invalid worker lane")
        if type(lease_seconds) not in (int, float) or not 0 < lease_seconds <= 86400:
            raise ValueError("invalid lease duration")
        with self.transaction() as db:
            now = time.time()
            db.execute(
                "UPDATE jobs SET state='failed',error='worker lease expired',"
                "lease=NULL,expires=NULL WHERE state='running' AND expires<=? "
                "AND tries>=max_tries",
                (now,),
            )
            row = db.execute(
                "SELECT * FROM jobs WHERE lane=? AND (state='pending' OR "
                "(state='running' AND expires<=?)) ORDER BY rowid LIMIT 1",
                (lane, now),
            ).fetchone()
            if row is None:
                return None
            token = secrets.token_hex(24)
            db.execute(
                "UPDATE jobs SET state='running',tries=tries+1,lease=?,expires=?,"
                "error=NULL WHERE id=?",
                (token, now + lease_seconds, row["id"]),
            )
            return {"id": row["id"], "lease": token, "payload": json.loads(row["payload"])}

    def finish(self, job: str, lease: str, result: dict | None, error: str | None) -> bool:
        if (result is None) == (error is None):
            raise ValueError("provide exactly one result or infrastructure error")
        if error is not None and not isinstance(error, str):
            raise ValueError("invalid infrastructure error")
        # Replay can be expensive for an external domain. Do it outside the
        # writer transaction, then fence the update against cancellation,
        # lease expiry and reassignment that may have occurred during replay.
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            row = db.execute(
                "SELECT payload FROM jobs WHERE id=? AND state='running' AND lease=? AND expires>?",
                (job, lease, time.time()),
            ).fetchone()
        if row is None:
            return False
        if result is not None:
            payload = json.loads(row[0])
            if not isinstance(result, dict) or result.get("scenario") != payload["scenario"]:
                raise ValueError("result scenario mismatch")
            policy = result.get("policy")
            # A plain run_episode(spec) is the historical reference result form.
            if "policy" not in result and payload["policy"] == "reference":
                reference = run_episode(payload["scenario"])
                if any(result.get(k) != reference[k] for k in ("steps", "termination", "outcome")):
                    raise ValueError("unattributed result differs from the reference policy")
            else:
                if policy != {
                    "name": payload["policy"],
                    "model_version": payload.get("model_version"),
                }:
                    raise ValueError("result policy differs from submitted policy")
            if not replay(result):
                raise ValueError("worker verdict failed coordinator replay")
        serialized = None if result is None else canonical(result).decode()
        with self.transaction() as db:
            return bool(
                db.execute(
                    "UPDATE jobs SET state=CASE WHEN ? IS NULL THEN 'complete' "
                    "WHEN tries>=max_tries THEN 'failed' ELSE 'pending' END,"
                    "result=?,error=?,lease=NULL,expires=NULL "
                    "WHERE id=? AND state='running' AND lease=? AND expires>?",
                    (error, serialized, error, job, lease, time.time()),
                ).rowcount
            )

    def cancel(self, job: str) -> bool:
        with self.transaction() as db:
            return bool(
                db.execute(
                    "UPDATE jobs SET state='cancelled',lease=NULL,expires=NULL "
                    "WHERE id=? AND state IN ('pending','running')",
                    (job,),
                ).rowcount
            )

    def status(self, job: str) -> dict:
        with self.transaction() as db:
            db.execute(
                "UPDATE jobs SET state=CASE WHEN tries>=max_tries THEN 'failed' ELSE 'pending' END,"
                "error='worker lease expired',lease=NULL,expires=NULL "
                "WHERE id=? AND state='running' AND expires<=?",
                (job, time.time()),
            )
            row = db.execute(
                "SELECT state,tries,error,result FROM jobs WHERE id=?", (job,)
            ).fetchone()
            if row is None:
                raise KeyError(job)
            record = dict(row)
            if record["result"] is not None:
                record["result"] = json.loads(record["result"])
            return record


def execute(payload: dict) -> dict:
    name = payload["policy"]
    policy: Policy | None
    if name == "random":
        rng = random.Random(digest(payload["scenario"]))

        def random_action(obs):
            return rng.randrange(len(obs["actions"]))

        policy = random_action
    elif name == "reference":
        policy = None
    else:
        from .learning.policy import load_policy

        registered_policy = load_policy(name)
        if (
            payload.get("model_version", registered_policy.release_version)
            != registered_policy.release_version
        ):
            raise RuntimeError("worker model differs from submitted release")
        policy = registered_policy
    trace = run_episode(payload["scenario"], policy)
    trace["policy"] = {"name": name, "model_version": payload.get("model_version")}
    return trace


def drain(queue, lane: str = "cpu", timeout: float = 120.0) -> int:
    """Execute trusted episodes in killable children. A dead worker loses its lease."""
    if not 0 < timeout <= 86000:
        raise ValueError("invalid job timeout")
    count = 0
    while ticket := queue.claim(lane, timeout + 10):
        try:
            child = subprocess.run(
                [sys.executable, "-m", "verirl.jobs"],
                input=canonical(ticket["payload"]),
                capture_output=True,
                timeout=timeout,
                check=True,
            )
            result, error = json.loads(child.stdout), None
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            detail = getattr(exc, "stderr", b"") or b""
            result, error = None, f"{type(exc).__name__}: {detail.decode(errors='replace')[-400:]}"
        queue.finish(ticket["id"], ticket["lease"], result, error)
        count += 1
    return count


if __name__ == "__main__":
    print(json.dumps(execute(json.load(sys.stdin.buffer)), ensure_ascii=True))
