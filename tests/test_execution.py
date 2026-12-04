import io
import json
import threading
import time

import pytest

from verirl import jobs
from verirl.client import HTTPPolicy
from verirl.core import run_episode, scenario
from verirl.jobs import Queue
from verirl.serving import Engine


def test_worker_completion_requires_submitted_policy(tmp_path):
    queue = Queue(tmp_path / "jobs.sqlite")
    spec = scenario("quant", "validation", 0)
    job = queue.submit(spec, "random")
    ticket = queue.claim("cpu")
    wrong = run_episode(spec)
    for policy in (
        None,
        {"name": "reference", "model_version": None},
        {"name": "random", "model_version": "other"},
    ):
        if policy is not None:
            wrong["policy"] = policy
        with pytest.raises(ValueError, match="result policy"):
            queue.finish(job, ticket["lease"], wrong, None)
    assert queue.finish(job, ticket["lease"], jobs.execute(ticket["payload"]), None)


def test_lease_is_rechecked_after_verification(tmp_path, monkeypatch):
    queue = Queue(tmp_path / "jobs.sqlite")
    spec = scenario("industrial", "validation", 0)
    job = queue.submit(spec)
    clock = [1000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    claim = queue.claim("cpu", 2)
    result = jobs.execute(claim["payload"])

    def slow_replay(trace):
        clock[0] += 3
        return True

    monkeypatch.setattr(jobs, "replay", slow_replay)
    assert not queue.finish(job, claim["lease"], result, None)
    assert queue.status(job)["state"] == "pending"
    next_claim = queue.claim("cpu", 2)
    assert next_claim["lease"] != claim["lease"]
    clock[0] += 3
    assert queue.status(job)["state"] == "failed"
    assert queue.status(job)["result"] is None


def test_http_collection_requires_versioned_identity(monkeypatch):
    client = HTTPPolicy("http://127.0.0.1:8080")
    obs = {"instruction": "choose", "context": "", "actions": ["a"]}
    response = {"action": 0, "model": "sft"}
    monkeypatch.setattr(
        client.opener, "open", lambda *args, **kwargs: io.BytesIO(json.dumps(response).encode())
    )
    with pytest.raises(ValueError, match="version"):
        client(obs)
    response["model_version"] = "revision-1"
    assert client(obs) == 0
    response["model_version"] = "revision-2"
    with pytest.raises(RuntimeError, match="revision changed"):
        client(obs)


def test_model_loading_and_busy_metrics():
    class LoadingProcess:
        def is_alive(self):
            return True

    engine = Engine("first-action", ".", "cpu", 1)
    engine.process = LoadingProcess()
    assert not engine.ready()
    engine.version = "first-action-v1"
    assert engine.ready()
    with pytest.raises(ValueError):
        engine.predict({})
    busy = threading.Event()
    release = threading.Event()

    def occupy_slot():
        with engine.lock:
            busy.set()
            release.wait(5)

    thread = threading.Thread(target=occupy_slot)
    thread.start()
    try:
        assert busy.wait(3)
        with pytest.raises(BlockingIOError):
            engine.predict({"instruction": "choose", "context": "", "actions": ["a"]})
    finally:
        release.set()
        thread.join()
    assert engine.stats["busy_requests"] == 1
    assert engine.stats["invalid_observations"] == 1
    assert engine.stats["requests"] == 0
