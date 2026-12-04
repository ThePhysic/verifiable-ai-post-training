import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError

import pytest

from verirl import coordinator
from verirl.core import replay, run_episode, scenario, scenarios
from verirl.data import curate, manifest, read_manifest, write_json
from verirl.jobs import Queue
from verirl.serving import Engine, validate_observation


def test_manifest_and_replay_tampering(tmp_path):
    rows = scenarios("train", 2, domains=["industrial", "travel"])
    path = tmp_path / "data.json"
    write_json(path, manifest(rows))
    assert read_manifest(path) == rows
    tampered = json.loads(path.read_text())
    tampered["scenarios"][0]["seed"] += 1
    write_json(path, tampered)
    with pytest.raises(ValueError):
        read_manifest(path)
    with pytest.raises(ValueError):
        manifest(rows + rows[:1])
    trace = run_episode(rows[0])
    assert replay(trace)
    altered = copy.deepcopy(trace)
    altered["steps"][0]["observation"]["instruction"] = "changed"
    assert not replay(altered)
    assert curate([trace, trace]) == curate([trace])
    test = run_episode(scenario("industrial", "test", 4))
    with pytest.raises(ValueError):
        curate([test])


def test_budget_invalid_and_policy_isolation():
    spec = scenario("quant", "train", 13)
    for bad in (False, -1, 99, "action", None):

        def mutate(obs):
            obs["context"] = "tampered"
            obs["actions"].clear()
            return bad

        trace = run_episode(spec, mutate)
        assert trace["termination"] == "invalid_action"
        assert replay(trace)
    trace = run_episode(spec, max_actions=1)
    assert trace["termination"] == "budget_exhausted"
    assert replay(trace)


def test_durable_leases_retries_cancel_and_atomic_claim(tmp_path, monkeypatch):
    queue = Queue(tmp_path / "queue.sqlite")
    spec = scenario("travel", "train", 4)
    job = queue.submit(spec)
    assert queue.submit(spec) == job
    assert queue.claim("gpu") is None
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda _: queue.claim("cpu"), range(6)))
    (ticket,) = [r for r in results if r]
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 180)
    replacement = queue.claim("cpu")
    assert not queue.finish(job, ticket["lease"], None, "stale")
    assert queue.finish(job, replacement["lease"], None, "infrastructure failure")
    assert queue.status(job)["state"] == "failed"
    assert queue.status(job)["result"] is None
    cancelled = queue.submit(spec, experiment="new")
    claim = queue.claim("cpu")
    assert queue.cancel(cancelled)
    assert not queue.finish(cancelled, claim["lease"], run_episode(spec), None)
    assert Queue(tmp_path / "queue.sqlite").status(cancelled)["state"] == "cancelled"


def test_remote_trusted_worker(tmp_path):
    queue = Queue(tmp_path / "transport.sqlite")
    spec = scenario("quant", "validation", 0)
    job = queue.submit(spec)
    token = "synthetic-test-worker-token"
    with ThreadingHTTPServer(("127.0.0.1", 0), coordinator.handler(queue, token)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with pytest.raises(HTTPError):
                coordinator.RemoteQueue(url, "invalid").claim("cpu", 5)
            client = coordinator.RemoteQueue(url, token)
            msg = client.claim("cpu", 10)
            trace = run_episode(msg["payload"]["scenario"])
            assert client.finish(job, msg["lease"], trace, None)
            assert not client.finish(job, msg["lease"], trace, None)
            assert queue.status(job)["result"] == trace
        finally:
            server.shutdown()
            thread.join()


def test_serving_warm_restart_and_schema():
    engine = Engine("first-action", ".", "cpu", 20.0)
    obs = {"instruction": "choose", "context": "", "actions": ["one", "two"]}
    try:
        assert engine.predict(obs) == {
            "action": 0,
            "model": "first-action",
            "model_version": "first-action-v1",
            "input_tokens": 0,
        }
        assert engine.ready()
        engine.close()
        assert engine.predict(obs)["action"] == 0
        assert engine.stats["requests"] == 2
        assert engine.stats["input_tokens"] == 0
    finally:
        engine.close()
    with pytest.raises(ValueError):
        validate_observation({**obs, "answer": 0})
