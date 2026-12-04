import copy
import json

import pytest

from verirl import core
from verirl.cli import main
from verirl.data import curate, manifest


def test_trace_and_manifest_do_not_coerce_boolean_and_numeric_fields():
    spec = core.scenario("quant", "train", 5)
    trace = core.run_episode(spec)
    trace["outcome"]["success"] = 1
    assert not core.replay(trace)
    with pytest.raises(ValueError):
        curate([trace])
    with pytest.raises(ValueError):
        manifest([{**spec, "version": True}])
    for bad in (True, 0.5):
        with pytest.raises(ValueError):
            core.run_episode(spec, max_actions=bad)
    for bad in (True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            core.run_episode(spec, time_limit=bad)


def test_replay_budget_checks_and_legacy_traces():
    trace = core.run_episode(core.scenario("travel", "train", 13), max_actions=1)
    assert trace["termination"] == "budget_exhausted"
    assert core.replay(trace)
    incomplete = copy.deepcopy(trace)
    incomplete["steps"] = []
    assert not core.replay(incomplete)
    del trace["trace_version"], trace["limits"], trace["execution_seconds"]
    assert core.replay(trace)


def test_final_tool_crosses_deadline(monkeypatch):
    spec = core.scenario("quant", "train", 1)
    original = core.make_episode
    now = [0.0]

    def slow_episode(spec):
        ep = original(spec)
        step = ep.step

        def slow_final_action(index):
            step(index)
            if ep.done:
                now[0] += 5

        ep.step = slow_final_action
        return ep

    monkeypatch.setattr(core, "make_episode", slow_episode)
    monkeypatch.setattr(core.time, "monotonic", lambda: now[0])
    trace = core.run_episode(spec, time_limit=2)
    assert trace["termination"] == "budget_exhausted"
    assert not trace["outcome"]["success"]
    assert core.replay(trace)


def test_curated_rows_retain_all_contributing_policies():
    trace = core.run_episode(core.scenario("quant", "train", 3))
    exported = curate([{**trace, "policy": {"name": name}} for name in ("one", "two")])
    lineage = exported["provenance"]
    for example in exported["demonstrations"]:
        origins = [lineage["trajectories"][i] for i in lineage["row_sources"][core.digest(example)]]
        assert {source["policy"]["name"] for source in origins} == {"one", "two"}
        assert {source["scenario_id"] for source in origins} == {trace["scenario"]["id"]}


def test_imported_record_survives_cli_replay_and_split_checks(tmp_path):
    record = {
        "opening": 12,
        "moves": [{"scan": 1, "units": 2}],
        "counted": 14,
        "sample": 5,
        "defects": 0,
        "signed": True,
        "operator": "discard this field",
    }
    raw, tasks, out = (tmp_path / name for name in ("raw.json", "tasks.json", "evaluation.json"))
    raw.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        main(["import-record", "industrial", str(raw), str(raw), "--split", "train"])
    assert json.loads(raw.read_text(encoding="utf-8")) == record
    assert main(["import-record", "industrial", str(raw), str(tasks), "--split", "train"]) == 0
    raw.unlink()
    assert "discard this field" not in tasks.read_text(encoding="utf-8")
    assert main(["evaluate", str(tasks), "--out", str(out)]) == 0
    (trace,) = json.loads(out.read_text(encoding="utf-8"))["traces"]
    assert trace["outcome"]["success"] and core.replay(trace)
    with pytest.raises(ValueError, match="record crosses splits"):
        manifest([trace["scenario"], core.record_scenario("industrial", "test", 0, record)])
    trace["scenario"]["source"]["record"]["counted"] += 1
    assert not core.replay(trace)
