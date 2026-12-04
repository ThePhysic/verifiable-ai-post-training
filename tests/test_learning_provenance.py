import json
from pathlib import Path

import pytest

from verirl.core import run_episode, scenario
from verirl.learning.evaluation import paired, valid_samples
from verirl.learning.study import digest, verify_data

RELEASE = Path(__file__).resolve().parents[1] / "experiments" / "release"
PROTOCOL = RELEASE.parent / "protocol.json"


def test_comparison_rejects_misaligned_tasks():
    a = [{"id": "s1", "domain": "quant", "success": True}]
    b = [{"id": "s2", "domain": "quant", "success": False}]
    with pytest.raises(ValueError, match="identical task IDs"):
        paired(a, b)


def test_data_verification_detects_edited_training_labels(tmp_path):
    manifest = {"splits": {}}
    demo = [{"action": 0}]
    pairs = [{"preferred": 0, "rejected": 1}]
    for name, obj in (
        ("demonstrations.json", demo),
        ("preferences.json", pairs),
        (
            "data.json",
            {
                "sft_sha256": digest(demo),
                "pairs_sha256": digest(pairs),
                "source_manifest_sha256": digest(manifest),
            },
        ),
    ):
        (tmp_path / name).write_text(json.dumps(obj))
    verify_data(tmp_path, manifest)
    (tmp_path / "demonstrations.json").write_text('[{"action": 1}]')
    with pytest.raises(ValueError, match="checksum"):
        verify_data(tmp_path, manifest)


def test_resume_requires_matching_replayable_examples():
    trace = run_episode(scenario("travel", "validation", 9))
    row = {
        **trace["scenario"],
        **trace["outcome"],
        "actions": [s["action"] for s in trace["steps"]],
    }
    assert valid_samples([row], [trace])
    assert not valid_samples([row], [])
    assert not valid_samples([{**row, "actions": []}], [trace])


def test_frozen_protocol_ignores_unrelated_plugins(monkeypatch):
    from verirl import core
    from verirl.learning.study import read, study_manifest

    monkeypatch.setitem(core._MODULES, "another_domain", "verirl.domains.quant")
    cfg = read(PROTOCOL)
    assert study_manifest(cfg) == read(RELEASE / "manifest.json")
    with pytest.raises(ValueError, match="pinned model"):
        study_manifest({**cfg, "model": "other-model"})


def test_audit_rejects_corrupt_domain_score_and_comparison(monkeypatch):
    from verirl.learning import audit
    from verirl.learning.study import read

    def corrupt_read(path):
        value = read(path)
        if path.name == "metrics.json":
            value["variants"]["sft"]["travel"]["successes"] = 500
            value["paired"]["sft vs prompted"]["delta"] = -99
        return value

    monkeypatch.setattr(audit, "read", corrupt_read)
    with pytest.raises(ValueError, match="metrics.json"):
        audit.audit(RELEASE, PROTOCOL)


def test_missing_rl_parent_and_suppressed_rollouts_cannot_resume(monkeypatch):
    from verirl.learning import study

    read = study.read
    cfg, manifest = read(PROTOCOL), read(RELEASE / "manifest.json")
    record = read(RELEASE / "runs/7601/rlvr/run.json")

    def altered(path):
        return record if path.name == "run.json" else read(path)

    monkeypatch.setattr(study, "read", altered)
    parent_hash = record.pop("parent_weights_sha256")
    with pytest.raises(ValueError, match="parent"):
        study.completed_run(RELEASE, cfg, manifest, 7601, "rlvr")
    record["parent_weights_sha256"] = parent_hash
    record["sampled_trajectories"] = 0
    with pytest.raises(ValueError, match="counts"):
        study.completed_run(RELEASE, cfg, manifest, 7601, "rlvr")


def test_cached_evaluation_checks_every_episode_and_its_task_metadata():
    from verirl.learning.evaluation import validate_evaluation
    from verirl.learning.study import read

    registry, manifest = read(RELEASE / "registry.json"), read(RELEASE / "manifest.json")
    record = read(RELEASE / "evaluation/base.json")
    record["episodes"][-1]["provider_condition"] = "other"
    with pytest.raises(ValueError, match="Travel conditions"):
        validate_evaluation(record, "base", registry, manifest)


def test_study_stages_exclude_concurrent_writes_and_release_after_error(tmp_path):
    from verirl.learning.study import study_writer

    with pytest.raises(RuntimeError, match="Another process"):
        with study_writer(tmp_path), study_writer(tmp_path):
            pytest.fail("Two writers obtained exclusive access")
    with study_writer(tmp_path):
        assert tmp_path.is_dir()
