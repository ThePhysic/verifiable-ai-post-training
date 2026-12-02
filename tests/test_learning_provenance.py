import json

import pytest

from verirl.core import run_episode, scenario
from verirl.learning.evaluation import paired, valid_samples
from verirl.learning.study import digest, verify_data


def test_comparison_rejects_misaligned_tasks():
    a = [{"id": "s1", "domain": "quant", "success": True}]
    b = [{"id": "s2", "domain": "quant", "success": False}]
    with pytest.raises(ValueError, match="identical task IDs"):
        paired(a, b)


def test_data_verification_detects_edited_training_labels(tmp_path):
    manifest = {"splits": {}}
    demo = [{"action": 0}]
    pairs = [{"preferred": 0, "rejected": 1}]
    for name, obj in (("demonstrations.json", demo), ("preferences.json", pairs),
                      ("data.json", {"sft_sha256": digest(demo), "pairs_sha256": digest(pairs),
                                     "source_manifest_sha256": digest(manifest)})):
        (tmp_path / name).write_text(json.dumps(obj))
    verify_data(tmp_path, manifest)
    (tmp_path / "demonstrations.json").write_text('[{"action": 1}]')
    with pytest.raises(ValueError, match="checksum"):
        verify_data(tmp_path, manifest)


def test_resume_requires_matching_replayable_examples():
    trace = run_episode(scenario("travel", "validation", 9))
    row = {**trace["scenario"], **trace["outcome"], "actions": [s["action"] for s in trace["steps"]]}
    assert valid_samples([row], [trace])
    assert not valid_samples([row], [])
    assert not valid_samples([{**row, "actions": []}], [trace])
