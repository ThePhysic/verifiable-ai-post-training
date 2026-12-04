import json

import pytest

from verirl import explorer
from verirl.core import run_episode, scenario
from verirl.learning.study import digest


def fixture(study):
    spec = scenario("industrial", "test", 1241)
    trace = run_episode(spec)
    manifest = {"splits": {"test": [spec]}}
    entry = {"evaluation": "evaluation.json"}
    registry = {
        "base": "example-base",
        "revision": "example-rev",
        "variants": {"demo": entry},
        "manifest_sha256": digest(manifest),
    }
    record = {
        **spec,
        **trace["outcome"],
        "termination": "completed",
        "actions": [s["action"] for s in trace["steps"]],
        "tokens": 12,
        "inference_s": 0.1,
    }
    evaluation = {
        "variant": "demo",
        "manifest_sha256": digest(manifest),
        "variant_sha256": digest(
            {"base": "example-base", "revision": "example-rev", "variant": entry}
        ),
        "episodes": [record],
    }
    for name, data in (("manifest", manifest), ("registry", registry), ("evaluation", evaluation)):
        (study / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
    return evaluation


def test_replay_all_actions_and_reject_changed_evidence(tmp_path):
    evaluation = fixture(tmp_path)
    output = tmp_path / "reports/explorer.html"
    explorer.main(["--study", str(tmp_path), "--out", str(output)])
    html = output.read_text(encoding="utf8")
    data = json.loads(
        html.split('<script id="study-data" type="application/json">')[1].split("</script>")[0]
    )
    assert len(data["models"][0]["episodes"][0]["steps"]) == 3
    assert data["models"][0]["evaluation"] == "./../evaluation.json"
    assert (
        data["observations"][0]["instruction"]
        and data["models"][0]["episodes"][0]["outcome"]["success"]
    )
    evaluation["episodes"][0]["reward"] = 0.05
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf8")
    with pytest.raises(ValueError, match="replay"):
        explorer.collect(tmp_path, output)


def test_escape_data_and_restrict_provenance_paths(tmp_path):
    payload = {"message": "</script><aside>trace text</aside>&"}
    html = explorer.render(payload)
    embedded = html.split('<script id="study-data" type="application/json">')[1].split("</script>")[
        0
    ]
    assert "<aside>" not in html and json.loads(embedded) == payload
    assert "innerHTML" not in html
    with pytest.raises(ValueError, match="out-of-study"):
        explorer._artifact(tmp_path.resolve(), "../evaluation.json")


@pytest.mark.parametrize("timeout_after_final_step", [False, True])
def test_budgeted_evaluation_round_trip_to_explorer(
    tmp_path, monkeypatch, timeout_after_final_step
):
    from verirl import core
    from verirl.domains.industrial import Industrial
    from verirl.learning.evaluation import compact_episode, reconstruct_trace, validate_evaluation

    evaluation = fixture(tmp_path)
    spec = scenario("industrial", "test", 1241)
    clock = [0.0]
    step = Industrial.step

    def advance(episode, action):
        step(episode, action)
        if timeout_after_final_step and episode.done:
            clock[0] = 2.0

    monkeypatch.setattr(core.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(Industrial, "step", advance)
    trace = run_episode(spec, max_actions=32 if timeout_after_final_step else 1, time_limit=1.0)
    assert trace["termination"] == "budget_exhausted"
    row = compact_episode(trace, tokens=12, durations=[0.0] * len(trace["steps"]))
    assert reconstruct_trace(spec, row) == trace
    evaluation["episodes"] = [row]
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf8")
    registry = json.loads((tmp_path / "registry.json").read_text())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    validate_evaluation(evaluation, "demo", registry, manifest)
    display = explorer.collect(tmp_path, tmp_path / "explorer.html")["models"][0]["episodes"][0]
    assert display["termination"] == "budget_exhausted" and display["outcome"] == trace["outcome"]
    assert len(display["steps"]) == (3 if timeout_after_final_step else 1)
