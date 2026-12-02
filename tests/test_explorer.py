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
    registry = {"base": "example-base", "revision": "example-rev", "variants": {"demo": entry},
                "manifest_sha256": digest(manifest)}
    record = {**spec, **trace["outcome"], "termination": "completed",
              "actions": [s["action"] for s in trace["steps"]], "tokens": 12, "inference_s": .1}
    evaluation = {"variant": "demo", "manifest_sha256": digest(manifest),
                  "variant_sha256": digest({"base": "example-base", "revision": "example-rev",
                                            "variant": entry}), "episodes": [record]}
    for name, data in (("manifest", manifest), ("registry", registry), ("evaluation", evaluation)):
        (study / (name + ".json")).write_text(json.dumps(data), encoding="utf8")
    return evaluation


def test_replay_all_actions_and_reject_changed_evidence(tmp_path):
    evaluation = fixture(tmp_path)
    output = tmp_path / "reports/explorer.html"
    explorer.main(["--study", str(tmp_path), "--out", str(output)])
    html = output.read_text(encoding="utf8")
    data = json.loads(html.split('<script id="study-data" type="application/json">')[1].split("</script>")[0])
    assert len(data["models"][0]["episodes"][0]["steps"]) == 3
    assert data["models"][0]["evaluation"] == "./../evaluation.json"
    assert data["observations"][0]["instruction"] and data["models"][0]["episodes"][0]["outcome"]["success"]
    evaluation["episodes"][0]["reward"] = .05
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf8")
    with pytest.raises(ValueError, match="replay"):
        explorer.collect(tmp_path, output)


def test_escape_data_and_restrict_provenance_paths(tmp_path):
    payload = {"message": "</script><aside>trace text</aside>&"}
    html = explorer.render(payload)
    embedded = html.split('<script id="study-data" type="application/json">')[1].split("</script>")[0]
    assert "<aside>" not in html and json.loads(embedded) == payload
    assert "innerHTML" not in html
    with pytest.raises(ValueError, match="out-of-study"):
        explorer._artifact(tmp_path.resolve(), "../evaluation.json")
