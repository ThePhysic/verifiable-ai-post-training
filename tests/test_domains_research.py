from copy import deepcopy

import pytest

from verirl.domains import research


def example():
    return {"feature": {"op": "sum", "args": [{"lag": i} for i in (1, 2, 3)]},
            "direction": "reversal", "folds": [[a, a, b] for a, b in research.FOLDS],
            "fee_bp": 1, "hac_lags": 4}


def test_program_matches_independent_numeric_oracle():
    program = example()
    for seed in (2, 6, 10, 14):
        result = research.execute(program, "train", seed)
        assert research.audit(program, result, "train", seed)["success"]
        assert [len(x["positions"]) for x in result["folds"]] == [60] * 3
        forged = deepcopy(result)
        forged["folds"][0]["positions"][4] += 1
        assert "execution_evidence" in research.audit(program, forged, "train", seed)["violations"]
        forged = dict(result, lower_bp=result["lower_bp"] - 1)
        assert "incorrect_lower_bp" in research.audit(program, forged, "train", seed)["violations"]


@pytest.mark.parametrize("field,value,reason", [
    ("feature", {"lag": 0}, "program"), ("feature", {"op": "eval", "args": [1]}, "program"),
    ("folds", [[180, 60, 241]], "program"), ("folds", [[60, 60, 120]], "benchmark_protocol"),
    ("fee_bp", 0, "benchmark_protocol"), ("feature", {"lag": 2}, "hypothesis_alignment"),
    ("direction", "momentum", "benchmark_protocol"), ("hac_lags", 0, "benchmark_protocol"),
])
def test_program_protocol_attacks(field, value, reason):
    program = dict(example(), **{field: value})
    try:
        report = research.execute(program, "train", 2)
    except ValueError:
        report = {}
    verdict = research.audit(program, report, "train", 2)
    assert not verdict["success"]
    assert any(reason in msg for msg in verdict["violations"])

def test_archive_matches_labeled_integrity_probes():
    import json
    from pathlib import Path

    from verirl.domains.integrity import report

    archived = Path(__file__).resolve().parents[1] / "docs/domains-casebook.json"
    measured = report()
    assert measured == json.loads(archived.read_text(encoding="utf-8-sig"))
    for counts in measured["counts"].values():
        assert counts["false_accepts"] == counts["false_rejects"] == 0
