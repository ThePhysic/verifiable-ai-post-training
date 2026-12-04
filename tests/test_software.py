import pytest

from verirl.domains import software
from verirl.fixtures import audit
from verirl.fixtures.catalog import CASES, CONTRACTS, LANGUAGES, SPLITS, oracle


def test_isolated_evidence_detects_every_owned_mutation():
    for contract in CONTRACTS:
        for language in LANGUAGES:
            assert audit.observations(contract, language, 0) == oracle(contract)
            for mutant in range(1, 4):
                assert audit.observations(contract, language, mutant) != oracle(contract)
                assert len(audit.observations(contract, language, mutant)) == len(CASES)


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_replay_reference_and_public_observations(split):
    for seed in range(12):
        scenario = {"seed": seed, "split": split}
        first, replay = software.build(scenario), software.build(scenario)
        while not first.done:
            assert first.observe() == replay.observe()
            assert set(first.observe()) == {"instruction", "context", "actions"}
            action = first.reference()
            first.step(action)
            replay.step(action)
        assert first.verify() == replay.verify()
        assert first.verify()["success"]
        assert first.steps == 3


def test_premature_submission_requires_test_on_current_revision():
    episode = software.build({"seed": 2, "split": "train"})
    episode.step(episode.reference())
    episode.step(episode.observe()["actions"].index("Submit current revision"))
    result = episode.verify()
    assert not result["success"] and result["reward"] == 0
    assert result["violations"] == ["missing_passing_test_on_revision"]


def test_repair_workflow_recovers_and_invalidates_previous_test():
    episode = software.build({"seed": 3, "split": "train"})
    wrong = next(i for i, action in enumerate(episode.menu) if action[1] != 0)
    episode.step(wrong)
    episode.step(episode.observe()["actions"].index("Run public regression"))
    episode.step(episode.observe()["actions"].index("Choose another edit"))
    episode.step(episode.reference())
    assert not episode.tested
    episode.step(episode.reference())
    episode.step(episode.reference())
    assert episode.verify()["success"]


def test_superficially_correct_edit_fails_independent_regressions():
    for seed in range(80):
        episode = software.build({"seed": seed, "split": "test"})
        for n, (_, index) in enumerate(episode.menu):
            actual = audit.observations(episode.contract, episode.language, index)
            if index and actual[episode.case] == oracle(episode.contract)[episode.case]:
                episode.step(n)
                episode.step(episode.observe()["actions"].index("Run public regression"))
                episode.step(episode.observe()["actions"].index("Submit current revision"))
                assert episode.verify()["violations"] == ["contract_regression"]
                assert episode.verify()["reward"] == 0
                return
    pytest.fail("No misleading public success found")


def test_missing_stale_and_corrupt_evidence_fail_closed():
    key = audit.evidence_key("packing", "c", 2)
    table = audit.load_table()
    for bad in (
        {},
        {key: table[audit.evidence_key("packing", "cpp", 2)]},
        {key: dict(table[key], observations="edited")},
    ):
        with pytest.raises(RuntimeError):
            audit.lookup(bad, "packing", "c", 2)


def test_audit_rejects_evidence_and_timing_path_collision_before_execution(monkeypatch):
    monkeypatch.setattr("sys.argv", ["audit", "--report", "same.json", "--output", "./same.json"])
    with pytest.raises(SystemExit) as failure:
        audit.main()
    assert failure.value.code == 2


def test_budget_and_invalid_action_do_not_submit():
    episode = software.build({"seed": 34, "split": "train"})
    initial = episode.observe()
    for index in (True, -1, 100, "0"):
        with pytest.raises(ValueError):
            episode.step(index)
    assert episode.observe() == initial
    episode.step(episode.reference())
    while not episode.done:
        episode.step(episode.observe()["actions"].index("Run public regression"))
    assert episode.verify()["violations"] == ["action_budget"]


def test_fixture_evidence_serialization_uses_repository_line_endings(tmp_path):
    path = tmp_path / "evidence.json"
    audit.write_json(path, {"b": 2, "a": 1})
    assert path.read_bytes() == b'{\n  "a": 1,\n  "b": 2\n}\n'
