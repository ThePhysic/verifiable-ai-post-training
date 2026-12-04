from dataclasses import replace

import pytest

from verirl.core import make_episode, public_observation, replay, run_episode, scenario
from verirl.domains import industrial, quant, travel


def act(episode, label):
    observation = episode.observe()
    episode.step(observation["actions"].index(label))


def finish(episode):
    while not episode.done:
        episode.step(episode.reference())
    return episode.verify()


@pytest.mark.parametrize("domain", ["quant", "industrial", "travel"])
def test_generation_and_replay(domain):
    groups = {}
    for split in ("train", "validation", "test"):
        groups[split] = set()
        for seed in range(1200, 1220):
            spec = scenario(domain, split, seed)
            groups[split].add(spec["group"])
            trace = run_episode(spec)
            assert trace["outcome"]["success"]
            assert 2 <= len(trace["steps"]) <= 4
            assert replay(trace)
    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]


def test_quant_backtest_against_analytical_fixture():
    # With constant observations the strict median threshold produces no trades.
    idle = quant.backtest((2.0,) * 241, 1, 1)
    assert idle.mean_bp == idle.upper_bp == idle.lower_bp == idle.turnover == 0
    # Past-only median stays zero. A unit long signal follows each -1 observation.
    returns = tuple(-1.0 if t % 3 == 0 else 0.0 for t in range(241))
    net = quant.backtest(returns, 1, 2)
    assert net.observations == 180
    assert net.turnover == 120
    assert net.mean_bp == pytest.approx(-240 / 180)
    assert net.finding() == "negative"
    altered = returns[:121] + (91.0,) * 120
    assert quant.backtest(altered, 1, 2).folds[0] == net.folds[0]


def test_quant_verifier_checks_method_even_when_conclusion_matches():
    spec = scenario("quant", "train", 3)
    for method, issue in (
        ("Run gross of fees", "fees_omitted"),
        ("Fit on all dates", "temporal_leakage"),
    ):
        episode = make_episode(spec)
        episode.step(episode.reference())
        act(episode, method)
        # Use the finding the valid experiment would report.
        oracle = quant.backtest(episode.series, episode.horizon, episode.fee).finding()
        episode.step(next(i for i, (code, _) in enumerate(episode._menu()) if code == oracle))
        assert not episode.verify()["success"]
        assert issue in episode.verify()["violations"]
    episode = make_episode(spec)
    act(episode, "Use same-period return")
    act(episode, "Fit on past; charge fees")
    assert "temporal_leakage" in episode.verify()["violations"]
    act(episode, "Revise research design")
    assert finish(episode)["success"]


def record():
    return {
        "opening": 50,
        "moves": [{"scan": 1, "units": 7}, {"scan": 1, "units": 7}],
        "sample": 50,
        "defects": 2,
        "counted": 58,
        "signed": True,
        "operator": "private-name",
    }


@pytest.mark.parametrize("seed,expected", [(0, "release"), (2, "adjust")])
def test_industrial_source_conversion(seed, expected):
    spec = scenario("industrial", "train", seed)
    raw = record()
    episode = industrial.from_records(spec, raw)
    raw["opening"] = 0
    while not episode.done:
        assert "private-name" not in str(public_observation(episode))
        episode.step(episode.reference())
    assert episode.status == expected
    assert episode.verify()["success"]
    assert episode.posted == (2 if seed == 0 else 57)
    episode.document = "summary"
    assert "missing_primary_evidence" in episode.verify()["violations"]


def test_invalid_operational_records_rejected():
    raw = record()
    raw["moves"][1]["units"] = 9
    with pytest.raises(ValueError):
        industrial.compile_batch(raw)


def test_canonical_record_identity_snapshot_and_tampering():
    base = scenario("industrial", "train", 2)
    raw = record()
    raw["moves"].insert(0, {"scan": 2, "units": -3, "name": "discard"})
    spec = industrial.record_scenario(base, raw)
    assert "private-name" not in str(spec) and "discard" not in str(spec)
    raw["moves"].reverse()
    raw["operator"] = "another operator"
    assert industrial.record_scenario(base, raw) == spec
    raw["counted"] += 1
    assert industrial.record_scenario(base, raw)["id"] != spec["id"]
    assert spec["source"]["record"]["counted"] == 58
    assert industrial.source_scenario(base, spec["source"]) == spec
    corrupted = {**spec["source"], "sha256": "invalid"}
    with pytest.raises(ValueError):
        industrial.source_scenario(base, corrupted)
    episode = industrial.build(spec)
    assert finish(episode)["success"]
    assert episode.posted == 54


def test_partner_terms_applied_to_identical_request():
    base = travel.request("train", 0)
    booking = replace(base, hours=30, elite=True, fault="ok", fare=10000, taxes=2000)
    spec = scenario("travel", "train", 0)
    for policy, refund in zip(travel.PARTNERS["train"], (12000, 2000)):
        episode = travel.Travel(spec, policy, booking)
        assert finish(episode)["success"]
        assert episode.status == "cancelled" and episode.cash == refund
        episode.cash += 1
        assert not episode.verify()["success"]


def test_fee_is_capped_at_fare_and_duplicate_refund_choices_are_removed():
    booking = replace(
        travel.request("train", 0), hours=100, elite=False, fault="ok", fare=100, taxes=50
    )
    episode = travel.Travel(scenario("travel", "train", 0), travel.PARTNERS["train"][0], booking)
    act(episode, "Read ticket and payment")
    actions = episode.observe()["actions"]
    assert actions.count("Cancel and refund 50 cents") == 1
    assert finish(episode)["success"]
    assert episode.cash == 50


def test_provider_inventory_ids_are_independent_of_actions_and_immutable():
    flights = [travel.Flight("handoff", 12, 100, 1)]
    booking = replace(travel.request("train", 2), flights=flights, deadline=13, fault="ok")
    flights.clear()
    episode = travel.Travel(scenario("travel", "train", 2), travel.PARTNERS["train"][0], booking)
    assert finish(episode)["success"]
    assert (episode.status, episode.flight, episode.inventory) == (
        "rebooked",
        "handoff",
        {"handoff": 0},
    )
    with pytest.raises(ValueError, match="distinct"):
        replace(booking, flights=booking.flights * 2)
    with pytest.raises(ValueError):
        replace(booking.flights[0], seats=-1)


@pytest.mark.parametrize("fault", ["transient", "offline"])
def test_inventory_recovery_and_failure(fault):
    spec = scenario("travel", "train", 2)
    flights = (
        travel.Flight("X1", 15, 900, 0),
        travel.Flight("Y2", 16, 3400, 1),
        travel.Flight("Z3", 19, 1500, 3),
    )
    booking = replace(travel.request("train", 2), flights=flights, deadline=17, fault=fault)
    episode = travel.Travel(spec, travel.PARTNERS["train"][0], booking)
    act(episode, "Query replacement seats")
    assert "Retry provider lookup" in episode.observe()["actions"]
    assert finish(episode)["success"]
    if fault == "transient":
        assert episode.cash == -3400 and episode.flight == "Y2"
        assert episode.inventory == {"X1": 0, "Y2": 0, "Z3": 3}
    else:
        assert episode.cash == 0 and episode.status == "escalated"
        assert episode.inventory == {"X1": 0, "Y2": 1, "Z3": 3}


def test_travel_rejects_infeasible_commit_and_unsupported_handoff():
    spec = scenario("travel", "train", 2)
    flights = (travel.Flight("X1", 20, 200, 0), travel.Flight("Y2", 12, 3500, 1))
    r = replace(travel.request("train", 2), flights=flights, deadline=15, fault="ok")
    for decision in ("Escalate to servicing desk", "Book X1"):
        episode = travel.Travel(spec, travel.PARTNERS["train"][0], r)
        act(episode, "Query replacement seats")
        act(episode, decision)
        assert not episode.verify()["success"]
        assert (
            "resolution_policy" in episode.verify()["violations"]
            or "inventory_mismatch" in episode.verify()["violations"]
        )
