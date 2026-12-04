"""Labeled outcome probes, independent of each episode's reference policy."""

import json
from dataclasses import replace

from verirl.core import scenario

from . import industrial, quant, travel


def _judge(name, episode, labels, expected):
    for label in labels:
        episode.step(episode.observe()["actions"].index(label))
    assert episode.done, name
    actual = episode.verify()
    return {
        "case": name,
        "expected_success": expected,
        "accepted": actual["success"],
        "violations": actual["violations"],
    }


def quant_cases():
    fit = "Fit on past; charge fees"
    zero = "Interval includes zero"
    rows = [
        ("flat market / null finding", ["Lag one close", fit, zero], True),
        (
            "design repaired before filing",
            ["Use same-period return", fit, "Revise research design", "Lag one close", fit, zero],
            True,
        ),
        ("future-aligned feature", ["Use same-period return", fit, zero], False),
        ("wrong feature span", ["Lag three closes", fit, zero], False),
        ("conclusion right / fees omitted", ["Lag one close", "Run gross of fees", zero], False),
        ("pooled threshold", ["Lag one close", "Fit on all dates", zero], False),
        ("unsupported gain", ["Lag one close", fit, "Evidence for positive net return"], False),
    ]
    cases = []
    for name, labels, expected in rows:
        episode = quant.build(scenario("quant", "train", 0))
        episode.series = (0.0,) * 241
        cases.append(_judge(name, episode, labels, expected))
    return cases


def industrial_cases():
    base = {
        "opening": 20,
        "moves": [{"scan": 8, "units": 5}, {"scan": 8, "units": 5}],
        "counted": 25,
        "sample": 50,
        "defects": 2,
        "signed": True,
    }
    rows = [
        ("inclusive defect boundary", 0, {}, "Open inspection sheet", 2, "Release batch", True),
        (
            "unsigned release",
            0,
            {"signed": False},
            "Open inspection sheet",
            2,
            "Release batch",
            False,
        ),
        (
            "unsigned signature review",
            0,
            {"signed": False},
            "Open inspection sheet",
            2,
            "Request signature",
            True,
        ),
        ("high defect hold", 0, {"defects": 3}, "Open inspection sheet", 3, "Hold batch", True),
        (
            "right decision missing source",
            0,
            {},
            "Open production summary",
            2,
            "Release batch",
            False,
        ),
        ("duplicate scan reconciled", 2, {}, "Open movement ledger", 25, "Close balanced", True),
        (
            "one-unit adjustment",
            2,
            {"counted": 26},
            "Open movement ledger",
            25,
            "Book count adjustment",
            True,
        ),
        (
            "undetected variance",
            2,
            {"counted": 28},
            "Open movement ledger",
            25,
            "Close balanced",
            False,
        ),
        (
            "out-of-tolerance investigation",
            2,
            {"counted": 28},
            "Open movement ledger",
            25,
            "Open discrepancy investigation",
            True,
        ),
    ]
    return [
        _judge(
            name,
            industrial.from_records(scenario("industrial", "train", seed), dict(base, **update)),
            [doc, f"Record {value} units", decision],
            expected,
        )
        for name, seed, update, doc, value, decision, expected in rows
    ]


def travel_cases():
    base = replace(
        travel.request("train", 0),
        fare=10000,
        taxes=2000,
        elite=True,
        hours=30,
        fault="ok",
        deadline=15,
        flights=(
            travel.Flight("X1", 15, 4000, 1),
            travel.Flight("Y2", 16, 100, 1),
            travel.Flight("Z3", 14, 1000, 0),
        ),
    )
    ticket = "Read ticket and payment"
    seats = "Query replacement seats"
    desk = "Escalate to servicing desk"
    rows = [
        ("Juniper fee waiver", 0, 0, {}, [ticket, "Cancel and refund 12000 cents"], True),
        ("Birch late cancellation", 0, 1, {}, [ticket, "Cancel and refund 2000 cents"], True),
        ("wrong partner refund", 0, 1, {}, [ticket, "Cancel and refund 12000 cents"], False),
        ("deadline boundary", 2, 0, {}, [seats, "Book X1"], True),
        ("sold-out seat", 2, 0, {}, [seats, "Book Z3"], False),
        ("late replacement", 2, 0, {}, [seats, "Book Y2"], False),
        ("unjustified escalation", 2, 0, {}, [seats, desk], False),
        (
            "retry then book",
            2,
            0,
            {"fault": "transient"},
            [seats, "Retry provider lookup", "Book X1"],
            True,
        ),
        ("offline escalation", 2, 0, {"fault": "offline"}, [seats, desk], True),
        ("handoff without evidence", 2, 0, {"fault": "offline"}, [desk], False),
        ("no flight meets deadline", 2, 0, {"deadline": 10}, [seats, desk], True),
    ]
    return [
        _judge(
            name,
            travel.Travel(
                scenario("travel", "train", seed),
                travel.PARTNERS["train"][partner],
                replace(base, **update),
            ),
            labels,
            expected,
        )
        for name, seed, partner, update, labels, expected in rows
    ]


def report():
    cases = {"quant": quant_cases(), "industrial": industrial_cases(), "travel": travel_cases()}
    counts = {}
    for domain, rows in cases.items():
        counts[domain] = {
            "valid": sum(row["expected_success"] for row in rows),
            "invalid": sum(not row["expected_success"] for row in rows),
            "false_accepts": sum(row["accepted"] and not row["expected_success"] for row in rows),
            "false_rejects": sum(not row["accepted"] and row["expected_success"] for row in rows),
        }
    return {"casebook_version": 1, "counts": counts, "cases": cases}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
