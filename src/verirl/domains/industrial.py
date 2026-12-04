"""Compile synthetic inspection and inventory records into batch decisions."""

from dataclasses import dataclass
from random import Random

from verirl.core import digest
from verirl.core import scenario as generated_scenario

from ._workflow import Workflow, verdict

# Defective-unit limit per 1000, inventory tolerance in units, repeated scan.
PLANTS = {
    "train": (("West", 40, 1, False), ("East", 60, 2, True)),
    "validation": (("Mesa", 30, 0, True),),
    "test": (("Lake", 55, 0, True), ("Hill", 25, 3, False)),
}


def group(split, seed):
    return PLANTS[split][seed % len(PLANTS[split])][0]


def family(split, seed):
    return ("quality-disposition", "stock-reconciliation")[(seed // 2) % 2]


@dataclass(frozen=True)
class Batch:
    opening: int
    # Each movement has a scanner transaction id and a signed unit count.
    movements: tuple
    counted: int
    sample: int
    defects: int
    signed: bool


def compile_batch(record):
    """Project an allowlist of source fields into immutable simulation inputs.

    Extra columns (including operator/customer fields) are intentionally dropped.
    Conflicting repeats and impossible counts make the source task invalid.
    """

    def integer(value):
        if type(value) is not int:
            raise ValueError("Expected an integer count")
        return value

    opening = integer(record["opening"])
    counted = integer(record["counted"])
    sample = integer(record["sample"])
    defects = integer(record["defects"])
    signed = record["signed"]
    events = tuple((integer(event["scan"]), integer(event["units"])) for event in record["moves"])
    unique = dict(events)
    if (
        opening < 0
        or counted < 0
        or sample <= 0
        or not 0 <= defects <= sample
        or type(signed) is not bool
        or not events
        or any(k < 0 or v != unique[k] for k, v in events)
        or opening + sum(unique.values()) < 0
    ):
        raise ValueError("Invalid or contradictory batch records")
    return Batch(opening, events, counted, sample, defects, signed)


def source_records(split, seed):
    rng = Random(f"inspection-records-v1:{split}:{seed}")
    _, _, _, duplicate = PLANTS[split][seed % len(PLANTS[split])]
    opening, received, shipped = rng.randint(30, 80), rng.randint(4, 23), rng.randint(3, 14)
    moves = [{"scan": 1, "units": received}, {"scan": 2, "units": -shipped}]
    if duplicate:
        moves.append(dict(moves[rng.randrange(2)]))
    return {
        "opening": opening,
        "moves": moves,
        "counted": opening + received - shipped + rng.choice((-4, -1, 0, 1, 4)),
        "sample": rng.choice((30, 50, 80)),
        "defects": rng.randrange(5),
        "signed": rng.random() > 0.20,
    }


def ledger_units(batch):
    return batch.opening + sum(dict(batch.movements).values())


def disposition(batch, task_family, max_rate, tolerance):
    if task_family == "quality-disposition":
        if not batch.signed:
            return "review"
        return "release" if 1000 * batch.defects <= batch.sample * max_rate else "hold"
    delta = batch.counted - ledger_units(batch)
    if abs(delta) > tolerance:
        return "investigate"
    return "adjust" if delta else "balanced"


class Industrial(Workflow):
    def __init__(self, scenario, record):
        super().__init__(scenario)
        self.batch = compile_batch(record)
        _, self.max_rate, self.tolerance, _ = PLANTS[self.split][
            self.seed % len(PLANTS[self.split])
        ]
        self.document = None
        self.posted = None
        self.status = "pending"
        self.instruction = (
            "File a batch disposition with the inspection defects as evidence."
            if self.quality
            else "Reconcile a counted batch; record deduplicated book stock as evidence."
        )
        self.message = ""

    @property
    def quality(self):
        return self.family == "quality-disposition"

    def options(self):
        if self.stage == 0:
            return [
                ("qa", "Open inspection sheet"),
                ("ledger", "Open movement ledger"),
                ("summary", "Open production summary"),
            ]
        if self.stage == 1:
            center = self.batch.defects if self.quality else ledger_units(self.batch)
            # Offer nearby values without revealing which value is the center.
            # The correct position in the numeric range varies across records.
            start = max(0, center - Random(f"candidates:{self.split}:{self.seed}").randrange(3))
            return [(x, f"Record {x} units") for x in range(start, start + 3)] + [
                ("back", "Select another record")
            ]
        codes = (
            (("release", "Release batch"), ("hold", "Hold batch"), ("review", "Request signature"))
            if self.quality
            else (
                ("balanced", "Close balanced"),
                ("adjust", "Book count adjustment"),
                ("investigate", "Open discrepancy investigation"),
            )
        )
        return list(codes) + [("back", "Recheck evidence")]

    def _summary(self):
        b = self.batch
        if self.document == "qa":
            return f"Measured units {b.sample}; defective {b.defects}; signed {b.signed}."
        if self.document == "ledger":
            moves = ", ".join(f"scan {k}={v:+}" for k, v in b.movements)
            return f"Opening {b.opening}; movements {moves}; counted {b.counted}."
        return "Production summary: shift completed; no inspection counts or ledger entries."

    def context(self):
        sop = (
            f"Signed and <= {self.max_rate} defects/1000: release. Unsigned: request signature."
            if self.quality
            else f"Deduplicate scan IDs. Adjust differences up to {self.tolerance}; investigate larger ones."
        )
        if self.document:
            return f"{sop} {self._summary()} {self.message}".strip()
        return f"Plant {self.group}. {sop} Select a source document."

    def apply(self, code):
        if code == "back":
            self.stage = 0
            self.document = self.posted = None
            self.message = ""
        elif self.stage == 0:
            self.document = code
            self.stage = 1
        elif self.stage == 1:
            self.posted = code
            self.message = f"Recorded evidence count {code}. Choose disposition."
            self.stage = 2
        else:
            self.status = code
            self.done = True

    def recommended(self):
        needed = "qa" if self.quality else "ledger"
        if not self.stage:
            return needed
        if self.document != needed:
            return "back"
        evidence = self.batch.defects if self.quality else ledger_units(self.batch)
        if self.stage == 1:
            return evidence
        if self.posted != evidence:
            return "back"
        return disposition(self.batch, self.family, self.max_rate, self.tolerance)

    def verify(self):
        expected = disposition(self.batch, self.family, self.max_rate, self.tolerance)
        source_ok = self.document == ("qa" if self.quality else "ledger")
        evidence = self.batch.defects if self.quality else ledger_units(self.batch)
        issues = []
        if self.done and not source_ok:
            issues.append("missing_primary_evidence")
        if self.status != "pending" and self.status != expected:
            issues.append("incorrect_disposition")
        return verdict(
            self.done,
            {
                "primary_record_used": source_ok,
                "evidence_value": self.posted == evidence,
                "workflow_state": self.status == expected,
            },
            issues,
        )


def from_records(scenario, record):
    """Construct a local episode directly. Use record_scenario for persistence and replay."""
    return Industrial(scenario, record)


def record_scenario(base, raw_record):
    """Bind a validated plant configuration to the allowlisted operational inputs."""
    template = generated_scenario("industrial", base["split"], base["seed"])
    if base != template:
        raise ValueError("Expected a generated industrial scenario template")
    try:
        batch = compile_batch(raw_record)
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete or malformed operational record") from exc
    # The ledger treats transactions as an unordered multiset. Identical repeated
    # scans remain visible evidence but the caller's row order cannot change identity.
    record = {
        "opening": batch.opening,
        "counted": batch.counted,
        "sample": batch.sample,
        "defects": batch.defects,
        "signed": batch.signed,
        "moves": [{"scan": scan, "units": units} for scan, units in sorted(batch.movements)],
    }
    fingerprint = digest(record)
    return {
        **template,
        "id": f"{template['id']}/records/{fingerprint}",
        "source": {"schema": "batch-v1", "sha256": fingerprint, "record": record},
    }


def source_scenario(base, source):
    """Reconstruct a stored record scenario and verify its source lineage."""
    if not isinstance(source, dict) or set(source) != {"schema", "sha256", "record"}:
        raise ValueError("Invalid industrial source descriptor")
    bound = record_scenario(base, source["record"])
    if source != bound["source"]:
        raise ValueError("Operational record differs from its canonical source")
    return bound


def build(scenario):
    if "source" in scenario:
        return Industrial(scenario, scenario["source"]["record"])
    return Industrial(scenario, source_records(scenario["split"], scenario["seed"]))
