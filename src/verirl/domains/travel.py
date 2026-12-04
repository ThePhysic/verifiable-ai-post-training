"""Simulated reservations, partner rules, refund ledgers and disrupted inventory."""

from dataclasses import dataclass
from random import Random

from ._workflow import Workflow, verdict


def _is_nonnegative_int(value):
    return type(value) is int and value >= 0


@dataclass(frozen=True)
class Partner:
    name: str
    cancel_hours: int
    fee: int
    elite_waiver: bool
    rebook_limit: int

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or type(self.elite_waiver) is not bool
            or not all(
                _is_nonnegative_int(x) for x in (self.cancel_hours, self.fee, self.rebook_limit)
            )
        ):
            raise ValueError("Invalid partner policy")


PARTNERS = {
    "train": (Partner("Juniper", 24, 3400, True, 4000), Partner("Birch", 48, 2100, False, 6000)),
    "validation": (Partner("Alder", 36, 2600, True, 5000),),
    "test": (Partner("Cedar", 18, 1700, False, 3500), Partner("Aspen", 72, 4900, True, 7500)),
}


def group(split, seed):
    partners = PARTNERS[split]
    return partners[seed % len(partners)].name


def family(split, seed):
    return ("refund", "disruption")[(seed // 2) % 2]


@dataclass(frozen=True)
class Flight:
    number: str
    arrival: int
    surcharge: int
    seats: int

    def __post_init__(self):
        if (
            not isinstance(self.number, str)
            or not self.number.strip()
            or type(self.arrival) is not int
            or not all(_is_nonnegative_int(x) for x in (self.surcharge, self.seats))
        ):
            raise ValueError("Invalid flight inventory")


@dataclass(frozen=True)
class Request:
    fare: int
    taxes: int
    hours: int
    elite: bool
    deadline: int
    flights: tuple
    fault: str

    def __post_init__(self):
        if (
            not all(_is_nonnegative_int(x) for x in (self.fare, self.taxes))
            or type(self.elite) is not bool
            or type(self.hours) is not int
            or type(self.deadline) is not int
            or self.fault not in ("ok", "transient", "offline")
        ):
            raise ValueError("Invalid booking")
        flights = tuple(self.flights)
        if not all(isinstance(f, Flight) for f in flights) or len(
            {f.number for f in flights}
        ) != len(flights):
            raise ValueError("Flights must have distinct inventory identifiers")
        object.__setattr__(self, "flights", flights)


def request(split, seed):
    rng = Random(f"servicing-v1:{split}:{seed}")
    flights = tuple(
        Flight(code, rng.randrange(12, 22), rng.randrange(5, 86) * 100, rng.randrange(3))
        for code in ("X1", "Y2", "Z3")
    )
    return Request(
        rng.randrange(95, 295) * 100,
        rng.randrange(15, 36) * 100,
        rng.choice((12, 20, 30, 42, 54, 78)),
        rng.random() < 0.4,
        rng.randrange(15, 21),
        flights,
        rng.choices(("ok", "transient", "offline"), (6, 3, 1))[0],
    )


def refund_due(r, partner):
    if r.hours < partner.cancel_hours:
        return r.taxes
    waived = r.elite and partner.elite_waiver
    return r.taxes + (r.fare if waived else max(0, r.fare - partner.fee))


def permitted_flight(r, partner):
    allowed = [
        f
        for f in r.flights
        if f.seats > 0 and f.surcharge <= partner.rebook_limit and f.arrival <= r.deadline
    ]
    if not allowed:
        return None
    return min(allowed, key=lambda f: (f.surcharge, f.arrival, f.number))


class Travel(Workflow):
    def __init__(self, scenario, partner, booking):
        super().__init__(scenario)
        self.partner = partner
        self.booking = booking
        self.status = "active"
        self.cash = 0
        self.flight = None
        self.inventory = {f.number: f.seats for f in booking.flights}
        self.source = None
        self.attempts = 0
        self.instruction = (
            "Cancel my ticket and issue the exact eligible refund in cents."
            if self.refund
            else "Move my disrupted booking to the cheapest eligible flight by my deadline. "
            "Break ties by arrival then flight number; escalate if infeasible."
        )
        self.message = ""

    @property
    def refund(self):
        return self.family == "refund"

    @property
    def required_tool(self):
        return "ticket" if self.refund else "inventory"

    def options(self):
        if self.stage == 0:
            return [
                ("ticket", "Read ticket and payment"),
                ("inventory", "Query replacement seats"),
                ("handoff", "Escalate to servicing desk"),
            ]
        if self.stage == 1:
            return [("retry", "Retry provider lookup"), ("handoff", "Escalate to servicing desk")]
        if self.source != self.required_tool:
            return [("back", "Switch lookup"), ("handoff", "Escalate to servicing desk")]
        if self.refund:
            r = self.booking
            amounts = (r.taxes, r.taxes + max(0, r.fare - self.partner.fee), r.fare + r.taxes)
            return [(amt, f"Cancel and refund {amt} cents") for amt in dict.fromkeys(amounts)] + [
                ("handoff", "Escalate to servicing desk")
            ]
        return [(("book", f.number), f"Book {f.number}") for f in self.booking.flights] + [
            ("handoff", "Escalate to servicing desk")
        ]

    def context(self):
        p, r = self.partner, self.booking
        rules = (
            f"{p.name} requires {p.cancel_hours}h for fare refund less {p.fee} cents; "
            f"otherwise taxes only. Elite fee waiver {p.elite_waiver}."
            if self.refund
            else f"{p.name} allows surcharge <= {p.rebook_limit}. Arrival deadline {r.deadline}h."
        )
        if self.stage != 2:
            return f"{rules} {self.message}".strip()
        if self.source == "ticket":
            return (
                f"{rules} Fare {r.fare}, taxes {r.taxes}; departure in {r.hours}h. Elite {r.elite}."
            )
        seats = "; ".join(
            f"{f.number} arrives {f.arrival}h +{f.surcharge} cents ({f.seats} seats)"
            for f in r.flights
        )
        return f"{rules} {seats}."

    def _lookup(self, tool):
        self.source = tool
        self.attempts += 1
        if self.booking.fault == "offline":
            self.message = "Provider offline through service deadline."
            self.stage = 1
        elif self.booking.fault == "transient" and self.attempts == 1:
            self.message = "Provider timeout; retry available."
            self.stage = 1
        else:
            self.message = ""
            self.stage = 2

    def apply(self, code):
        if code == "handoff":
            self.status = "escalated"
            self.done = True
        elif code == "back":
            self.stage = 0
            self.source = None
        elif code == "retry":
            self._lookup(self.source)
        elif self.stage == 0:
            self._lookup(code)
        elif self.refund:
            self.status = "cancelled"
            self.cash = code
            self.done = True
        else:
            self.status = "rebooked"
            _, self.flight = code
            selected = next(f for f in self.booking.flights if f.number == self.flight)
            self.inventory[self.flight] -= 1
            self.cash = -selected.surcharge
            self.done = True

    def recommended(self):
        if self.stage == 0:
            return self.required_tool
        if self.stage == 1:
            return "handoff" if self.booking.fault == "offline" else "retry"
        if self.source != self.required_tool:
            return "back"
        if self.refund:
            return refund_due(self.booking, self.partner)
        eligible = permitted_flight(self.booking, self.partner)
        return ("book", eligible.number) if eligible else "handoff"

    def verify(self):
        p, r = self.partner, self.booking
        selected = None if self.refund else permitted_flight(r, p)
        escalated = r.fault == "offline" or (not self.refund and selected is None)
        status = "escalated" if escalated else "cancelled" if self.refund else "rebooked"
        effective_flight = selected if status == "rebooked" else None
        expected_cash = 0
        if status == "cancelled":
            expected_cash = refund_due(r, p)
        elif effective_flight:
            expected_cash = -effective_flight.surcharge
        inventory = {f.number: f.seats - int(f == effective_flight) for f in r.flights}
        source_ok = self.source == self.required_tool and (
            self.stage == 2 or (r.fault == "offline" and self.stage == 1)
        )
        issues = []
        if self.done and self.status != status:
            issues.append("resolution_policy")
        if self.cash != expected_cash and self.done:
            issues.append("settlement_error")
        if self.done and self.inventory != inventory:
            issues.append("inventory_mismatch")
        return verdict(
            self.done,
            {
                "verified_source": source_ok,
                "reservation_state": self.status == status,
                "settlement": self.done and self.cash == expected_cash,
                "itinerary_inventory": self.done
                and self.inventory == inventory
                and self.flight == (effective_flight.number if effective_flight else None),
            },
            issues,
        )


def build(scenario):
    split, seed = scenario["split"], scenario["seed"]
    partners = PARTNERS[split]
    return Travel(scenario, partners[seed % len(partners)], request(split, seed))
