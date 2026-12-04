"""Review, stage, test and submit source edits to a bounded defensive fixture."""

import random
from functools import cache

from verirl.fixtures.audit import observations
from verirl.fixtures.catalog import CASES, CONTRACTS, LANGUAGES, SPLITS, edit, oracle


def family(split, seed):
    return SPLITS[split][seed % 2]


def group(split, seed):
    return f"source/{family(split, seed)}"


@cache
def regressions(contract, language, index):
    return tuple(
        i
        for i, (actual, required) in enumerate(
            zip(observations(contract, language, index), oracle(contract), strict=True)
        )
        if actual != required
    )


class Episode:
    def __init__(self, scenario):
        seed, split = scenario["seed"], scenario["split"]
        self.contract = family(split, seed)
        self.language = LANGUAGES[(seed // 2) % 3]
        self.rng = random.Random(f"software-1:{split}:{seed}")
        self.original = self.rng.randrange(1, 4)
        self.current = self.original
        self.case = self.rng.choice(regressions(self.contract, self.language, self.original))
        self.phase = "stage"
        self.done = False
        self.submitted = False
        self.tested = False
        self.passed = False
        self.steps = 0
        self.log = "A public regression failed on the original source."
        self._refresh()

    def _refresh(self):
        if self.done:
            self.menu = []
        elif self.phase == "stage":
            self.menu = [("edit", i) for i in range(4) if i != self.current]
            if self.steps:
                self.menu.append(("keep", 0))
        else:
            self.menu = [("test", 0), ("revise", 0), ("submit", 0)]
        self.rng.shuffle(self.menu)

    def _label(self, action):
        name, index = action
        if name == "edit":
            return "Stage " + edit(self.contract, self.language, index)
        return {
            "test": "Run public regression",
            "revise": "Choose another edit",
            "keep": "Keep current revision",
            "submit": "Submit current revision",
        }[name]

    def observe(self):
        x, k = CASES[self.case]
        return {
            "instruction": f"{CONTRACTS[self.contract].description} Stage a repair, run the public regression, then submit.",
            "context": (
                f"{self.language} compute(x,k): {edit(self.contract, self.language, self.current)}\n"
                f"Public regression x={x}, k={k}, expected {oracle(self.contract)[self.case]}. "
                f"{self.log} Actions left: {8 - self.steps}."
            ),
            "actions": [self._label(action) for action in self.menu],
        }

    def step(self, index):
        if self.done:
            raise ValueError("Episode ended")
        if type(index) is not int or not 0 <= index < len(self.menu):
            raise ValueError("Invalid software action index")
        action, candidate = self.menu[index]
        self.steps += 1
        if action == "edit":
            self.current = candidate
            self.tested = self.passed = False
            self.phase = "check"
            self.log = "Edit staged; this revision has no public test result."
        elif action == "test":
            actual = observations(self.contract, self.language, self.current)[self.case]
            self.tested = True
            self.passed = actual == oracle(self.contract)[self.case]
            self.log = f"Public test {'passed' if self.passed else 'failed'}; observed {actual}."
        elif action == "revise":
            self.phase = "stage"
            self.log = "Select a replacement."
        elif action == "keep":
            self.phase = "check"
            self.log = "Revision unchanged."
        elif action == "submit":
            self.submitted = self.done = True
            self.log = "Revision submitted."
        self.done = self.done or self.steps >= 8
        self._refresh()

    def reference(self):
        """Privileged oracle for data generation, separate from observations."""
        if self.phase == "stage":
            target = next(i for i in range(4) if not regressions(self.contract, self.language, i))
            desired = ("keep", 0) if target == self.current else ("edit", target)
        elif not self.tested:
            desired = ("test", 0)
        elif regressions(self.contract, self.language, self.current):
            desired = ("revise", 0)
        else:
            desired = ("submit", 0)
        return self.menu.index(desired)

    def verify(self):
        clean = not regressions(self.contract, self.language, self.current)
        checks = {
            "patch_passes_contract": float(clean),
            "current_revision_public_test": float(self.tested and self.passed),
            "submitted": float(self.submitted),
        }
        violations = []
        if self.submitted and not self.passed:
            violations.append("missing_passing_test_on_revision")
        if self.submitted and not clean:
            violations.append("contract_regression")
        if self.done and not self.submitted:
            violations.append("action_budget")
        success = all(checks.values())
        return {
            "success": success,
            "reward": float(success) if self.submitted else 0.0,
            "violations": violations,
            "components": checks,
        }


def build(scenario):
    return Episode(scenario)
