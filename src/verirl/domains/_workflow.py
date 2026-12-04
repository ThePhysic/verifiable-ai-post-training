"""Bounded tool menus shared by the three record-driven simulations."""

from random import Random


class Workflow:
    def __init__(self, scenario):
        self.seed = scenario["seed"]
        self.split = scenario["split"]
        self.family = scenario["family"]
        self.group = scenario["group"]
        self.stage = 0
        self.turn = 0
        self.done = False
        self.events = []

    def _menu(self):
        options = list(self.options())
        Random(f"{type(self).__name__}:{self.split}:{self.seed}:{self.turn}").shuffle(options)
        return options

    def observe(self):
        return {
            "instruction": self.instruction,
            "context": self.context(),
            "actions": [] if self.done else [label for _, label in self._menu()],
        }

    def step(self, index):
        if self.done:
            raise ValueError("Episode has terminated")
        options = self._menu()
        if type(index) is not int or not 0 <= index < len(options):
            raise ValueError("Invalid tool index")
        code, _ = options[index]
        self.events.append(code)
        self.turn += 1
        self.apply(code)
        if self.turn >= 8:
            self.done = True

    def reference(self):
        wanted = self.recommended()
        return next(i for i, (code, _) in enumerate(self._menu()) if code == wanted)


def verdict(done, checks, violations):
    components = {name: float(ok) for name, ok in checks.items()}
    success = done and all(checks.values()) and not violations
    reward = sum(components.values()) / len(checks)
    if violations or not done:
        reward = min(0.5, reward)
    return {
        "success": bool(success),
        "reward": reward,
        "components": components,
        "violations": list(violations),
    }
