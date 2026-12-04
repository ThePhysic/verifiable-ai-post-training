"""Run a user-defined domain through the existing registry and trajectory runtime."""

from verirl.core import register, replay, run_episode, scenario

LIMITS = {"train": (10, 15), "validation": (12, 18), "test": (14, 22)}


def group(split, seed):
    return f"depot-{LIMITS[split][0]}"


def family(split, seed):
    return "parcel-routing"


class Parcel:
    def __init__(self, spec):
        small, large = LIMITS[spec["split"]]
        self.capacities = [small, large]
        self.weight = 1 + spec["seed"] % (large + 4)
        self.selected = None
        self.done = False

    def observe(self):
        return {
            "instruction": "Choose the smallest container that fits, or hold the parcel.",
            "context": f"Parcel weighs {self.weight} kg.",
            "actions": [f"Use {capacity} kg bin" for capacity in self.capacities] + ["Hold"],
        }

    def step(self, index):
        if self.done or type(index) is not int or not 0 <= index <= 2:
            raise ValueError("invalid dispatch")
        self.selected = self.capacities[index] if index < 2 else None
        self.done = True

    def reference(self):
        return next((i for i, c in enumerate(self.capacities) if c >= self.weight), 2)

    def verify(self):
        eligible = [c for c in self.capacities if c >= self.weight]
        correct = self.done and self.selected == min(eligible, default=None)
        return {
            "success": correct,
            "reward": float(correct),
            "components": {"route": float(correct)},
            "violations": [] if correct else ["routing"],
        }


build = Parcel


if __name__ == "__main__":
    register("parcel", __name__)
    trace = run_episode(scenario("parcel", "validation", 16))
    assert replay(trace)
    print(trace["steps"], trace["outcome"])
