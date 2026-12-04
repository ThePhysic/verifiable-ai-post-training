"""Walk-forward research on seeded synthetic close-to-close returns in basis points."""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt
from random import Random
from statistics import fmean, median

from ._workflow import Workflow, verdict

# Different innovation scales and execution costs induce distinct research conditions.
MARKETS = {
    "train": (("A", 9, 1), ("B", 17, 2)),
    "validation": (("C", 14, 2),),
    "test": (("D", 22, 3), ("E", 11, 2)),
}


def group(split, seed):
    markets = MARKETS[split]
    return markets[seed % len(markets)][0]


def family(split, seed):
    return ("overnight-reversal", "three-close-reversal")[(seed // 2) % 2]


@lru_cache(maxsize=512)
def market(split, seed):
    _, sigma, fee = MARKETS[split][seed % len(MARKETS[split])]
    rng = Random(f"market-v1:{split}:{seed}")
    persistence = rng.choice((-0.84, -0.68, -0.20, 0.08, 0.38))
    returns = [0.0]
    for _ in range(240):
        returns.append(persistence * returns[-1] + rng.gauss(0, sigma))
    return tuple(returns), fee


@dataclass(frozen=True)
class Result:
    mean_bp: float
    lower_bp: float
    upper_bp: float
    folds: tuple
    observations: int
    turnover: int

    def finding(self):
        if self.lower_bp > 0:
            return "positive"
        if self.upper_bp < 0:
            return "negative"
        return "uncertain"


@lru_cache(maxsize=1024)
def backtest(returns, horizon, fee_bp, scheme="forward", contemporaneous=False):
    """Re-estimate the signal threshold from closed observations at each fold."""
    scores, fold_means = [], []
    turnovers = 0
    for start in (61, 121, 181):
        calibration_end = len(returns) if scheme == "pooled" else start
        history = [abs(sum(returns[t - horizon : t])) for t in range(horizon, calibration_end)]
        threshold = median(history)
        previous = 0
        fold = []
        for t in range(start, start + 60):
            signal = returns[t] if contemporaneous else sum(returns[t - horizon : t])
            position = (-1 if signal > 0 else 1) if abs(signal) > threshold else 0
            traded = abs(position - previous)
            fold.append(position * returns[t] - fee_bp * traded)
            turnovers += traded
            previous = position
        # Each fold starts and ends flat, including the final closing cost.
        fold[-1] -= abs(previous) * fee_bp
        turnovers += abs(previous)
        scores.extend(fold)
        fold_means.append(fmean(fold))
    mean = fmean(scores)
    n = len(scores)
    residual = [x - mean for x in scores]
    variance = sum(x * x for x in residual) / n
    # Bartlett HAC estimator with a fixed prespecified lag of four.
    for lag in range(1, 5):
        covariance = sum(a * b for a, b in zip(residual[lag:], residual)) / n
        variance += 2 * (1 - lag / 5) * covariance
    margin = 1.96 * sqrt(max(0, variance) / n)
    return Result(mean, mean - margin, mean + margin, tuple(fold_means), n, turnovers)


class Quant(Workflow):
    def __init__(self, scenario):
        super().__init__(scenario)
        self.series, self.fee = market(self.split, self.seed)
        self.horizon = 1 if self.family == "overnight-reversal" else 3
        self.instruction = (
            f"Test {self.horizon}-close mean reversion, net of fees. "
            "Use walk-forward folds and report the interval-based finding."
        )
        self.feature = self.scheme = self.report = None
        self.result = None

    def options(self):
        if self.stage == 0:
            return [(1, "Lag one close"), (3, "Lag three closes"), (0, "Use same-period return")]
        if self.stage == 1:
            return [
                ("forward", "Fit on past; charge fees"),
                ("pooled", "Fit on all dates"),
                ("gross", "Run gross of fees"),
                ("reset", "Reselect feature"),
            ]
        return [
            ("positive", "Evidence for positive net return"),
            ("negative", "Evidence for negative net return"),
            ("uncertain", "Interval includes zero"),
            ("reset", "Revise research design"),
        ]

    def context(self):
        if self.stage == 0:
            return f"Market {self.group}; 241 synthetic returns. Fee {self.fee} bp per unit traded."
        if self.stage == 1:
            return f"Feature lag {self.feature}. Choose calibration and cost treatment."
        r = self.result
        return (
            f"Lag {self.feature}; method {self.scheme}. Net statistic {r.mean_bp:.6g} bp; "
            f"95% HAC interval [{r.lower_bp:.6g},{r.upper_bp:.6g}]; "
            f"fold means {', '.join(format(x, '.3g') for x in r.folds)} bp."
        )

    def apply(self, code):
        if code == "reset":
            self.stage = 0
            self.feature = self.scheme = self.result = None
        elif self.stage == 0:
            self.feature = code
            self.stage = 1
        elif self.stage == 1:
            self.scheme = code
            fee = 0 if code == "gross" else self.fee
            if self.feature:
                self.result = backtest(self.series, self.feature, fee, code)
            else:
                # Deliberately invalid timing in the candidate pipeline; rejected by audit.
                self.result = backtest_with_same_period(self.series, fee, code)
            self.stage = 2
        else:
            self.report = code
            self.done = True

    def recommended(self):
        if self.stage == 0:
            return self.horizon
        if self.stage == 1:
            return "forward" if self.feature == self.horizon else "reset"
        if self.feature != self.horizon or self.scheme != "forward":
            return "reset"
        return self.result.finding()

    def verify(self):
        expected = backtest(self.series, self.horizon, self.fee)
        issues = []
        if self.feature == 0 or self.scheme == "pooled":
            issues.append("temporal_leakage")
        if self.scheme == "gross":
            issues.append("fees_omitted")
        return verdict(
            self.done,
            {
                "specified_feature": self.feature == self.horizon,
                "walk_forward_net": self.scheme == "forward",
                "reproducible_result": self.result == expected,
                "supported_finding": self.report == expected.finding(),
            },
            issues,
        )


@lru_cache(maxsize=256)
def backtest_with_same_period(series, fee, scheme):
    # Encode a same-period measurement as the signal for its own return. The
    # feature alignment is invalid by construction. Compute that counterfactual
    # exactly with the same estimator as the normal path.
    return backtest(series, 1, fee, scheme, contemporaneous=True)


def build(scenario):
    return Quant(scenario)
