"""Submit and independently audit bounded quantitative research programs.

Run 'python -m verirl.domains.research --help' for the file-based interface.
Indices are zero-based. A return at index t is first observable after period t.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

from . import quant

FOLDS = ((61, 121), (121, 181), (181, 241))


def _number(x):
    return (type(x) is int and x.bit_length() <= 1023) or (type(x) is float and math.isfinite(x))


def _compile(node, depth=0):
    """Compile the closed expression grammar. No Python or filesystem operations."""
    if depth > 5 or not isinstance(node, dict):
        raise ValueError("Malformed or too-deep expression")
    if set(node) == {"lag"}:
        lag = node["lag"]
        if type(lag) is not int or not 1 <= lag <= 16:
            raise ValueError("Every return must be lagged by 1..16 periods")
        return lambda series, t: series[t - lag], lag
    if set(node) != {"op", "args"} or node["op"] not in ("sum", "difference", "mean"):
        raise ValueError("Unknown expression")
    args = node["args"]
    if not isinstance(args, list) or not 1 <= len(args) <= 3:
        raise ValueError("Expected one to three operands")
    if node["op"] == "difference" and len(args) != 2:
        raise ValueError("Difference needs two operands")
    children = [_compile(v, depth + 1) for v in args]
    combine = {"sum": sum, "difference": lambda x: x[0] - x[1], "mean": fmean}[node["op"]]
    return (
        lambda series, t: combine([f(series, t) for f, _ in children]),
        max(lag for _, lag in children),
    )


def _sha(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def execute(program, split, seed):
    """Execute a submitted program on a synthetic market and return its evidence."""
    series, _ = quant.market(split, seed)
    if not isinstance(program, dict) or set(program) != {
        "feature",
        "direction",
        "folds",
        "fee_bp",
        "hac_lags",
    }:
        raise ValueError("Expected feature, direction, folds, fee_bp and hac_lags")
    feature, warmup = _compile(program["feature"])
    direction, fee = program["direction"], program["fee_bp"]
    if direction not in ("reversal", "momentum") or not _number(fee) or not 0 <= fee <= 20:
        raise ValueError("Unsupported signal direction or transaction fee")
    lag = program["hac_lags"]
    if type(lag) is not int or not 0 <= lag <= 12:
        raise ValueError("HAC lag must be an integer from 0 to 12")
    folds = program["folds"]
    if not isinstance(folds, list) or not 1 <= len(folds) <= 8:
        raise ValueError("Expected one to eight folds")
    scores, evidence = [], []
    last_end = 0
    sign = -1 if direction == "reversal" else 1
    for fold in folds:
        if not isinstance(fold, list) or len(fold) != 3 or any(type(x) is not int for x in fold):
            raise ValueError(
                "A fold is [exclusive calibration end, first evaluation, exclusive end]"
            )
        fit_end, start, end = fold
        if not (warmup < fit_end <= start < end <= len(series)) or start < last_end:
            raise ValueError("Invalid chronology, overlap or empty calibration")
        threshold = median(abs(feature(series, i)) for i in range(warmup, fit_end))
        pnl = []
        holdings, positions = 0, []
        for t in range(start, end):
            signal = feature(series, t)
            target = sign * (1 if signal > 0 else -1) if abs(signal) > threshold else 0
            pnl.append(target * series[t] - fee * abs(target - holdings))
            positions.append(target)
            holdings = target
        pnl[-1] -= abs(holdings) * fee
        scores.extend(pnl)
        evidence.append(
            {
                "start": start,
                "end": end,
                "fit_end": fit_end,
                "threshold": threshold,
                "positions": positions,
                "mean_bp": fmean(pnl),
            }
        )
        last_end = end
    n = len(scores)
    if n <= lag + 1:
        raise ValueError("Too few returns for requested HAC horizon")
    avg = fmean(scores)
    residual = [p - avg for p in scores]
    variance = fmean(x * x for x in residual)
    for k in range(1, lag + 1):
        variance += (
            2 * (1 - k / (lag + 1)) * sum(residual[i] * residual[i - k] for i in range(k, n)) / n
        )
    margin = 1.96 * math.sqrt(max(0, variance) / n)
    finding = "positive" if avg > margin else "negative" if avg < -margin else "uncertain"
    return {
        "dataset_sha256": _sha(list(series)),
        "program_sha256": _sha(program),
        "folds": evidence,
        "samples": n,
        "mean_bp": avg,
        "lower_bp": avg - margin,
        "upper_bp": avg + margin,
        "finding": finding,
    }


def audit(program, report, split, seed):
    """Check submitted evidence against the predeclared mean-reversion benchmark.

    The evaluator derives positions from the benchmark hypothesis and the raw
    time series. Its numerical oracle uses the separate domain implementation.
    """
    try:
        submitted = execute(program, split, seed)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return {"success": False, "violations": [f"program: {error}"]}
    if not isinstance(report, dict):
        return {"success": False, "violations": ["report_schema"]}
    market, fee = quant.market(split, seed)
    horizon = 1 if quant.family(split, seed) == "overnight-reversal" else 3
    issues = []
    if (
        program["folds"] != [[start, start, end] for start, end in FOLDS]
        or program["fee_bp"] != fee
        or program["direction"] != "reversal"
        or program["hac_lags"] != 4
    ):
        issues.append("benchmark_protocol")
    feature, warmup = _compile(program["feature"])
    if warmup != horizon or any(
        not math.isclose(
            feature(market, t), sum(market[t - horizon : t]), rel_tol=1e-11, abs_tol=1e-11
        )
        for t in range(horizon, len(market))
    ):
        issues.append("hypothesis_alignment")
    if not _matches_execution(report, submitted):
        issues.append("execution_evidence")
    expected = quant.backtest(market, horizon, fee)
    for name in ("mean_bp", "lower_bp", "upper_bp"):
        value = report.get(name)
        if not _number(value) or not math.isclose(
            value, getattr(expected, name), rel_tol=1e-10, abs_tol=1e-10
        ):
            issues.append(f"incorrect_{name}")
    if (
        report.get("finding") != expected.finding()
        or report.get("samples") != expected.observations
    ):
        issues.append("unsupported_conclusion")
    return {"success": not issues, "violations": issues}


def _matches_execution(value, expected):
    """Keep identities, positions and schema exact; allow numerical roundoff in estimates."""
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() == expected.keys()
            and all(_matches_execution(value[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(_matches_execution(x, y) for x, y in zip(value, expected))
        )
    if isinstance(expected, float):
        return _number(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
    return type(value) is type(expected) and value == expected


def _load(path):
    with Path(path).open("rb") as src:
        raw = src.read(131073)
    if len(raw) > 131072:
        raise ValueError("Research files must be at most 128 KiB")
    return json.loads(raw.decode("utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "audit"))
    parser.add_argument("--split", choices=tuple(quant.MARKETS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--report", help="Submission JSON file for audit; output file for run")
    args = parser.parse_args()
    try:
        if (
            args.command == "run"
            and args.report
            and Path(args.program).resolve() == Path(args.report).resolve()
        ):
            parser.error("the evidence output must be separate from the source program")
        program = _load(args.program)
        if args.command == "run":
            result = execute(program, args.split, args.seed)
        else:
            if not args.report:
                parser.error("audit requires --report")
            result = audit(program, _load(args.report), args.split, args.seed)
        rendered = json.dumps(result, indent=2, allow_nan=False)
        if args.command == "run" and args.report:
            Path(args.report).write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
    except (ValueError, TypeError, KeyError, OverflowError, OSError, RecursionError) as error:
        parser.exit(2, f"{error}\n")
    if args.command == "audit" and not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
