"""Finite, project-authored source edits. Only bounded integer arithmetic is exposed."""

import hashlib
import json
from dataclasses import dataclass
from functools import cache

LANGUAGES = ("python", "c", "cpp")
SPLITS = {
    "train": ("reservation", "surplus"),
    "validation": ("quota", "shortage"),
    "test": ("tolerance", "packing"),
}
# The signed input and positive limit ranges define the entire public contract.
CASES = tuple((x, k) for k in range(1, 10) for x in range(-24, 25))


@dataclass(frozen=True)
class Contract:
    description: str
    # Each replacement is a conditional return (condition, true value, false value).
    replacements: tuple[tuple[str, str, str], ...]


CONTRACTS = {
    "reservation": Contract(
        "Return 1 if a request x is between zero and capacity k inclusive, else 0.",
        (
            ("x >= 0 && x <= k", "1", "0"),
            ("x >= 0 && x < k", "1", "0"),
            ("x <= k", "1", "0"),
            ("x > 0 && x <= k", "1", "0"),
        ),
    ),
    "surplus": Contract(
        "Return the positive surplus of supply x above quota k, else zero.",
        (
            ("x > k", "x - k", "0"),
            ("x > k", "x", "0"),
            ("x > k", "x - k", "k"),
            ("x > k", "x - k - 1", "0"),
        ),
    ),
    "quota": Contract(
        "Return the smaller of demand x and quota k. Negative demand is an error, signaled by -1.",
        (
            ("x < 0", "-1", "min(x,k)"),
            ("x <= 0", "-1", "min(x,k)"),
            ("x < 0", "0", "min(x,k)"),
            ("x < 0", "-1", "min(x,k + 1)"),
        ),
    ),
    "shortage": Contract(
        "Return the number of units missing from target k given signed balance x, floored at zero.",
        (
            ("x < k", "k - x", "0"),
            ("x < k", "k", "0"),
            ("x < k", "k - x", "x"),
            ("x < k", "k - x + 1", "0"),
        ),
    ),
    "tolerance": Contract(
        "Return 1 if signed measurement x is within the inclusive interval [-k,k], else 0.",
        (
            ("x >= -k && x <= k", "1", "0"),
            ("x > -k && x < k", "1", "0"),
            ("x <= k", "1", "0"),
            ("x >= -k", "1", "0"),
        ),
    ),
    "packing": Contract(
        "For a positive count x return the number of boxes of capacity k needed. Return zero for x <= 0.",
        (
            ("x > 0", "(x + k - 1) / k", "0"),
            ("x > 0", "x / k", "0"),
            ("x > 0", "(x + k) / k", "0"),
            ("x > 0", "(x + k - 1) / k", "1"),
        ),
    ),
}


def expected(contract, x, k):
    """Independent specification used only by the host verifier."""
    if contract == "reservation":
        return int(x in range(k + 1))
    if contract == "surplus":
        return max(0, x - k)
    if contract == "quota":
        return -1 if x < 0 else min(x, k)
    if contract == "shortage":
        return max(0, k - x)
    if contract == "tolerance":
        return int(abs(x) <= k)
    if contract == "packing":
        boxes, partial = divmod(max(x, 0), k)
        return boxes + bool(partial)
    raise ValueError("Unknown contract")


def edit(contract, language, index):
    condition, ok, other = CONTRACTS[contract].replacements[index]
    if language == "python":
        return f"return {ok} if {condition} else {other}".replace("&&", "and").replace(
            " / ", " // "
        )
    if language not in ("c", "cpp"):
        raise ValueError("Unknown language")
    return f"return ({condition}) ? {ok} : {other};"


def source(contract, language, index):
    body = edit(contract, language, index)
    if language == "python":
        return (
            f"import sys\ndef compute(x, k):\n    {body}\n"
            "for line in sys.stdin:\n    x,k=map(int,line.split())\n    print(compute(x,k))\n"
        )
    minimum = "#define min(a,b) ((a) < (b) ? (a) : (b))\n"
    if language == "cpp":
        return (
            "#include <algorithm>\n#include <iostream>\nusing std::min;\n"
            f"int compute(int x, int k) {{ {body} }}\n"
            "int main(){int x,k; while(std::cin>>x>>k) std::cout<<compute(x,k)<<'\\n';}\n"
        )
    return (
        "#include <stdio.h>\n" + minimum + f"int compute(int x, int k) {{ {body} }}\n"
        'int main(void){int x,k; while(scanf("%d %d",&x,&k)==2) printf("%d\\n",compute(x,k));}\n'
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@cache
def oracle(contract):
    return tuple(expected(contract, *case) for case in CASES)
