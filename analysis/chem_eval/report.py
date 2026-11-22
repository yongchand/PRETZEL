"""Printing helpers, and the one number every report has to lead with.

Both evaluators open with the ground-truth control: the identical check, run on the
depositions. That is not decoration. A geometry band is a claim, and the only evidence that
the claim is calibrated is that structures which are known-good satisfy it. A validator
whose ground-truth column reads 78% has not found that a quarter of the PDB is wrong; it
has found that its own band is too tight, and every number it prints about a model is
measuring the band instead of the model.

``control_banner`` therefore prints the pass rate, and prints it as a verdict rather than a
statistic, so a miscalibrated run cannot be quietly read past.
"""
from __future__ import annotations

import sys

__all__ = ["log", "rule", "pct", "control_banner", "CONTROL_PASS"]

#: The control must be exactly this. A measurement is valid when it lands inside its
#: reference band **or** reproduces the deposited value, and a deposition is its own
#: reference -- so anything short of 100% is not a loose crystal structure, it is a bug in
#: this code: a measurement whose reference was lost, a band lookup that returned the wrong
#: class, a residue matched to itself incorrectly. Treat a failure here as a defect to find,
#: not a threshold to lower.
CONTROL_PASS = 1.0


def log(msg: str = "") -> None:
    print(msg, flush=True)


def rule(char: str = "=", width: int = 92, indent: str = "") -> None:
    print(indent + char * width, flush=True)


def pct(n: int, d: int) -> str:
    return "  n/a" if not d else f"{100 * n / d:5.1f}%"


def control_banner(title: str, passed: int, total: int, detail: list[str] | None = None,
                   stream=sys.stdout) -> bool:
    """Print the ground-truth control. Returns whether it passed, which it must."""
    ok = bool(total) and passed >= total
    print(f"\nGROUND-TRUTH CONTROL — {title}", file=stream)
    rule("-", 92)
    if not total:
        print("  nothing to check.", file=stream)
        return False
    print(f"  {passed:,} of {total:,} deposited measurements "
          f"({100 * passed / total:.1f}%) are valid.", file=stream)
    if ok:
        print("  Every deposited measurement passes, which is what it must do: a "
              "measurement is valid when\n  it lands inside its reference band OR "
              "reproduces the deposition, and a deposition is its\n  own reference. So a "
              "model is never marked wrong for agreeing with the structure it was\n  asked "
              "to predict -- not on 8TOR's declared 1.33 Å C-S bond, and not on the chains "
              "whose\n  amides refine at 1.45 Å.", file=stream)
    else:
        print(f"  CONTROL FAILED, AND THAT IS A BUG IN THIS CODE. A deposition is its own "
              f"reference, so it\n  cannot fail the agreement clause; the only ways to get "
              f"here are a lost reference value, a\n  band lookup that returned the wrong "
              f"class, or a mismatched residue. Find the {total - passed:,} failing\n  "
              f"measurement(s) in the TSV before reading anything below -- do not widen a "
              f"band to hide it.", file=stream)
    for line in detail or []:
        print(f"    {line}", file=stream)
    return ok
