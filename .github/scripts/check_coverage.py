#!/usr/bin/env python3
"""Compare a coverage.json report against the committed baseline.

Fails (non-zero exit) if:
  * aggregate ("TOTAL") coverage drops below MIN_TOTAL_PERCENT, or
  * any module that the baseline recorded as tested (percent_covered > 0)
    regresses below its baseline percentage.

Usage:
    python check_coverage.py <current-coverage.json> <baseline.json>
"""

from __future__ import annotations

import json
import sys

MIN_TOTAL_PERCENT = 70.0
REGRESSION_EPSILON = 0.01


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <current-coverage.json> <baseline.json>", file=sys.stderr)
        return 2

    with open(argv[1], encoding="utf-8") as fh:
        current = json.load(fh)
    with open(argv[2], encoding="utf-8") as fh:
        baseline = json.load(fh)

    failures: list[str] = []

    total_percent = current["totals"]["percent_covered"]
    if total_percent < MIN_TOTAL_PERCENT:
        failures.append(
            f"Aggregate coverage {total_percent:.2f}% is below the required "
            f"minimum of {MIN_TOTAL_PERCENT:.2f}%."
        )
    else:
        print(f"Aggregate coverage {total_percent:.2f}% >= {MIN_TOTAL_PERCENT:.2f}% minimum.")

    current_files = {_normalize(k): v for k, v in current["files"].items()}
    baseline_files = {_normalize(k): v for k, v in baseline["files"].items()}

    for path, baseline_percent in baseline_files.items():
        if baseline_percent <= 0:
            continue  # module was not exercised at baseline time; nothing to protect.

        current_entry = current_files.get(path)
        if current_entry is None:
            print(f"NOTE: baseline module '{path}' is absent from the current report (skipped).")
            continue

        current_percent = current_entry["summary"]["percent_covered"]
        if current_percent + REGRESSION_EPSILON < baseline_percent:
            failures.append(
                f"Coverage regression in '{path}': {current_percent:.2f}% "
                f"< baseline {baseline_percent:.2f}%."
            )
        else:
            print(f"OK '{path}': {current_percent:.2f}% >= baseline {baseline_percent:.2f}%.")

    if failures:
        print("\nCoverage check FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print("\nCoverage check passed: no regressions, aggregate above minimum.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
