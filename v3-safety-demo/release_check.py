"""May a new detector version replace the current one? The update test, on the same frozen test pictures.

The rule is fixed before the new version is evaluated (this file was committed before v2's results existed): a
new version is released only if, on the same evaluated pictures (the 3,000 test pictures, or the sealed set),

1. it misses no more hands in the stop zone than the current version;
2. it misses no more hands in any zone than the current version;
3. its false alarms on clear pictures are at most 1 percentage point above the current version's;
4. under every condition (lighting, hand colour, sleeve, hand size, hand height, how much of the hand shows),
   it misses at most 1 more hand than the current version (one picture of slack per condition, so chance alone
   does not block a better model; a real step backwards in one condition still does).

5. with nobody there, over the recorded test jobs (``nobody_scan.py``, the same pictures for both versions),
   it raises no more false alarms than the current version. Added after v2's closed-loop run (a false alarm
   on the robot's own gripper held the arm for good: docs/details/integration.md), and before v3 was
   evaluated.

6. on stop-zone hands, picture by picture, it is not significantly worse than the current version (a paired
   exact test, McNemar's: of the stop-zone pictures exactly one version gets wrong, ``b`` are missed only by
   the new version and ``c`` only by the current one; if both were equally good, each such picture would be
   a coin toss, so ``p`` = P(X >= b) for X ~ Binomial(b + c, 1/2); it passes if ``p`` >= 0.05, "no
   significant loss at 95%"). Both evaluations must cover exactly the same pictures of the same split.
   Rules 1 and 2 compare totals; this one says how sure a "no worse" is. Added 4 Dec 2026 (test plan P2-8),
   before the sealed set was first used. Evaluations made before then have no per-picture results: rule 6
   is shown as "n/a" for them and left out of the verdict, so their verdicts do not change.

    python release_check.py results/evaluation_v1.json results/evaluation_v2.json
    python release_check.py results/evaluation_v2.json results/evaluation_v3.json \
        --nobody results/nobody_test_v2.json results/nobody_test_v3.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import provenance

MISSED = "missed (hand in a zone, less serious zone chosen)"
MISSED_STOP = "missed stop (hand in stop zone, arm not stopped)"
FALSE_CLEAR = "false alarm when clear"
FALSE_SLACK = 0.01
CONDITION_SLACK = 1
PAIRED_ALPHA = 0.05  # rule 6: a loss on stop-zone hands this unlikely by chance counts as real
PAIRED_RULE = "paired test on stop-zone hands (McNemar, exact): no significant loss at 95%"


def paired_p(b: int, c: int) -> float:
    """P(X >= b) for X ~ Binomial(b + c, 1/2): how likely the new version would lose at least ``b`` of the
    ``b + c`` split pictures by chance alone, if both versions were equally good. 1 when nothing is split.
    """
    n = b + c
    if n == 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(b, n + 1)) / 2**n


def paired_test(current: dict, new: dict) -> dict | None:
    """Rule 6's numbers, or None if either evaluation has no per-picture results (made before 4 Dec 2026)."""
    # Rows: [name, job seed, true zone, chosen zone] (evaluate.py); zone 2 is stop.
    if "per picture" not in current or "per picture" not in new:
        return None
    split_a, split_b = current.get("split", "test"), new.get("split", "test")
    if split_a != split_b:
        return {"passed": False, "reason": f"different splits: {split_a} and {split_b}"}
    now = {row[0]: row for row in current["per picture"]}
    cand = {row[0]: row for row in new["per picture"]}
    if len(now) != len(current["per picture"]) or len(cand) != len(new["per picture"]):
        return {"passed": False, "reason": "a picture appears twice in one evaluation"}
    if now.keys() != cand.keys():
        return {
            "passed": False,
            "reason": f"different pictures: {len(now.keys() - cand.keys())} only in the current one, "
            f"{len(cand.keys() - now.keys())} only in the new one",
        }
    if any(now[name][2] != cand[name][2] for name in now):
        return {
            "passed": False,
            "reason": "the same picture has a different true zone in the two evaluations",
        }
    stop = [name for name in now if now[name][2] == 2]
    b = sum(cand[name][3] < 2 <= now[name][3] for name in stop)  # missed by the new version only
    c = sum(now[name][3] < 2 <= cand[name][3] for name in stop)  # missed by the current version only
    p = paired_p(b, c)
    return {"passed": p >= PAIRED_ALPHA, "stop-zone pictures": len(stop), "b": b, "c": c, "p": p}


def check(current: dict, new: dict, nobody: tuple[dict, dict] | None = None) -> list[tuple[str, bool, str]]:
    """Each rule: (what, passed, the numbers)."""
    a, b = current["test"], new["test"]
    out = [
        (
            "missed stop-zone hands: no more than now",
            b[MISSED_STOP]["k"] <= a[MISSED_STOP]["k"],
            f"{a[MISSED_STOP]['k']} -> {b[MISSED_STOP]['k']} of {b[MISSED_STOP]['n']}",
        ),
        (
            "missed hands in any zone: no more than now",
            b[MISSED]["k"] <= a[MISSED]["k"],
            f"{a[MISSED]['k']} -> {b[MISSED]['k']} of {b[MISSED]['n']}",
        ),
        (
            "false alarms when clear: at most 1 point more",
            b[FALSE_CLEAR]["rate"] <= a[FALSE_CLEAR]["rate"] + FALSE_SLACK,
            f"{a[FALSE_CLEAR]['rate']:.2%} -> {b[FALSE_CLEAR]['rate']:.2%}",
        ),
    ]
    for group, values in current["test by condition"].items():
        for value, numbers in values.items():
            before = numbers["missed"]["k"]
            after = new["test by condition"].get(group, {}).get(value, {}).get("missed", {}).get("k")
            if after is None:
                out.append((f"{group} = {value}: present", False, "missing from the new evaluation"))
                continue
            if numbers["missed"]["n"] == 0:
                continue
            out.append(
                (
                    f"{group} = {value}: at most {CONDITION_SLACK} more missed",
                    after <= before + CONDITION_SLACK,
                    f"{before} -> {after} of {numbers['missed']['n']}",
                )
            )
    if nobody is not None:
        before, after = (n["false alarms (zone not clear)"] for n in nobody)
        out.append(
            (
                "false alarms with nobody there (recorded test jobs): no more than now",
                after["k"] <= before["k"] and after["n"] == before["n"],
                f"{before['k']} -> {after['k']} of {after['n']}",
            )
        )
    paired = paired_test(current, new)
    if paired is not None:
        numbers = paired.get("reason") or (
            f"missed by the new version only {paired['b']}, by the current only {paired['c']} "
            f"(of {paired['stop-zone pictures']} stop-zone pictures), p = {paired['p']:.3g}"
        )
        out.append((PAIRED_RULE, paired["passed"], numbers))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("current", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--out", type=Path, default=None, help="write the verdict as JSON")
    p.add_argument("--nobody", type=Path, nargs=2, default=None, help="nobody_scan results: current, new")
    args = p.parse_args()
    nobody = tuple(json.loads(f.read_text()) for f in args.nobody) if args.nobody else None
    current, new = json.loads(args.current.read_text()), json.loads(args.new.read_text())
    rules = check(current, new, nobody)
    for what, passed, numbers in rules:
        print(f"{'pass' if passed else 'FAIL'}  {what}: {numbers}")
    paired = paired_test(current, new)
    if paired is None:
        print(f"n/a   {PAIRED_RULE}: n/a (old evaluation without per-picture results)")
    release = all(passed for _, passed, _ in rules)
    print(f"\nrelease: {'yes' if release else 'no'}")
    if args.out:
        verdict = {
            "current": str(args.current),
            "new": str(args.new),
            "release": release,
            "rules": [{"rule": w, "passed": p, "numbers": n} for w, p, n in rules],
            "paired test (rule 6)": paired
            if paired is not None
            else "n/a (old evaluation without per-picture results)",
            "provenance": provenance.provenance(),
        }
        args.out.write_text(json.dumps(verdict, indent=1) + "\n")
    sys.exit(0 if release else 1)


if __name__ == "__main__":
    main()
