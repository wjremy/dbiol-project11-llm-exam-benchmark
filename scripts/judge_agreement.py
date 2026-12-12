#!/usr/bin/env python3
"""Compare two judges on the same submissions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(d: Path) -> dict:
    out = {}
    for f in d.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        out[f.stem] = {g["rubric_item"]: (g["awarded_points"], g["max_points"]) for g in r["grades"]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="tuning")
    ap.add_argument("--a", default="qwen38")
    ap.add_argument("--b", default="qwen36")
    args = ap.parse_args()
    exams = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))[args.split]
    tot_diffs, item_diffs, same = [], [], 0
    print(f"{'exam':<34} {'submission':<22} {args.a:>7} {args.b:>7} {'diff':>6}")
    for e in exams:
        A, B = (load(ROOT / "data/workspaces" / e / f"evals_{j}") for j in (args.a, args.b))
        for sub in sorted(set(A) & set(B)):
            mx = sum(m for _, m in A[sub].values())
            pa = 100 * sum(p for p, _ in A[sub].values()) / mx
            pb = 100 * sum(p for p, _ in B[sub].values()) / mx
            tot_diffs.append(abs(pa - pb))
            print(f"{e:<34} {sub[:22]:<22} {pa:7.1f} {pb:7.1f} {pb - pa:+6.1f}")
            for item, (p, m) in A[sub].items():
                q = B[sub][item][0]
                item_diffs.append(100 * abs(p - q) / m)
                same += p == q
    if not tot_diffs:
        raise SystemExit("No submissions graded by both judges")
    print(f"\n{len(tot_diffs)} submissions, {len(item_diffs)} items")
    print(f"mean |total difference|: {sum(tot_diffs) / len(tot_diffs):.1f} percentage points (max {max(tot_diffs):.1f})")
    print(f"mean |item difference|: {sum(item_diffs) / len(item_diffs):.1f}% of item max; identical item scores: {100 * same / len(item_diffs):.0f}%")


if __name__ == "__main__":
    main()
