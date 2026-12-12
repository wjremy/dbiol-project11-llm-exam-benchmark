#!/usr/bin/env python3
"""Print a score summary per model and exam from judge results."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evals_dir", type=Path)
    ap.add_argument("--items", action="store_true", help="also list awarded/max per item")
    args = ap.parse_args()
    files = sorted(p for p in args.evals_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No results in {args.evals_dir}")
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        got = sum(g["awarded_points"] for g in r["grades"])
        mx = sum(g["max_points"] for g in r["grades"])
        flag = "  [human review flagged]" if r.get("human_review_recommended") else ""
        print(f"{f.stem}: {got:g}/{mx:g} = {100 * got / mx:.1f}%{flag}")
        if args.items:
            for g in r["grades"]:
                print(f"    {g['rubric_item']:<8} {g['awarded_points']:g}/{g['max_points']:g}")


if __name__ == "__main__":
    main()
