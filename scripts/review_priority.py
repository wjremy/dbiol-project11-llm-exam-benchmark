#!/usr/bin/env python3
"""Where should a person look first when reviewing drafted answer keys?"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# GLM-5.3 left out (2026-11-05): it is the key drafter now, so its agreement with a key says little.
STRONG = ["Kimi-K2.7-Code", "DeepSeek-V4.1-Flash"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="bio_tuning")
    ap.add_argument("--judge", nargs="+", default=["qwen38", "qwen38r2", "qwen38r3"])
    ap.add_argument("--threshold", type=float, default=0.5, help="a model 'fails' an item below this share of points")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    splits = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    exams = [e for k in ("bio_tuning", "bio_heldout") if args.split in (k, "bio_all") for e in splits[k]] \
        if args.split in ("bio_all",) else splits[args.split]
    rows = []
    for e in exams:
        W = ROOT / "data/workspaces" / e
        names = {i["rubric_item"]: i["rubric_name"] for i in json.loads((W / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
        share = defaultdict(lambda: defaultdict(list))  # item -> model -> [share]
        for j in args.judge:
            for m in STRONG:
                f = W / f"evals_{j}" / f"{m}.json"
                if f.exists():
                    for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
                        share[g["rubric_item"]][m].append(g["awarded_points"] / g["max_points"] if g["max_points"] else 1)
        flagged = []
        for item, by in share.items():
            means = [sum(v) / len(v) for v in by.values()]
            fails = sum(x < args.threshold for x in means)
            if len(means) >= 2 and fails >= 2:
                flagged.append((item, fails, len(means), sum(means) / len(means)))
        rows.append((e, len(names), flagged))
    rows.sort(key=lambda r: -len(r[2]))
    out = [f"# Review priority for AI-drafted keys ({args.split})", "",
           "Items where both strong models (Kimi K2.7, DeepSeek V4.1) scored below "
           f"{int(args.threshold * 100)}% of the points against the draft key, averaged over judge runs. "
           "Check the key (and the question) for these items first.", ""]
    for e, n, flagged in rows:
        out.append(f"## {e}  ({len(flagged)} of {n} items flagged)")
        for item, fails, k, mean in sorted(flagged):
            out.append(f"- {item}  {names_safe(e, item)}  -  {fails}/{k} strong models low, mean {100 * mean:.0f}% of points")
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")


def names_safe(e: str, item: str) -> str:
    m = json.loads((ROOT / "data/workspaces" / e / "rubric_manifest.json").read_text(encoding="utf-8"))
    return next((i["rubric_name"] for i in m["items"] if i["rubric_item"] == item), "")


if __name__ == "__main__":
    main()
