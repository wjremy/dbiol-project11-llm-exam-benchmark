#!/usr/bin/env python3
"""Leaderboard from judge results: % score per model per exam, plus mean per subject and overall."""
from __future__ import annotations
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Models that are no longer test-takers (decision 2026-11-05: GLM-5.3 drafts keys instead). Their old results stay
# on disk but are left out of the table unless --include-retired is given.
RETIRED: tuple[str, ...] = ()  # GLM-5.3-Flash is a test-taker again (2026-11-21 restart)


def subject(ws: str) -> str:
    return "math" if ws.startswith(("math", "mathematik")) else ws.split("_")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="tuning", help="a key of benchmark/splits.json, e.g. tuning, heldout, bio_tuning, bio_heldout")
    ap.add_argument("--judge", nargs="+", default=["qwen38"],
                    help="one or more judge runs; with several, each submission's % is averaged over the runs that graded it")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--include-retired", action="store_true", help=f"also show retired test-takers {RETIRED}")
    args = ap.parse_args()
    exams = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))[args.split]

    runs = defaultdict(lambda: defaultdict(list))  # model -> exam -> [% per judge run]
    flags = defaultdict(int)
    samples = defaultdict(set)
    for e in exams:
        for j in args.judge:
            for f in sorted((ROOT / "data/workspaces" / e / f"evals_{j}").glob("*.json")):
                r = json.loads(f.read_text(encoding="utf-8"))
                got = sum(g["awarded_points"] for g in r["grades"]); mx = sum(g["max_points"] for g in r["grades"])
                key = re.sub(r"_s\d+$", "", f.stem)  # samples of the same model+strategy are averaged
                if not args.include_retired and key.split("__")[0] in RETIRED:
                    continue
                runs[key][e].append(100 * got / mx)
                samples[key].add(f.stem)
                flags[key] += bool(r.get("human_review_recommended"))
    pct = {m: {e: sum(v) / len(v) for e, v in by.items()} for m, by in runs.items()}
    nruns = {m: min(len(v) for v in by.values()) for m, by in runs.items()}  # judge runs x samples, per exam (min)
    if not pct:
        raise SystemExit("No results yet")

    subjects = sorted({subject(e) for e in exams})
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    rows = []
    for m, by in pct.items():
        subj = {s: mean([v for e, v in by.items() if subject(e) == s]) for s in subjects}
        rows.append((mean(list(by.values())), m, by, subj))
    rows.sort(reverse=True)

    out = [f"# Leaderboard ({args.split} split, judge runs: {', '.join(args.judge)})", "",
           "| Model | Overall % | " + " | ".join(f"{s} %" for s in subjects) + " | Exams graded | Gradings/exam (judge runs x samples, min) | Review flags |",
           "|---|---|" + "---|" * len(subjects) + "---|---|---|"]
    for ov, m, by, subj in rows:
        out.append(f"| {m} | {ov:.1f} | " + " | ".join(f"{subj[s]:.1f}" if subj[s] == subj[s] else "-" for s in subjects) + f" | {len(by)}/{len(exams)} | {nruns[m]} | {flags[m]} |")
    out += ["", "Per exam (%):", "", "| Exam | " + " | ".join(m for _, m, _, _ in rows) + " |",
            "|---|" + "---|" * len(rows)]
    for e in exams:
        out.append(f"| {e} | " + " | ".join(f"{by[e]:.1f}" if e in by else "-" for _, _, by, _ in rows) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
