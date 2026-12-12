#!/usr/bin/env python3
"""Grade a subset of answer sheets with a repeat judge."""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_batch import JUDGES, MODELS, PY, ROOT, WS, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--models", nargs="+", required=True, choices=list(MODELS))
    ap.add_argument("--judge", default="qwen38r2", choices=list(JUDGES))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    exams = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))[args.split]
    names = [MODELS[m].split("/")[-1] for m in args.models]
    pat = re.compile(r"^(%s)__(per_question|pq_[a-z_]+?)(_s\d+)?$" % "|".join(map(re.escape, names)))
    jobs = []
    for e in exams:
        out = WS / e / f"evals_{args.judge}"
        for pdf in sorted((WS / e / "RawExams").glob("*.pdf")):
            if not pat.match(pdf.stem) or (out / f"{pdf.stem}.json").exists():
                continue
            cmd = [PY, "scripts/judge.py", "--config", str(WS / e / "exam_config.json"), "--output-dir", str(out),
                   "--exam", pdf.name]
            jobs.append((cmd, ROOT / "data/runs/logs" / f"judge_{args.judge}_{e}_{pdf.stem}.log", e + " " + pdf.stem))
    print(f"{len(jobs)} sheets, {args.workers} at a time", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(run, c, l, JUDGES[args.judge]): t for c, l, t in jobs}
        bad = sum(f.result() != 0 for f in futs)
    print(f"done: {len(jobs) - bad} ok, {bad} failed", flush=True)


if __name__ == "__main__":
    main()
