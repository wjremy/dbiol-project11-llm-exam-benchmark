#!/usr/bin/env python3
"""Paired comparison of harness strategies against a baseline (default per_question), for one test-taker."""
from __future__ import annotations
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def scores(exams, judges, model, all_samples=False):
    """strategy -> exam -> mean %"""
    acc = defaultdict(lambda: defaultdict(list))
    for e in exams:
        for j in judges:
            for f in (ROOT / "data/workspaces" / e / f"evals_{j}").glob(f"{model}*.json"):
                if not all_samples and re.search(r"_s\d+$", f.stem):
                    continue
                stem = re.sub(r"_s\d+$", "", f.stem)
                if stem != model and not stem.startswith(model + "__"):
                    continue
                r = json.loads(f.read_text(encoding="utf-8"))
                got = sum(g["awarded_points"] for g in r["grades"])
                mx = sum(g["max_points"] for g in r["grades"])
                acc[stem[len(model):].lstrip("_") or "vanilla"][e].append(100 * got / mx)
    return {s: {e: sum(v) / len(v) for e, v in by.items()} for s, by in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="submission base name, e.g. Mistral-Small-3.2-24B-Instruct-2506")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split")
    g.add_argument("--exams", nargs="+")
    ap.add_argument("--judge", nargs="+", default=["qwen38", "qwen38r2", "qwen38r3"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--baseline", default="per_question")
    ap.add_argument("--prefix", default="pq_", help="only strategies starting with this ('' = all)")
    ap.add_argument("--all-samples", action="store_true", help="average _s2, _s3 too (P&L textbook comparison)")
    args = ap.parse_args()
    exams = args.exams or json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))[args.split]
    S = scores(exams, args.judge, args.model, args.all_samples)
    B = args.baseline
    if B not in S:
        raise SystemExit(f"no {B} results")
    rng = random.Random(0)
    print(f"{'strategy':<18}{'n':>3}{'baseline':>9}{'strategy':>10}{'diff':>8}   95% CI          W/T/L")
    for s in sorted(S):
        if s == B or not s.startswith(args.prefix):
            continue
        common = [e for e in exams if e in S[s] and e in S[B]]
        if not common:
            continue
        d = [S[s][e] - S[B][e] for e in common]
        mean = sum(d) / len(d)
        boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(args.boot))
        lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot)]
        w = sum(x > 1 for x in d); t = sum(abs(x) <= 1 for x in d); l = sum(x < -1 for x in d)
        v = sum(S[B][e] for e in common) / len(common)
        print(f"{s:<18}{len(common):>3}{v:>9.1f}{v + mean:>10.1f}{mean:>+8.1f}   [{lo:+5.1f}, {hi:+5.1f}]   {w}/{t}/{l}")
    print("(W/T/L: exams where the strategy is >1 point better / within 1 point / >1 point worse)")


if __name__ == "__main__":
    main()
