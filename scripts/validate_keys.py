#!/usr/bin/env python3
"""Validate the answer-key pipeline on exams with an official solution."""
from __future__ import annotations

import argparse
import json
import shutil
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import render_pdf  # noqa: E402
from run_batch import JUDGES, PY, run  # noqa: E402
from validate_judge import items_of, sheet_text, val_config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data/workspaces"
SHEETS = "evals_keycheck_sheets"
KEYS = ("key_a", "key_b", "key_merged")
MIN_DRAFT_BYTES = 3000  # a whole-exam key is far longer; shorter means the stream was cut


def exam_dir(ws: Path) -> Path:
    return (ROOT / json.loads((ws / "build_report.json").read_text(encoding="utf-8"))["source_exam"]).parent


def official(ws: Path) -> bool:
    return json.loads((ws / "build_report.json").read_text(encoding="utf-8")).get("reference", "official") == "official"  # built before 11-06: no field, official


def sheets(ws: Path) -> list[str]:
    """Copy/render the three keys as answer sheets. Returns the names written."""
    d, out = exam_dir(ws), ws / SHEETS
    out.mkdir(exist_ok=True)
    done = []
    if (d / "solution_ai_draft.pdf").exists():
        shutil.copyfile(d / "solution_ai_draft.pdf", out / "key_a.pdf")
        done.append("key_a")
    if (d / "solution_kimi_draft.json").exists():
        b = json.loads((d / "solution_kimi_draft.json").read_text(encoding="utf-8"))
        render_pdf(sheet_text(items_of(ws), {k: str(v) for k, v in b.items()}), "Answer sheet", out / "key_b.pdf")
        done.append("key_b")
    if (d / "solution_merged.pdf").exists():
        shutil.copyfile(d / "solution_merged.pdf", out / "key_merged.pdf")
        done.append("key_merged")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["draft", "cross", "grade", "report"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", nargs="+")
    g.add_argument("--exams", nargs="+")
    ap.add_argument("--judge", default="qwen38", choices=list(JUDGES))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    s = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    exams = args.exams or [e for name in args.split for e in s[name]]
    exams = [e for e in exams if (WS / e / "build_report.json").exists()]
    bad = [e for e in exams if not official(WS / e)]
    if bad:
        raise SystemExit(f"Not graded against an official solution, refusing: {', '.join(bad)}")

    if args.step == "draft":
        jobs = [([PY, "scripts/draft_answer_key.py", "--exam-dir", str(exam_dir(WS / e)), "--no-think", "--validation"],
                 ROOT / "data/runs/logs" / f"keycheck_draft_{e}.log", e)
                for e in exams if not (exam_dir(WS / e) / "solution_ai_draft.md").exists()]
        print(f"{len(jobs)} drafts, {args.workers} at a time", flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for f, t in [(pool.submit(run, c, l), t) for c, l, t in jobs]:
                print(f"{t}: exit={f.result()}", flush=True)
        # A draft cut short still exits 0 (2026-12-11: 1 page, ~1000 chars). Move such drafts aside (unread) so a
        # rerun drafts them again; the size is the only thing looked at.
        for e in exams:
            d = exam_dir(WS / e)
            md = d / "solution_ai_draft.md"
            size = md.stat().st_size if md.exists() else None
            if size is not None and size < MIN_DRAFT_BYTES:
                bad = d / f"_short_draft_{time.strftime('%Y%m%d_%H%M%S')}"
                bad.mkdir()
                for f in d.glob("solution_ai_draft.*"):
                    f.rename(bad / f.name)
                print(f"{e}: draft only {size} bytes, moved aside; rerun draft", flush=True)
    elif args.step == "cross":
        missing = [e for e in exams if not (exam_dir(WS / e) / "solution_ai_draft.md").exists()]
        if missing:
            raise SystemExit(f"No key A yet (run draft): {', '.join(missing)}")
        run([PY, "scripts/cross_check_keys.py", "--exams", *exams], ROOT / "data/runs/logs" / "keycheck_cross.log")
        print("cross-check done; status lines in data/runs/logs/keycheck_cross.log", flush=True)
    elif args.step == "grade":
        jobs = []
        for e in exams:
            ws = WS / e
            names = sheets(ws)
            cfg, out = val_config(ws, args.judge, SHEETS, "keycheck"), ws / f"evals_keycheck_{args.judge}"
            for n in names:
                if not (out / f"{n}.json").exists():
                    cmd = [PY, "scripts/judge.py", "--config", str(cfg), "--output-dir", str(out), "--exam", f"{n}.pdf"]
                    jobs.append((cmd, ROOT / "data/runs/logs" / f"keycheck_{args.judge}_{e}_{n}.log", f"{e} {n}"))
        print(f"{len(jobs)} key sheets, {args.workers} at a time", flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            futs = [(pool.submit(run, c, l, JUDGES[args.judge]), t) for c, l, t in jobs]
            failed = [t for f, t in futs if f.result() != 0]
        print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed" + (f" ({', '.join(failed)})" if failed else ""))
    else:
        print(f"judge {args.judge}: score of each AI key against the official solution (% of points)\n")
        print(f"{'exam':<34}" + "".join(f"{k:>12}" for k in KEYS))
        tot = {k: [] for k in KEYS}
        full = {k: [0, 0] for k in KEYS}
        for e in exams:
            out, row = WS / e / f"evals_keycheck_{args.judge}", []
            for k in KEYS:
                f = out / f"{k}.json"
                if not f.exists():
                    row.append(f"{'-':>12}")
                    continue
                gr = json.loads(f.read_text(encoding="utf-8"))["grades"]
                pct = 100 * sum(x["awarded_points"] for x in gr) / sum(x["max_points"] for x in gr)
                tot[k].append(pct)
                full[k][0] += sum(x["awarded_points"] >= x["max_points"] for x in gr)
                full[k][1] += len(gr)
                row.append(f"{pct:12.1f}")
            print(f"{e[:34]:<34}" + "".join(row))
        print(f"{'mean over exams':<34}" + "".join(f"{sum(v) / len(v):12.1f}" if v else f"{'-':>12}" for v in tot.values()))
        print(f"{'items with full marks':<34}" + "".join(
            f"{100 * a / n:11.1f}%" if n else f"{'-':>12}" for a, n in full.values()))


if __name__ == "__main__":
    main()
