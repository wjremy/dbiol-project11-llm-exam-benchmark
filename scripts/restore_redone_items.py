#!/usr/bin/env python3
"""Put items kept by redo_dropped_items.py back into the merged key and regrade the exam."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import render_pdf  # noqa: E402
from build_workspace import copy_rubric  # noqa: E402
from run_batch import JUDGES, PY, ROOT, WS, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="only grade sheets still missing after a failed regrade")
    args = ap.parse_args()
    ws = WS / args.exam
    if args.resume:
        return regrade(ws, args.workers)
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    d = (ROOT / report["source_exam"]).parent
    redo = json.loads((d / "solution_redo_dropped.json").read_text(encoding="utf-8"))
    kept = {lab: v for lab, v in redo["items"].items() if v["kept"]}
    if not kept:
        raise SystemExit("no item was kept by the redo: nothing to restore")

    # 1. meta
    meta_f = d / "solution_merged.meta.json"
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    for lab, v in kept.items():
        meta["items"][lab] = {**v, "redo": True, "redo_models": redo["models"]}
    full = json.loads((ws / "rubric_manifest.draft_key.json").read_text(encoding="utf-8"))["items"]
    pts = {i["rubric_item"]: i["max_points"] for i in full}
    meta["dropped_items"] = [lab for lab in meta["dropped_items"] if lab not in kept]
    meta["points_dropped"] = sum(pts[lab] for lab in meta["dropped_items"])
    meta["redo_utc"] = datetime.now(timezone.utc).isoformat()
    meta_f.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    # 2. merged key, rebuilt in exam order
    lines = [f"Reference key (merged) for {report.get('source_exam')}",
             "Drafted independently by Qwen3.5-397B and Kimi K3.1 Pro and cross-checked item by item; disputed items",
             "went to a blind reconciliation (Kimi) and then a blind tie-break (Gemma 4, 2 of 3 votes); items still",
             "without a majority were removed from grading. Items first dropped were redrafted once by the same",
             "models (2026-12-07) and kept where they now reached a majority.", ""]
    for it in full:
        v = meta["items"].get(it["rubric_item"])
        if v and v["kept"]:
            lines += [f"=== Item {it['rubric_item']}: {it['rubric_name']} ({it['max_points']} pt) ===", v["answer"].strip(), ""]
    md = "\n".join(lines)
    (d / "solution_merged.md").write_text(md, encoding="utf-8", newline="\n")
    render_pdf(md, f"Reference key (merged): {ws.name}", d / "solution_merged.pdf")

    # 3. workspace
    sheets = {p.stem for p in (ws / "RawExams").glob("*.pdf")}
    graded = {ev.name: sorted(p.stem for p in ev.glob("*.json") if p.stem in sheets)
              for ev in sorted(ws.glob("evals_*")) if ev.name[6:] in JUDGES}
    for ev in sorted(ws.glob("evals_*")):
        dest = ws / "_stale_grades" / f"{ev.name}__pre_redo"
        dest.parent.mkdir(parents=True, exist_ok=True)
        ev.replace(dest)
    copy_rubric(d / "solution_merged.pdf", ws / "Rubrics" / "rubric.pdf")
    man_f = ws / "rubric_manifest.json"
    man = json.loads(man_f.read_text(encoding="utf-8"))
    man["items"] = [i for i in full if i["rubric_item"] not in meta["dropped_items"]]
    man["expected_total_max_points"] = sum(i["max_points"] for i in man["items"])
    man_f.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    cfg_f = ws / "exam_config.json"
    cfg = json.loads(cfg_f.read_text(encoding="utf-8"))
    cfg["rubric_validation"] = {"mode": "sha256",
                                "approved_sha256": hashlib.sha256((ws / "Rubrics/rubric.pdf").read_bytes()).hexdigest()}
    cfg_f.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    report.update({"dropped_items": meta["dropped_items"], "points_after_merge": man["expected_total_max_points"],
                   "redone_items": sorted(kept)})
    (ws / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    p = subprocess.run([sys.executable, str(ROOT / "toolkit/prepare_exam.py"), "--config", str(cfg_f), "--overwrite"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        raise SystemExit(f"prepare_exam FAILED (exit {p.returncode})")
    print(f"{ws.name}: restored {sorted(kept)}; now {len(man['items'])} items, {man['expected_total_max_points']} pt; "
          f"still dropped {meta['dropped_items'] or 'none'}", flush=True)

    regrade(ws, args.workers)


def regrade(ws: Path, workers: int, rounds: int = 6) -> None:
    """4. regrade every sheet that had a grade before the redo (_stale_grades/<folder>__pre_redo) into the same judge
    folder; sheets already graded are skipped, failed ones (connection errors) retried after a pause."""
    import time
    cfg_f = ws / "exam_config.json"
    sheets = {p.stem for p in (ws / "RawExams").glob("*.pdf")}
    graded = {old.name[:-len("__pre_redo")]: sorted(p.stem for p in old.glob("*.json") if p.stem in sheets)
              for old in sorted((ws / "_stale_grades").glob("evals_*__pre_redo"))
              if old.name[6:-len("__pre_redo")] in JUDGES}
    for r in range(rounds):
        jobs = _jobs(ws, cfg_f, graded)
        if not jobs:
            break
        if r:
            print(f"waiting 5 min before retry round {r + 1}", flush=True)
            time.sleep(300)
        print(f"grading {len(jobs)} sheets, {workers} at a time", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            bad = sum(f.result() != 0 for f in [pool.submit(run, c, l, e) for c, l, e in jobs])
        print(f"round {r + 1}: {len(jobs) - bad} ok, {bad} failed", flush=True)
    left = _jobs(ws, cfg_f, graded)
    print(f"done: {sum(map(len, graded.values())) - len(left)} of {sum(map(len, graded.values()))} graded"
          + (f", {len(left)} still missing (rerun with --resume)" if left else ""), flush=True)


def _jobs(ws, cfg_f, graded):
    jobs = []
    for folder, stems in graded.items():
        judge = folder[len("evals_"):]
        for stem in stems:
            if (ws / folder / f"{stem}.json").exists():
                continue
            cmd = [PY, "scripts/judge.py", "--config", str(cfg_f), "--output-dir", str(ws / folder), "--exam", stem + ".pdf"]
            jobs.append((cmd, ROOT / "data/runs/logs" / f"judge_{judge}_{ws.name}_{stem}.log", JUDGES[judge]))
    return jobs


if __name__ == "__main__":
    main()
