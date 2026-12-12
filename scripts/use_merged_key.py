#!/usr/bin/env python3
"""Switch existing workspaces from the Qwen3.5 draft key to the cross-checked merged key."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_workspace import copy_rubric  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data/workspaces"
OLD_NOTE_ENDS = ("the manifest maxima rule. ", "Treat it as the answer key. ")  # ai_draft / reviewed notes
MERGED_NOTE = ("File 1 is a REFERENCE KEY WRITTEN BY AI MODELS (no official solution exists): two models drafted it "
               "independently, it was cross-checked item by item, and disagreements were settled by majority with a "
               "third model. It may still contain mistakes. Where File 1 is clearly wrong or incomplete, grade by "
               "scientific correctness and flag human review. Its point splits are guidance only; the manifest maxima "
               "rule. Items on which the models found no majority were removed from the manifest and are not graded. ")


def switch(ws: Path) -> str:
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    if report.get("reference") == "merged":
        return "already merged"
    if report.get("reference") not in ("ai_draft", "reviewed"):  # "reviewed" = the Qwen3.5 draft, finalize_key.py 11-06
        return f"skipped (reference {report.get('reference')})"
    d = (ROOT / report["source_exam"]).parent if not Path(report["source_exam"]).is_absolute() else Path(report["source_exam"]).parent
    pdf, meta_f = d / "solution_merged.pdf", d / "solution_merged.meta.json"
    if not pdf.exists() or not meta_f.exists():
        return "NOT READY (no merged key yet)"
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    if "dropped_items" not in meta:
        return "NOT READY (merged key incomplete)"
    dropped = set(meta["dropped_items"])
    cfg_f = ws / "exam_config.json"
    cfg = json.loads(cfg_f.read_text(encoding="utf-8"))
    notes = cfg.get("notes", "")
    end = next((m for m in OLD_NOTE_ENDS if m in notes), None)
    if end is None:
        return "SKIPPED: unexpected judge note in exam_config.json (nothing changed)"

    for ev in sorted(ws.glob("evals_*")):  # grades against the old key: set aside unopened
        dest = ws / "_stale_grades" / f"{ev.name}__draft_key"
        dest.parent.mkdir(parents=True, exist_ok=True)
        ev.replace(dest)

    copy_rubric(pdf, ws / "Rubrics" / "rubric.pdf")
    man_f = ws / "rubric_manifest.json"
    man = json.loads(man_f.read_text(encoding="utf-8"))
    backup = ws / "rubric_manifest.draft_key.json"
    if not backup.exists():
        backup.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    man["items"] = [i for i in man["items"] if i["rubric_item"] not in dropped]
    man["expected_total_max_points"] = sum(i["max_points"] for i in man["items"])
    man_f.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    cfg["notes"] = MERGED_NOTE + notes.split(end, 1)[1]
    cfg["rubric_validation"] = {"mode": "sha256",
                                "approved_sha256": hashlib.sha256((ws / "Rubrics/rubric.pdf").read_bytes()).hexdigest()}
    cfg_f.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    report.update({"reference": "merged", "reference_previous": "ai_draft", "dropped_items": sorted(dropped),
                   "points_after_merge": man["expected_total_max_points"]})
    (ws / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    p = subprocess.run([sys.executable, str(ROOT / "toolkit/prepare_exam.py"), "--config", str(cfg_f), "--overwrite"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        return f"prepare_exam FAILED (exit {p.returncode})"
    return f"switched: {len(man['items'])} items, {man['expected_total_max_points']} pt, dropped {sorted(dropped) or 'none'}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", nargs="+")
    g.add_argument("--exams", nargs="+")
    args = ap.parse_args()
    splits = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    for e in args.exams or [e for s in args.split for e in splits[s]]:
        print(f"{e}: {switch(WS / e)}", flush=True)


if __name__ == "__main__":
    main()
