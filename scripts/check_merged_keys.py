#!/usr/bin/env python3
"""Check the merged answer keys for internal contradictions."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import page_images  # noqa: E402
from cross_check_keys import ask_json, by_item  # noqa: E402
from harness import problem_groups  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data/workspaces"
CHECKER = "CSCS-Inference/google/gemma-4-31B-it"
PROMPT = """You check one reference answer of an exam answer key for INTERNAL CONTRADICTIONS. The exam pages follow as
images. The item's reference answer was merged from two sources. Decide only whether the answer
contradicts itself about what the correct answer is (e.g. names two different, incompatible results, mechanisms,
numbers or choices as correct). Additional, compatible key points are NOT a contradiction; listing alternatives
that are all acceptable is NOT a contradiction. Do not judge whether the answer is correct.
Return ONLY a JSON object, no other text: {"contradiction": "yes" or "no", "reason": "<one short sentence>"}"""


def check(client, ws: Path) -> str:
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    exam = Path(report["source_exam"])
    exam = exam if exam.is_absolute() else ROOT / exam
    d = exam.parent
    meta_f, out_f = d / "solution_merged.meta.json", d / "solution_merged.contradictions.json"
    if not meta_f.exists() or "dropped_items" not in (meta := json.loads(meta_f.read_text(encoding="utf-8"))):
        return "NOT READY (merged key unfinished)"
    verdicts = meta["items"]
    man = ws / "rubric_manifest.draft_key.json"
    groups = problem_groups(man if man.exists() else ws / "rubric_manifest.json")
    pts = {it["rubric_item"]: it["max_points"] for g in groups for _, its in g for it in its}
    done = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    images = page_images(exam, 150)
    # one item per request (2026-11-24: Gemma mislabelled items and broke JSON on multi-item requests)
    for g in groups:
        for it in [it for _, x in g for it in x]:
            lab = it["rubric_item"]
            if not verdicts.get(lab, {}).get("kept") or done.get(lab, {}).get("contradiction") in ("yes", "no"):
                continue
            text = (f"ITEM {lab} ({it['rubric_name']}, {it['max_points']} pt)\n"
                    f"REFERENCE ANSWER: {verdicts[lab]['answer']}")
            try:
                r = ask_json(client, CHECKER, [{"role": "system", "content": PROMPT}, {"role": "user", "content":
                             [{"type": "text", "text": "The exam pages follow as images."}] + images + [{"type": "text", "text": text}]}],
                             max_tokens=4000)  # 2026-11-25: Gemma rambled to 20k+ chars and got cut off
            except (SystemExit, Exception) as err:  # noqa: BLE001  (a timeout skips the item, not the exam)
                print(f"  item {lab}: {str(err)[:100]}", flush=True)
                r = {}
            got = (r.get("items") or [r])[0] if isinstance(r, dict) else {}
            # 2026-11-25: Gemma sometimes answers with true/false, null or another key name
            raw = next((got[k] for k in got if k.lower().startswith(("contradict", "verdict", "answer"))), "missing")
            raw = {True: "yes", False: "no", None: "missing"}.get(raw, raw) if isinstance(raw, (bool, type(None))) else raw
            raw = str(raw).strip().lower()
            raw = "yes" if raw.startswith("yes") else "no" if raw.startswith("no") and raw != "none" else raw
            if raw not in ("yes", "no") and got:
                print(f"  item {lab}: no verdict, reply keys {sorted(got)[:6]}", flush=True)  # key names only
            done[lab] = {"contradiction": raw,
                         "reason": got.get("reason", ""), "compare": verdicts[lab]["compare"]}
            out_f.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    flagged = sorted(k for k, v in done.items() if v["contradiction"] == "yes")
    missing = sorted(k for k, v in done.items() if v["contradiction"] not in ("yes", "no"))
    return (f"checked {len(done)} | flagged {len(flagged)} {flagged} ({sum(pts.get(k, 0) for k in flagged)} pt)"
            + (f" | no verdict {missing}" if missing else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", nargs="+")
    g.add_argument("--exams", nargs="+")
    args = ap.parse_args()
    splits = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=600, max_retries=1)
    for e in args.exams or [e for s in args.split for e in splits[s]]:
        try:
            print(f"{e}: {check(client, WS / e)}", flush=True)
        except (SystemExit, Exception) as err:  # noqa: BLE001
            print(f"{e}: FAILED {type(err).__name__}: {str(err)[:150]}", flush=True)


if __name__ == "__main__":
    main()
