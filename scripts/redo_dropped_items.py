#!/usr/bin/env python3
"""Redo items the merged key dropped (no majority), with the same three models."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import page_images  # noqa: E402
from cross_check_keys import (COMPARE, DRAFT, FIRST, KIMI, RESOLVE, TIEBREAK, ROOT, WS,  # noqa: E402
                              ask_json, blind_text, by_item, item_list, keys_text, save, unblind)


def ask(client, model, messages) -> dict:
    """ask_json with 3 tries on dropped connections (2026-12-07: Kimi stream cut off)."""
    for t in range(3):
        try:
            return ask_json(client, model, messages)
        except Exception as err:  # noqa: BLE001
            if t == 2 or "Connection" not in type(err).__name__:
                raise
            print(f"  {model.split('/')[-1]}: connection error, retry {t + 2}/3", flush=True)


def draft(client, model, content, items) -> dict:
    r = by_item(ask(client, model, [{"role": "system", "content": DRAFT},
                                         {"role": "user", "content": content("Write the key for these items:\n" + item_list(items))}]))
    out = {}
    for it in items:
        got = r.get(it["rubric_item"], {})
        out[it["rubric_item"]] = (f"{got.get('answer', '')}\nKey points: {'; '.join(map(str, got.get('key_points', [])))}\n"
                                  f"Points: {got.get('points', '')}").strip()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    args = ap.parse_args()
    ws = WS / args.exam
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    exam = ROOT / report["source_exam"]
    out_f = exam.parent / "solution_redo_dropped.json"
    if out_f.exists():
        raise SystemExit(f"{out_f.name} exists already: the redo runs once only")
    man = json.loads((ws / "rubric_manifest.draft_key.json").read_text(encoding="utf-8"))  # built from the exam only
    items = [i for i in man["items"] if i["rubric_item"] in args.items]
    if len(items) != len(args.items):
        raise SystemExit("item label(s) not found in rubric_manifest.draft_key.json")

    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    images = page_images(exam, 150)
    content = lambda txt: [{"type": "text", "text": "The exam pages follow as images."}] + images + [{"type": "text", "text": txt}]

    part_f = out_f.with_suffix(".partial.json")  # drafts saved as they finish, so a dropped connection loses nothing
    part = json.loads(part_f.read_text(encoding="utf-8")) if part_f.exists() else {}
    for key, model, name in (("A", FIRST, "Qwen3.5-397B"), ("B", KIMI, "Kimi K3.1 Pro")):
        if key not in part:
            print(f"drafting {key} ({name}) ...", flush=True)
            part[key] = draft(client, model, content, items)
            save(part_f, part)
    a, b = part["A"], part["B"]
    print("comparing (Kimi) ...", flush=True)
    cmp_ = by_item(ask(client, KIMI, [{"role": "system", "content": COMPARE},
                                           {"role": "user", "content": content(keys_text(items, a, b))}]))
    verdicts = {}
    for it in items:
        lab = it["rubric_item"]
        v1 = str(cmp_.get(lab, {}).get("verdict", "missing")).lower()
        if v1 in ("agree", "partial"):
            verdicts[lab] = {"compare": v1, "kept": True, "answer": cmp_[lab].get("merged") or a[lab]}
        else:
            r = by_item(ask(client, TIEBREAK, [{"role": "system", "content": RESOLVE},
                                                    {"role": "user", "content": content(blind_text([it], a, b))}]))
            v3 = unblind(lab, str(r.get(lab, {}).get("verdict", "missing")))
            keep = v3 in ("a", "b", "both")
            ans = (a[lab] if v3 == "a" else b[lab] if v3 == "b" else f"{a[lab]}\nAlso acceptable: {b[lab]}") if keep else ""
            verdicts[lab] = {"compare": v1, "tiebreak": v3, "tiebreaker": TIEBREAK, "kept": keep, "answer": ans}
        print(f"  item {lab}: compare {v1}" + (f" -> Gemma {verdicts[lab]['tiebreak']}" if "tiebreak" in verdicts[lab] else "")
              + f" -> {'KEPT' if verdicts[lab]['kept'] else 'still dropped'}", flush=True)
    save(out_f, {"workspace": ws.name, "items": verdicts, "drafts": {"A": a, "B": b},
                 "models": {"A": FIRST, "B": KIMI, "compare": KIMI, "tiebreaker": TIEBREAK},
                 "points": {it["rubric_item"]: it["max_points"] for it in items},
                 "created_utc": datetime.now(timezone.utc).isoformat()})
    part_f.unlink(missing_ok=True)
    print(f"kept {sum(v['kept'] for v in verdicts.values())}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
