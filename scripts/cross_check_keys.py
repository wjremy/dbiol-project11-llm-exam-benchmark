#!/usr/bin/env python3
"""Cross-check a drafted answer key with a second, independent model and merge the two."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import page_images, render_pdf  # noqa: E402
from harness import problem_groups, stream  # noqa: E402  (stream waits out rate limits and outages)

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data/workspaces"
KIMI = "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro"  # 2026-11-24: Kimi K2.7-Code was removed from Swiss AI (503 since 11-21)
ALIGNER = "SwissAI-Research/Qwen/Qwen3.8-27B"
FIRST = "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B"
RESOLVER = KIMI  # resolves disputed items, blind to which key is its own
TIEBREAK = "CSCS-Inference/google/gemma-4-31B-it"  # third family; breaks Qwen-vs-Kimi ties, blind

DRAFT = """You write the reference answer key (model solution) for part of a university exam, as the examiner would.
The exam pages follow as images. For EACH listed item give: the correct expected answer, the key points a grader
should look for, and how the item's points are split. Be precise and scientifically correct; keep the exam's labels.
Return ONLY a JSON object: {"items": [{"item": "<label>", "answer": "...", "key_points": ["..."], "points": "..."}]}"""

ALIGN = """Below is an answer key (KEY) for an exam and the list of gradable items. Split the KEY into the items: for
each item, copy the part of the KEY that answers it VERBATIM (include its marking notes). Do not add, correct or
summarise anything. If the KEY has nothing for an item, use an empty string.
Return ONLY a JSON object: {"items": [{"item": "<label>", "answer": "..."}]}"""

COMPARE = """Two reference answer keys (A and B) were written independently for the same exam items; the exam pages
follow as images for context. For EACH item decide:
- "agree": same answer in substance (wording may differ),
- "partial": compatible, but one has a correct key point the other lacks or they differ on a minor detail,
- "disagree": they contradict each other on what the correct answer is.
For agree/partial write one merged reference answer that contains every correct key point of both. For disagree,
leave "merged" empty. Return ONLY a JSON object: {"items": [{"item": "<label>", "verdict": "...", "merged": "..."}]}"""

RESOLVE = """Two reference answer keys, X and Y, were written independently for these exam items and they disagree.
The exam pages follow as images. You do not know who wrote either key; judge them impartially on scientific
correctness and fit to the question only, not on style, length or wording. Solve each item yourself first, then
judge: "X" (X is correct, Y is wrong), "Y" (Y is correct, X is wrong), "both" (both are acceptable answers), or
"unsure". Give the final reference answer you would use.
Return ONLY a JSON object: {"items": [{"item": "<label>", "verdict": "...", "final_answer": "..."}]}"""


def blind_order(label: str) -> bool:
    """True -> X is Qwen's key A, Y is Kimi's key B; False -> swapped. Fixed per item (reproducible)."""
    return int(hashlib.sha256(label.encode("utf-8")).hexdigest(), 16) % 2 == 0


def blind_text(items, a, b) -> str:
    out = []
    for i in items:
        lab = i["rubric_item"]
        x, y = (a, b) if blind_order(lab) else (b, a)
        out.append(f"ITEM {lab} ({i['rubric_name']}, {i['max_points']} pt)\nX: {x.get(lab, '')}\nY: {y.get(lab, '')}")
    return "\n\n".join(out)


def unblind(label: str, verdict: str) -> str:
    """Map the resolver's X/Y verdict back to "a" (Qwen's key), "b" (Kimi's key), "both" or "unsure"."""
    v = verdict.strip().lower()
    if v in ("x", "y"):
        return "a" if (v == "x") == blind_order(label) else "b"
    return v if v == "both" else "unsure"


def ask_json(client, model, messages, max_tokens=64000) -> dict:
    """Ask for JSON; one retry with a reminder if the reply does not parse."""
    for attempt in (1, 2):
        for empty in range(3):  # an empty or cut-off stream (seen 2026-11-24): retry before giving up
            try:
                text, _ = stream(client, model, messages, max_tokens)
                break
            except SystemExit as err:
                print(f"  {model.split('/')[-1]}: {str(err)[:80]} (try {empty + 1}/3)", flush=True)
        else:
            raise SystemExit(f"{model}: unusable response 3 times")
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S) or re.search(r"(\{.*\})", text, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        messages = messages + [{"role": "assistant", "content": text},
                               {"role": "user", "content": "That was not valid JSON. Return ONLY the JSON object."}]
    raise SystemExit(f"{model}: no valid JSON after 2 tries")


def by_item(reply: dict) -> dict:
    return {str(i.get("item", "")).strip(): i for i in reply.get("items", [])}


def item_list(items: list[dict]) -> str:
    return "\n".join(f"- {i['rubric_item']} ({i['rubric_name']}, {i['max_points']} pt)" for i in items)


def keys_text(items, a, b) -> str:
    return "\n\n".join(f"ITEM {i['rubric_item']} ({i['rubric_name']}, {i['max_points']} pt)\n"
                       f"A: {a.get(i['rubric_item'], '')}\nB: {b.get(i['rubric_item'], '')}" for i in items)


def save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def cross_check(client, ws: Path) -> dict:
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    exam = ROOT / report["source_exam"]
    d = exam.parent
    groups = problem_groups(ws / "rubric_manifest.json")
    items = [it for g in groups for _, its in g for it in its]
    images = page_images(exam, 150)
    content = lambda txt: [{"type": "text", "text": "The exam pages follow as images."}] + images + [{"type": "text", "text": txt}]

    # 1. Kimi's independent draft, one problem group per request
    f_b = d / "solution_kimi_draft.json"
    b = json.loads(f_b.read_text(encoding="utf-8")) if f_b.exists() else {}
    for g in groups:
        its = [it for _, x in g for it in x]
        if all(it["rubric_item"] in b for it in its):
            continue
        r = by_item(ask_json(client, KIMI, [{"role": "system", "content": DRAFT},
                                            {"role": "user", "content": content("Write the key for these items:\n" + item_list(its))}]))
        for it in its:
            got = r.get(it["rubric_item"], {})
            b[it["rubric_item"]] = (f"{got.get('answer', '')}\nKey points: {'; '.join(got.get('key_points', []))}\n"
                                    f"Points: {got.get('points', '')}").strip()
        save(f_b, b)

    # 2. Qwen3.5's existing draft, split into the same items (verbatim, text only)
    f_a = d / "solution_qwen_items.json"
    if f_a.exists():
        a = json.loads(f_a.read_text(encoding="utf-8"))
    else:
        key = (d / "solution_ai_draft.md").read_text(encoding="utf-8")
        r = by_item(ask_json(client, ALIGNER, [{"role": "system", "content": ALIGN},
                                               {"role": "user", "content": "ITEMS:\n" + item_list(items) + "\n\nKEY:\n" + key}]))
        a = {it["rubric_item"]: str(r.get(it["rubric_item"], {}).get("answer", "")) for it in items}
        save(f_a, a)

    # 3. compare (Kimi) and 4. resolve disagreements (Kimi, blind to authorship; 2026-11-24 team decision)
    f_v = d / "solution_merged.meta.json"
    verdicts = json.loads(f_v.read_text(encoding="utf-8")).get("items", {}) if f_v.exists() else {}
    # items resolved under the old rule (Qwen3.5 as resolver) are redone with the current resolver
    verdicts = {k: v for k, v in verdicts.items() if v.get("resolve") is None or v.get("resolver") == RESOLVER}
    for g in groups:
        its = [it for _, x in g for it in x if it["rubric_item"] not in verdicts]
        if not its:
            continue
        cmp_ = by_item(ask_json(client, KIMI, [{"role": "system", "content": COMPARE},
                                               {"role": "user", "content": content(keys_text(its, a, b))}]))
        res = {}
        disputed = [it for it in its if str(cmp_.get(it["rubric_item"], {}).get("verdict", "")).lower() not in ("agree", "partial")]
        resolve = lambda xs: by_item(ask_json(client, RESOLVER, [{"role": "system", "content": RESOLVE},
                                                                 {"role": "user", "content": content(blind_text(xs, a, b))}]))
        unresolved = set()
        if disputed:
            try:
                res = resolve(disputed)
            except SystemExit:  # long requests can get cut off (2026-11-24): fall back to one item per request
                for it in disputed:
                    try:
                        res.update(resolve([it]))
                    except SystemExit:
                        unresolved.add(it["rubric_item"])  # not saved: a rerun retries it (never dropped for an error)
                        print(f"  item {it['rubric_item']}: resolve failed, left open for a rerun", flush=True)
        for it in its:
            lab = it["rubric_item"]
            if lab in unresolved:
                continue
            v1 = str(cmp_.get(lab, {}).get("verdict", "missing")).lower()
            if v1 in ("agree", "partial"):
                verdicts[lab] = {"compare": v1, "resolve": None, "kept": True, "answer": cmp_[lab].get("merged") or a[lab]}
            else:
                # Kimi wrote key B, so the item is kept only if Kimi (blind) accepts Qwen's key A or both:
                # then both models accept the answer. Kimi preferring its own key B, or unsure -> dropped.
                v2 = unblind(lab, str(res.get(lab, {}).get("verdict", "missing")))
                keep = v2 in ("a", "both")
                ans = res.get(lab, {}).get("final_answer") or (a[lab] if v2 == "a" else f"{a[lab]}\nAlso acceptable: {b[lab]}")
                verdicts[lab] = {"compare": v1, "resolve": v2, "resolver": RESOLVER, "kept": keep, "answer": ans if keep else ""}
        save(f_v, {"items": verdicts})

    # 4a. items the contradiction check (check_merged_keys.py, Gemma) flagged as self-contradicting are treated as
    # disputed: blind resolve (Kimi) now, then the tie-break below (2026-11-25). Flag file is read by script only.
    f_c = d / "solution_merged.contradictions.json"
    flags = json.loads(f_c.read_text(encoding="utf-8")) if f_c.exists() else {}
    for it in items:
        lab = it["rubric_item"]
        v = verdicts.get(lab)
        if not v or flags.get(lab, {}).get("contradiction") != "yes" or v.get("flagged"):
            continue
        try:
            r = by_item(ask_json(client, RESOLVER, [{"role": "system", "content": RESOLVE},
                                                    {"role": "user", "content": content(blind_text([it], a, b))}]))
        except SystemExit:
            print(f"  item {lab}: resolve of flagged item failed, left open for a rerun", flush=True)
            continue
        v2 = unblind(lab, str(r.get(lab, {}).get("verdict", "missing")))
        keep = v2 in ("a", "both")
        ans = r.get(lab, {}).get("final_answer") or (a[lab] if v2 == "a" else f"{a[lab]}\nAlso acceptable: {b[lab]}")
        verdicts[lab] = {"compare": v["compare"], "flagged": True, "resolve": v2, "resolver": RESOLVER,
                         "kept": keep, "answer": ans if keep else ""}
        save(f_v, {"items": verdicts})
        print(f"  item {lab}: flagged contradiction -> resolve {v2}", flush=True)

    # 4b. tie-break (Gemma 4, third model family, blind X/Y, one item per request; 2026-11-24 team decision):
    # Qwen backs A (its draft), Kimi backs B (it chose B or was unsure); Gemma's pick decides by 2 of 3.
    # Gemma "both" -> both acceptable; "unsure" -> stays dropped. Errors leave the item open for a rerun.
    for it in items:
        lab = it["rubric_item"]
        v = verdicts.get(lab)
        if not v or v["kept"] or "tiebreak" in v:
            continue
        try:
            r = by_item(ask_json(client, TIEBREAK, [{"role": "system", "content": RESOLVE},
                                                    {"role": "user", "content": content(blind_text([it], a, b))}]))
        except SystemExit:
            print(f"  item {lab}: tie-break failed, left open for a rerun", flush=True)
            continue
        v3 = unblind(lab, str(r.get(lab, {}).get("verdict", "missing")))
        keep = v3 in ("a", "b", "both")
        ans = (a[lab] if v3 == "a" else b[lab] if v3 == "b" else f"{a[lab]}\nAlso acceptable: {b[lab]}") if keep else ""
        verdicts[lab] = {**v, "tiebreak": v3, "tiebreaker": TIEBREAK, "kept": keep, "answer": ans}
        save(f_v, {"items": verdicts})

    missing = [it["rubric_item"] for it in items if it["rubric_item"] not in verdicts
               or (not verdicts[it["rubric_item"]]["kept"] and "tiebreak" not in verdicts[it["rubric_item"]])]
    if missing:
        raise SystemExit(f"{len(missing)} item(s) still open after errors; rerun to finish them")

    # 5. merged key (kept items only) + meta
    lines = [f"Reference key (merged) for {report.get('source_exam')}",
             "Drafted independently by Qwen3.5-397B and Kimi K3.1 Pro and cross-checked item by item; disputed items",
             "went to a blind reconciliation (Kimi) and then a blind tie-break (Gemma 4, 2 of 3 votes); items still",
             "without a majority were removed from grading.", ""]
    for it in items:
        v = verdicts[it["rubric_item"]]
        if v["kept"]:
            lines += [f"=== Item {it['rubric_item']}: {it['rubric_name']} ({it['max_points']} pt) ===", v["answer"].strip(), ""]
    md = "\n".join(lines)
    (d / "solution_merged.md").write_text(md, encoding="utf-8", newline="\n")
    render_pdf(md, f"Reference key (merged): {ws.name}", d / "solution_merged.pdf")
    dropped = [it for it in items if not verdicts[it["rubric_item"]]["kept"]]
    total = sum(it["max_points"] for it in items)
    meta = {"items": verdicts, "workspace": ws.name, "models": {"A": FIRST, "B": KIMI, "aligner": ALIGNER, "resolver": RESOLVER, "tiebreaker": TIEBREAK},
            "n_items": len(items), "dropped_items": [it["rubric_item"] for it in dropped],
            "points_total": total, "points_dropped": sum(it["max_points"] for it in dropped),
            "draft_sha256": hashlib.sha256((d / "solution_ai_draft.md").read_bytes()).hexdigest(),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    save(f_v, meta)
    count = lambda k, v: sum(1 for x in verdicts.values() if x[k] == v)
    return {"exam": ws.name, "items": len(items), "agree": count("compare", "agree"), "partial": count("compare", "partial"),
            "disputed": len(items) - count("compare", "agree") - count("compare", "partial"),
            "tiebroken": sum(1 for x in verdicts.values() if x.get("tiebreak") in ("a", "b", "both")),
            "dropped": len(dropped), "points_dropped": meta["points_dropped"], "points_total": total}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", nargs="+")
    g.add_argument("--exams", nargs="+")
    args = ap.parse_args()
    splits = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    exams = args.exams or [e for s in args.split for e in splits[s]]
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    for e in exams:
        try:
            r = cross_check(client, WS / e)
            pct = 100 * r["points_dropped"] / r["points_total"] if r["points_total"] else 0
            print(f"{e}: {r['items']} items | agree {r['agree']}, partial {r['partial']}, disputed {r['disputed']} "
                  f"-> tie-broken {r['tiebroken']}, dropped {r['dropped']} ({r['points_dropped']}/{r['points_total']} pt, {pct:.0f}%)", flush=True)
        except (SystemExit, Exception) as err:  # noqa: BLE001 - one exam must not stop the rest
            print(f"{e}: FAILED {type(err).__name__}: {str(err)[:150]}", flush=True)


if __name__ == "__main__":
    main()
