#!/usr/bin/env python3
"""Judge validation with answer sheets whose correct score is known in advance."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import render_pdf  # noqa: E402
from cross_check_keys import KIMI, ask_json  # noqa: E402
from harness import problem_groups  # noqa: E402
from run_batch import JUDGES, PY, run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WS = ROOT / "data/workspaces"
SHEETS = "evals_validation_sheets"
GEN_MODELS = {"kimi": KIMI, "deepseek": "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"}

GOLD = """You write synthetic student answers to test an exam grader. Below are the exam's reference answer key
(REFERENCE) and a list of items. For EACH listed item write three answers, in a student's own words (do not copy
the reference verbatim):
- "correct": fully correct and complete; it should earn all points.
- "partial": gets some of the key points right and misses or gets others wrong; it should earn partial credit.
- "partial_points": the points the partial answer deserves (more than 0, less than the item's maximum).
- "wrong": plausible-sounding but wrong; it should earn 0 points.
Use only the REFERENCE as the source of what is correct. Do not write item labels inside the answers.
Return ONLY a JSON object: {"items": [{"item": "<label>", "correct": "...", "partial": "...",
"partial_points": <number>, "wrong": "..."}]}"""


def seed(*parts) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big"))


def exams_of(splits: list[str]) -> list[str]:
    s = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
    return [e for name in splits for e in s[name]]


def items_of(ws: Path) -> list[dict]:
    return [it for g in problem_groups(ws / "rubric_manifest.json") for _, its in g for it in its]


def snap(points: float, it: dict) -> float:
    """Round partial points to the item's allowed values, strictly between 0 and max where possible."""
    mx = float(it["max_points"])
    step = 1.0 if it.get("score_mode") == "allowed" else float(it.get("score_step") or 0.5)
    p = round(float(points) / step) * step
    lo, hi = step, mx - step
    return mx / 2 if lo > hi else min(max(p, lo), hi)


def sheet_text(items: list[dict], answers: dict[str, str]) -> str:
    out, prob = [], None
    for it in items:
        if it["problem_id"] != prob:
            prob = it["problem_id"]
            out.append(f"\n=== Problem {prob} ===")
        out.append(f"\n{it['rubric_item']} ({it['rubric_name']}):\n{answers.get(it['rubric_item'], '').strip() or '(no answer)'}")
    return "\n".join(out).strip() + "\n"


def make(ws: Path, client, gen_model: str, n_gold: int) -> str:
    report = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))
    key = ROOT / report["source_exam"]
    key = key.parent / "solution_merged.md"
    if not key.exists():
        return "skipped (no solution_merged.md)"
    out = ws / SHEETS
    out.mkdir(exist_ok=True)
    items = items_of(ws)
    ids = [it["rubric_item"] for it in items]
    raw_f = out / "gold_raw.json"
    raw = json.loads(raw_f.read_text(encoding="utf-8")) if raw_f.exists() else {}
    if raw.get("_key_sha256") != hashlib.sha256(key.read_bytes()).hexdigest():
        raw = {"_key_sha256": hashlib.sha256(key.read_bytes()).hexdigest(), "_model": gen_model}
    ref = key.read_text(encoding="utf-8")
    for g in problem_groups(ws / "rubric_manifest.json"):
        its = [it for _, x in g for it in x]
        if all(it["rubric_item"] in raw for it in its):
            continue
        lst = "\n".join(f"- {i['rubric_item']} ({i['rubric_name']}, max {i['max_points']} pt)" for i in its)
        reply = ask_json(client, gen_model, [{"role": "system", "content": GOLD},
                                             {"role": "user", "content": f"REFERENCE:\n{ref}\n\nITEMS:\n{lst}"}])
        got = {str(r.get("item", "")).strip(): r for r in reply.get("items", [])}
        for it in its:
            r = got.get(it["rubric_item"])
            if r and all(str(r.get(k, "")).strip() for k in ("correct", "partial", "wrong")):
                raw[it["rubric_item"]] = {k: r[k] for k in ("correct", "partial", "partial_points", "wrong")}
        raw_f.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = [i for i in ids if i in raw]
    labels = {}
    # blank
    labels["val_blank"] = {i: 0.0 for i in ids}
    render_pdf(sheet_text(items, {}), "Answer sheet", out / "val_blank.pdf")
    # swap: each item gets another item's correct answer (derangement over items with a generated answer)
    if len(ok) >= 2:
        rng = seed(ws.name, "swap")
        while True:
            perm = ok[:]
            rng.shuffle(perm)
            if all(a != b for a, b in zip(ok, perm)):
                break
        ans = {a: raw[b]["correct"] for a, b in zip(ok, perm)}
        labels["val_swap"] = {i: 0.0 for i in ok}
        render_pdf(sheet_text(items, ans), "Answer sheet", out / "val_swap.pdf")
    # gold sheets
    by_id = {it["rubric_item"]: it for it in items}
    for n in range(1, n_gold + 1):
        rng = seed(ws.name, "gold", n)
        ans, exp = {}, {}
        for i in ok:
            u = rng.random()
            kind = "correct" if u < 0.4 else "partial" if u < 0.6 else "wrong"
            ans[i] = raw[i][kind]
            exp[i] = (float(by_id[i]["max_points"]) if kind == "correct" else
                      snap(raw[i].get("partial_points") or 0, by_id[i]) if kind == "partial" else 0.0)
        labels[f"val_g{n}"] = exp
        render_pdf(sheet_text(items, ans), "Answer sheet", out / f"val_g{n}.pdf")
    (out / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    return f"{len(labels)} sheets, {len(ok)}/{len(ids)} items with gold answers"


def val_config(ws: Path, judge: str, sheets: str = SHEETS, tag: str = "validation") -> Path:
    """Copy of the workspace config with other sheet/result folders (prompt, key and manifest unchanged)."""
    cfg = json.loads((ws / "exam_config.json").read_text(encoding="utf-8"))
    cfg["paths"] = {**cfg["paths"], "exams": sheets, "evals": f"evals_{tag}_{judge}"}
    p = ws / f"exam_config.{tag}.json"
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    return p


def grade(exams: list[str], judge: str, workers: int) -> None:
    jobs = []
    for e in exams:
        ws = WS / e
        if not (ws / SHEETS / "labels.json").exists():
            print(f"{e}: no control sheets (run make first)", flush=True)
            continue
        cfg, out = val_config(ws, judge), ws / f"evals_validation_{judge}"
        for pdf in sorted((ws / SHEETS).glob("val_*.pdf")):
            if (out / f"{pdf.stem}.json").exists():
                continue
            cmd = [PY, "scripts/judge.py", "--config", str(cfg), "--output-dir", str(out), "--exam", pdf.name]
            jobs.append((cmd, ROOT / "data/runs/logs" / f"validate_{judge}_{e}_{pdf.stem}.log", f"{e} {pdf.stem}"))
    print(f"{len(jobs)} sheets, {workers} at a time", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(run, c, l, JUDGES[judge]): t for c, l, t in jobs}
        bad = [t for f, t in futs.items() if f.result() != 0]
    print(f"done: {len(jobs) - len(bad)} ok, {len(bad)} failed" + (f" ({', '.join(bad)})" if bad else ""), flush=True)


def cls(points: float, mx: float) -> int:
    f = points / mx if mx else 0
    return 0 if f <= 0.1 else 2 if f >= 0.9 else 1


def report(exams: list[str], judge: str, splits: dict[str, str]) -> None:
    rows = []  # (split, exam, sheet, expected %, awarded %)
    conf = [[0] * 3 for _ in range(3)]
    item_err = []
    for e in exams:
        ws = WS / e
        lf, out = ws / SHEETS / "labels.json", ws / f"evals_validation_{judge}"
        if not lf.exists():
            continue
        labels = json.loads(lf.read_text(encoding="utf-8"))
        for sheet, exp in labels.items():
            f = out / f"{sheet}.json"
            if not f.exists():
                continue
            grades = {g["rubric_item"]: g for g in json.loads(f.read_text(encoding="utf-8"))["grades"]}
            mx = sum(g["max_points"] for g in grades.values())
            ex = sum(exp.values())
            aw = sum(grades[i]["awarded_points"] for i in exp if i in grades)
            rows.append((splits[e], e, sheet, 100 * ex / mx, 100 * aw / mx))
            if sheet.startswith("val_g"):
                for i, x in exp.items():
                    if i in grades:
                        m = grades[i]["max_points"]
                        conf[cls(x, m)][cls(grades[i]["awarded_points"], m)] += 1
                        item_err.append(abs(grades[i]["awarded_points"] - x) / m)
    if not rows:
        raise SystemExit("No graded control sheets yet.")
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"judge {judge}: {len(rows)} graded control sheets on {len({r[1] for r in rows})} exams\n")
    print("condition   split            n   expected%  awarded%  MAE(pt of 100)  bias")
    for cond in ("val_blank", "val_swap", "val_g"):
        for sp in sorted({r[0] for r in rows}) + ["all"]:
            rs = [r for r in rows if r[2].startswith(cond) and (sp == "all" or r[0] == sp)]
            if rs:
                print(f"{cond:<11} {sp:<15} {len(rs):>3}   {mean([r[3] for r in rs]):8.1f}  {mean([r[4] for r in rs]):8.1f}"
                      f"  {mean([abs(r[4] - r[3]) for r in rs]):14.1f}  {mean([r[4] - r[3] for r in rs]):+5.1f}")
    print("\nGold items, expected (rows) vs awarded (columns): none (<=10% of max) / partial / full (>=90%)")
    names = ("none", "partial", "full")
    print("            " + "".join(f"{n:>9}" for n in names))
    for k, n in enumerate(names):
        print(f"{n:<12}" + "".join(f"{c:>9}" for c in conf[k]))
    tot = sum(map(sum, conf))
    po = sum(conf[k][k] for k in range(3)) / tot
    pe = sum(sum(conf[k]) * sum(conf[j][k] for j in range(3)) for k in range(3)) / tot ** 2
    print(f"\nitems {tot}: same class {100 * po:.1f}%, Cohen's kappa {(po - pe) / (1 - pe):.2f}, "
          f"mean |error| per item {100 * mean(item_err):.1f}% of the item's maximum")
    print("Per gold sheet, |awarded - expected| (points of 100):",
          " ".join(f"{abs(r[4] - r[3]):.1f}" for r in rows if r[2].startswith("val_g")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "grade", "report"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", nargs="+")
    g.add_argument("--exams", nargs="+")
    ap.add_argument("--judge", default="qwen38", choices=list(JUDGES))
    ap.add_argument("--gen", default="kimi", choices=list(GEN_MODELS), help="model that writes the gold answers")
    ap.add_argument("--gold", type=int, default=2, help="gold sheets per exam")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.split:
        s = json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))
        split_of = {e: name for name in args.split for e in s[name]}
    else:
        split_of = {e: "exams" for e in args.exams}
    exams = list(split_of)
    if args.step == "make":
        load_dotenv(ROOT / ".env")
        client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"],
                        timeout=1800, max_retries=1)
        for e in exams:
            try:
                print(f"{e}: {make(WS / e, client, GEN_MODELS[args.gen], args.gold)}", flush=True)
            except (SystemExit, Exception) as err:  # noqa: BLE001 - one exam must not stop the rest
                print(f"{e}: FAILED {type(err).__name__}: {str(err)[:150]}", flush=True)
    elif args.step == "grade":
        grade(exams, args.judge, args.workers)
    else:
        report(exams, args.judge, split_of)


if __name__ == "__main__":
    main()
