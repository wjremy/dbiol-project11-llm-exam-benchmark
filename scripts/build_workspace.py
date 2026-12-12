#!/usr/bin/env python3
"""Build a judge workspace for one exam automatically. Reads only the exam, never the solution."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B"

ANSWER_ONLY_NOTE = "Answer-only item: the exam requires only the final answer, no working."
WORKING_NOTE = ("Working is expected. Provisional team policy (not instructor-approved): award partial credit in the "
                "item's score steps for correct, clearly shown progress; full credit only for a correct final result.")

EXTRACT_PROMPT = """You are preparing a grading scheme. Read ALL exam pages and list every scored item.

Rules:
- Use the finest level at which the exam PRINTS a point value (e.g. "(a) [3 Punkte]" is one item;
  if (a) has sub-parts (i)-(iii) without their own printed points, keep (a) as one item and set subparts=3).
- problem_id: the problem number as printed ("1", "2", ... or "A", "B"); part_id: the part label without
  brackets ("a", "b"; use "main" if the problem has no parts). If parts are nested (e.g. "Aufgabe A" with
  sub-parts a), b) that carry their own points), join the labels with a dot: part_id "A.a".
- Every (problem_id, part_id) pair must be unique, also ignoring upper/lower case.
- name: a short neutral description of what is asked (max 8 words, exam language). Never include an answer.
- max_points: the printed points for that item (number). If the exam prints NO points at all, give every
  item 1 point (equal weighting) and set stated_total_points to null.
- answer_only: true only if the exam says no working/justification is needed for it (or it is multiple choice).
- subparts: number of independently answered sub-parts inside the item (1 if none).
- stated_total_points: the exam's printed total, or the sum of the printed problem totals; null if none printed.
- problem_totals: the printed total per problem, if printed.
Do not solve the exam."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["exam_title", "stated_total_points", "problem_totals", "items"],
          "properties": {
              "exam_title": {"type": "string"},
              "stated_total_points": {"type": ["number", "null"]},
              "problem_totals": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                 "required": ["problem_id", "points"],
                                 "properties": {"problem_id": {"type": "string"}, "points": {"type": "number"}}}},
              "items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                        "required": ["problem_id", "part_id", "name", "max_points", "answer_only", "subparts"],
                        "properties": {"problem_id": {"type": "string"}, "part_id": {"type": "string"},
                                       "name": {"type": "string"}, "max_points": {"type": "number"},
                                       "answer_only": {"type": "boolean"}, "subparts": {"type": "integer"}}}}}}


def label(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", s) or "x"


def same_text(a: Path, b: Path) -> bool:
    """True if most exam pages have exactly the text of a solution page (a solved exam saved as exam.pdf)."""
    norm = lambda t: re.sub(r"\s+", " ", t).strip()
    sol = {norm(p.get_text()) for p in pymupdf.open(b)}
    pages = [norm(p.get_text()) for p in pymupdf.open(a)]
    texty = [t for t in pages if len(t) > 200]
    return bool(texty) and sum(t in sol for t in texty) / len(texty) > 0.8


def copy_rubric(src: Path, dst: Path) -> None:
    """Copy the solution unread. If it has annotations (e.g. handwritten answers as PDF annotations), bake them
    into the page content: the toolkit refuses annotated rubrics, and our judge renders pages anyway."""
    doc = pymupdf.open(src)
    links = sum(len(page.get_links()) for page in doc)
    if links or any(page.first_annot for page in doc):
        for page in doc:  # hyperlinks (e.g. page footers) are not visible content
            for link in page.get_links():
                page.delete_link(link)
        doc.bake(annots=True, widgets=True)
        doc.save(dst, garbage=3, deflate=True)
    else:
        shutil.copyfile(src, dst)


def score_policy(max_points: float, answer_only: bool, subparts: int) -> dict:
    if max_points == 1 or (answer_only and float(max_points).is_integer() and subparts in (1, max_points)):
        return {"score_mode": "allowed", "allowed_points": list(range(0, int(max_points) + 1))}
    if answer_only and subparts > 1 and (max_points / subparts * 2).is_integer():
        step = max_points / subparts
        return {"score_mode": "step", "score_step": step}
    if float(max_points * 2).is_integer():  # float(): int.is_integer() only exists from Python 3.12
        return {"score_mode": "step", "score_step": 0.5}
    return {"score_mode": "continuous"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam-dir", type=Path, required=True, help="folder with exam.pdf and solution.pdf")
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--exam-id", help="default: workspace folder name, upper-cased")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--reference", choices=["official", "ai_draft", "reviewed"], default="official",
                    help="ai_draft: use solution_ai_draft.pdf (scripts/draft_answer_key.py) as File 1, for exams "
                         "without an official solution. Results are provisional until a person reviews the draft.")
    args = ap.parse_args()

    exam_pdf = args.exam_dir / "exam.pdf"
    solution_pdf = args.exam_dir / {"official": "solution.pdf", "ai_draft": "solution_ai_draft.pdf",
                                    "reviewed": "solution_reviewed.pdf"}[args.reference]
    if not solution_pdf.exists():
        raise SystemExit(f"No {solution_pdf.name} in {args.exam_dir}: cannot build a rubric-based workspace yet")
    if exam_pdf.read_bytes() == solution_pdf.read_bytes() or same_text(exam_pdf, solution_pdf):
        raise SystemExit(f"{exam_pdf} looks like the solved exam (same as solution.pdf): no clean questions to test on")
    if args.workspace.exists():
        raise SystemExit(f"{args.workspace} exists; choose a new folder")
    exam_id = args.exam_id or re.sub(r"[^A-Z0-9_]+", "_", args.workspace.name.upper())

    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    pages = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," +
              base64.b64encode(p.get_pixmap(dpi=args.dpi).tobytes("png")).decode()}} for p in pymupdf.open(exam_pdf)]
    print(f"Extracting scored items from {exam_pdf} ({len(pages)} pages) with {args.model} ...", flush=True)
    resp = client.chat.completions.create(
        model=args.model, max_tokens=32000,
        messages=[{"role": "system", "content": EXTRACT_PROMPT},
                  {"role": "user", "content": [{"type": "text", "text": "Exam pages:"}] + pages}],
        response_format={"type": "json_schema", "json_schema": {"name": "exam_items", "strict": True, "schema": SCHEMA}})
    if resp.choices[0].finish_reason != "stop":
        raise SystemExit(f"Extraction incomplete: finish_reason={resp.choices[0].finish_reason!r}")
    text = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.S).strip()
    data = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text))

    items, seen = [], set()
    for it in data["items"]:
        pid, part = label(it["problem_id"]), label(it["part_id"])
        rid = f"{pid}.{part}"
        n = 2
        while rid.lower() in seen:
            rid, n = f"{pid}.{part}{n}", n + 1
        seen.add(rid.lower())
        note = ANSWER_ONLY_NOTE if it["answer_only"] else WORKING_NOTE
        if it["subparts"] > 1:
            note += f" The item has {it['subparts']} sub-parts; split credit evenly across them."
        items.append({"rubric_item": rid, "rubric_name": it["name"].strip()[:80] or rid, "max_points": it["max_points"],
                      "part_id": rid, "problem_id": pid, **score_policy(it["max_points"], it["answer_only"], it["subparts"]),
                      "notes": note, "dependencies": []})
    total = sum(i["max_points"] for i in items)

    checks = {"items_total": total, "stated_total": data["stated_total_points"], "problem_total_mismatches": []}
    for pt in data["problem_totals"]:
        got = sum(i["max_points"] for i in items if i["problem_id"] == label(pt["problem_id"]))
        if abs(got - pt["points"]) > 1e-9:
            checks["problem_total_mismatches"].append({"problem": pt["problem_id"], "printed": pt["points"], "items_sum": got})
    ok = (data["stated_total_points"] is None or abs(total - data["stated_total_points"]) < 1e-9) and not checks["problem_total_mismatches"]

    W = args.workspace
    for sub in ("Rubrics", "Prompts", "RawExams"):
        (W / sub).mkdir(parents=True, exist_ok=True)
    copy_rubric(solution_pdf, W / "Rubrics" / "rubric.pdf")
    shutil.copyfile(ROOT / "toolkit/examples/minimal_exam/Prompts/prompt.template.txt", W / "Prompts" / "prompt.template.txt")
    (W / "rubric_manifest.json").write_text(json.dumps({"exam_id": exam_id, "expected_total_max_points": total, "items": items},
                                                       ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    cfg = json.loads((ROOT / "toolkit/examples/minimal_exam/exam_config.json").read_text(encoding="utf-8"))
    cfg.update({"exam_id": exam_id, "exam_title": data["exam_title"][:200] or exam_id, "approved_for_scoring": True,
                "filename_pattern": "^(?P<id>[A-Za-z0-9_.-]+)$", "identity_mode": "text",
                "rubric_validation": {"mode": "sha256", "approved_sha256": hashlib.sha256((W / "Rubrics/rubric.pdf").read_bytes()).hexdigest()},
                "notes": ((("File 1 is the OFFICIAL SOLUTION document of this exam (questions with model answers), not a "
                          "point-by-point marking scheme. ") if args.reference == "official" else
                          ("File 1 is a reference solution drafted by an AI model and REVIEWED BY A PERSON (no official "
                           "solution exists). Treat it as the answer key. ") if args.reference == "reviewed" else
                          ("File 1 is a REFERENCE SOLUTION DRAFTED BY AN AI MODEL (no official solution exists); it may "
                           "contain mistakes. Where File 1 is clearly wrong or incomplete, grade by scientific correctness "
                           "and flag human review. Its proposed point splits are guidance only; the manifest maxima rule. ")) +
                          "Item list and maxima were extracted automatically from the exam "
                          "by an AI model. The submission is TYPED text produced by an AI model; it labels answers by "
                          "question. Accept mathematically/scientifically equivalent answers and notation. For answer-only "
                          "items do not require working. Partial-credit rules marked 'provisional team policy' are set by "
                          "the project team, not the instructor. No negative marking unless the exam itself states it.")})
    (W / "exam_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    (W / "build_report.json").write_text(json.dumps({"source_exam": str(exam_pdf), "extractor_model": args.model,
        "checks": checks, "consistent": ok, "reference": args.reference,
        "points_assumed": data["stated_total_points"] is None and all(i["max_points"] == 1 for i in items), "extracted": data}, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    subprocess.run([sys.executable, str(ROOT / "toolkit/prepare_exam.py"), "--config", str(W / "exam_config.json")], check=True)

    print(f"\n{exam_id}: {len(items)} items, {total} points (exam states {data['stated_total_points']})")
    for i in items:
        print(f"  {i['rubric_item']:<8} {i['max_points']:>4}  {i['score_mode']:<10} {i['rubric_name']}")
    if not ok:
        print(f"\nCHECK NEEDED: points do not add up: {checks}. Fix rubric_manifest.json by hand, then rerun "
              "toolkit/prepare_exam.py --overwrite.")
        sys.exit(2)
    print("\nConsistent with the exam's printed totals. Workspace ready for scripts/answer_exam.py and scripts/judge.py.")


if __name__ == "__main__":
    main()
