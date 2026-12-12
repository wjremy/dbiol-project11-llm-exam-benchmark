#!/usr/bin/env python3
"""Draft a reference answer key for an exam that has no official solution (the biology exams)."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import page_images, render_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "RCP-AIaaS/Qwen/Qwen3.5-397B-A17B"

PROMPT = """You are the examiner. Write the official reference solution and marking scheme for this exam.

For every question and sub-question, in exam order:
- Label it exactly as in the exam, e.g. "1(a)", "Frage 3".
- Give the complete correct answer an excellent student would write (key facts, mechanisms, numbers,
  structures described in words), in the exam's language.
- Give the points: use the points printed in the exam; if none are printed, propose a sensible
  allocation and say "(proposed)". Break the points into marking criteria, e.g. "1 P: names X; 1 P: explains Y".
- For multiple choice / true-false, give the correct option(s) and one sentence of justification.
- If a question is ambiguous, unreadable, or depends on a missing figure, say so and give the most
  likely intended answer.
End with the total points. Do not skip questions."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam-dir", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=48000)
    ap.add_argument("--text", action="store_true", help="send the exam's text layer (for text-only models, e.g. GLM-5.3)")
    ap.add_argument("--no-think", action="store_true", help="disable thinking (Qwen); Swiss AI cuts generation at ~15 min")
    ap.add_argument("--validation", action="store_true", help="allow exams WITH an official solution "
                    "(scripts/validate_keys.py: the draft is graded against it; the draft never reads it)")
    args = ap.parse_args()
    exam, out = args.exam_dir / "exam.pdf", args.exam_dir / "solution_ai_draft.pdf"
    if (args.exam_dir / "solution.pdf").exists() and not args.validation:
        raise SystemExit(f"{args.exam_dir} already has an official solution.pdf")
    if out.exists():
        raise SystemExit(f"{out} exists")

    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=3600, max_retries=0)
    if args.text:
        import pymupdf
        exam_text = "\n\n".join(f"--- Page {i+1} ---\n{p.get_text()}" for i, p in enumerate(pymupdf.open(exam)))
        content = "The exam (extracted text; figures are missing):\n\n" + exam_text
    else:
        content = [{"type": "text", "text": "The exam pages follow as images."}] + page_images(exam, args.dpi)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
    start = time.monotonic()
    pieces, finish, usage = [], None, None
    for chunk in client.chat.completions.create(model=args.model, max_tokens=args.max_tokens, stream=True,
                                                stream_options={"include_usage": True}, extra_body=extra,
                                                messages=[{"role": "system", "content": PROMPT},
                                                          {"role": "user", "content": content}]):
        usage = getattr(chunk, "usage", None) or usage
        for c in chunk.choices or []:
            if c.delta and c.delta.content:
                pieces.append(c.delta.content)
            finish = c.finish_reason or finish
    text = re.sub(r"<think>.*?</think>", "", "".join(pieces), flags=re.S).strip()
    if finish != "stop" or not text:
        raise SystemExit(f"Unusable response: finish_reason={finish!r}, {len(text)} chars")
    (args.exam_dir / "solution_ai_draft.md").write_text(text, encoding="utf-8", newline="\n")
    render_pdf(text, f"AI-DRAFTED answer key (NOT reviewed): {args.model}", out)
    (args.exam_dir / "solution_ai_draft.meta.json").write_text(json.dumps({
        "model": args.model, "input": "text" if args.text else f"images@{args.dpi}dpi", "thinking": not args.no_think, "elapsed_seconds": round(time.monotonic() - start, 1),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "exam_sha256": hashlib.sha256(exam.read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "created_utc": datetime.now(timezone.utc).isoformat(), "reviewed_by": None}, indent=2),
        encoding="utf-8", newline="\n")
    print(f"{args.exam_dir.name}: draft written ({len(text)} chars, {round(time.monotonic() - start)} s). Needs human review.")


if __name__ == "__main__":
    main()
