#!/usr/bin/env python3
"""Have a model (the "test-taker") answer one exam; save its answers as the PDF submission the judge grades."""
from __future__ import annotations
import argparse
import base64
import hashlib
import html
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent

INSTRUCTIONS = """You are taking a university exam. Answer every question and every sub-question.

Rules:
- Label each answer exactly with its question label, e.g. "1(a)", "2(a)(ii)", "3(d)".
- Follow each question's instructions: where only a final answer is requested, give the
  final answer fully simplified; where working is expected, show the key steps concisely.
- Write mathematics in plain text or LaTeX-style notation (e.g. sqrt(2), pi, x^2, \\frac{a}{b}).
- Answer in the language of the exam or in English.
- Do not skip questions. If unsure, give your best answer.
"""


MAX_IMAGES = int(os.getenv("MAX_IMAGES", "16"))  # some Swiss AI endpoints (e.g. Mistral Small) accept at most 16


def page_images(pdf: Path, dpi: int, max_images: int = MAX_IMAGES) -> list[dict]:
    """One PNG per page; if the exam has more pages than the endpoint accepts images, stack
    consecutive pages vertically (2 per image) so the whole exam still fits."""
    doc = pymupdf.open(pdf)
    pix = [p.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False) for p in doc]
    if len(pix) > max_images:
        stacked = []
        for i in range(0, len(pix), 2):
            pair = pix[i:i + 2]
            w, h = max(p.width for p in pair), sum(p.height for p in pair)
            canvas = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, w, h), False)
            canvas.clear_with(255)
            y = 0
            for p in pair:
                p.set_origin(0, y)
                canvas.copy(p, p.irect)
                y += p.height
            stacked.append(canvas)
        pix = stacked
    return [{"type": "image_url", "image_url": {"url": "data:image/png;base64," +
             base64.b64encode(p.tobytes("png")).decode()}} for p in pix]


def render_pdf(text: str, title: str, path: Path) -> None:
    body = f"<h3>{html.escape(title)}</h3><pre style='white-space: pre-wrap; font-size: 10pt'>{html.escape(text)}</pre>"
    story = pymupdf.Story(html=body)
    writer = pymupdf.DocumentWriter(str(path))
    rect, where = pymupdf.paper_rect("a4"), pymupdf.paper_rect("a4") + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True, help="the workspace's RawExams folder")
    ap.add_argument("--name", help="submission name (default: last part of the model id)")
    ap.add_argument("--text", action="store_true", help="send extracted text instead of page images")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=32000)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    name = args.name or args.model.split("/")[-1]
    submission = args.out / f"{name}.pdf"
    answers_dir = args.out.parent / "answers"
    if submission.exists():
        raise SystemExit(f"{submission} exists; choose another --name or remove it deliberately")
    answers_dir.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.text:
        exam_text = "\n\n".join(f"--- Page {i+1} ---\n{p.get_text()}" for i, p in enumerate(pymupdf.open(args.exam)))
        content = [{"type": "text", "text": "The exam (extracted text; formulas may be garbled):\n\n" + exam_text}]
    else:
        content = [{"type": "text", "text": "The exam pages follow as images."}] + page_images(args.exam, args.dpi)

    start = time.monotonic()
    # Stream: Swiss AI's gateway cuts long non-streaming requests (504).
    pieces, finish_reason, usage, reported_model = [], None, None, None
    for chunk in client.chat.completions.create(model=args.model, max_tokens=args.max_tokens, stream=True,
                                                stream_options={"include_usage": True},
                                                messages=[{"role": "system", "content": INSTRUCTIONS},
                                                          {"role": "user", "content": content}]):
        reported_model = chunk.model or reported_model
        usage = getattr(chunk, "usage", None) or usage
        for c in chunk.choices or []:
            if c.delta and c.delta.content:
                pieces.append(c.delta.content)
            finish_reason = c.finish_reason or finish_reason
    elapsed = round(time.monotonic() - start, 1)
    answer = re.sub(r"<think>.*?</think>", "", "".join(pieces), flags=re.S).strip()
    if finish_reason != "stop" or not answer:
        raise SystemExit(f"Unusable response: finish_reason={finish_reason!r}, {len(answer)} chars "
                         "(raise --max-tokens if 'length')")

    (answers_dir / f"{name}.md").write_text(answer, encoding="utf-8", newline="\n")
    render_pdf(answer, f"Submission: {name}", submission)
    meta = {"model": args.model, "reported_model": reported_model, "name": name, "input_mode": "text" if args.text else f"images@{args.dpi}dpi",
            "max_tokens": args.max_tokens, "finish_reason": finish_reason, "elapsed_seconds": elapsed,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "exam_sha256": hashlib.sha256(args.exam.read_bytes()).hexdigest(), "exam_path": str(args.exam),
            "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    (answers_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"{name}: {len(answer)} chars in {elapsed}s -> {submission}")


if __name__ == "__main__":
    main()
