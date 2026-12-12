#!/usr/bin/env python3
"""Transcribe scanned exam pages (no text layer) so retrieval harnesses can build search queries."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import stream  # noqa: E402  (waits out rate limits and outages)
from run_batch import WS, exam_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B"
PROMPT = ("Transcribe all text on this exam page verbatim, in its original language. Plain text only; no comments, "
          "no answers, no translation. For figures, write only their visible labels.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exams", nargs="+", required=True)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    for e in args.exams:
        pdf = exam_pdf(WS / e)
        out = pdf.with_name("exam_query_text.txt")
        if out.exists():
            print(f"{e}: already done")
            continue
        pages = []
        for n, page in enumerate(pymupdf.open(pdf), 1):
            png = page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False).tobytes("png")
            import base64
            img = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
            text, _ = stream(client, MODEL, [{"role": "user", "content": [img, {"type": "text", "text": PROMPT}]}], 16000)
            pages.append(text.strip())
        out.write_text("\f".join(pages), encoding="utf-8", newline="\n")
        print(f"{e}: {len(pages)} pages, {sum(map(len, pages))} chars -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
