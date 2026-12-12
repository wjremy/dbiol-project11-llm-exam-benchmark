#!/usr/bin/env python3
"""Smoke-test the Swiss AI API using the key in .env. Never prints the key."""
from __future__ import annotations
import argparse
import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
DEMO_PDF = ROOT / "toolkit/examples/minimal_exam/Rubrics/rubric.pdf"
DEFAULT_MODELS = ["gemma-4-31B-it", "Qwen3.5-397B-A17B", "NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "Apertus"]


def short(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"


def resolve(wanted: str, available: list[str]) -> str | None:
    if wanted in available:
        return wanted
    hits = [m for m in available if m.endswith("/" + wanted) or wanted in m]
    return hits[0] if hits else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", help="model id or unique substring (repeatable)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.getenv("SWISSAI_API_KEY", "")
    base = os.getenv("SWISSAI_BASE_URL", "https://api.swissai.svc.cscs.ch/v1/")
    if not key or "REPLACE" in key:
        raise SystemExit("SWISSAI_API_KEY is not set in .env")
    client = OpenAI(api_key=key, base_url=base, timeout=180, max_retries=1)

    models = sorted(m.id for m in client.models.list().data)
    print(f"{len(models)} models available at {base}:")
    for m in models:
        print("  ", m)

    pdf_part = {"type": "input_file", "filename": "rubric.pdf",
                "file_data": "data:application/pdf;base64," + base64.b64encode(DEMO_PDF.read_bytes()).decode()} \
        if DEMO_PDF.exists() else None  # toolkit not checked out: skip the PDF test
    for wanted in args.model or DEFAULT_MODELS:
        model = resolve(wanted, models)
        print(f"\n== {wanted} -> {model or 'NOT FOUND'}")
        if not model:
            continue
        try:
            r = client.chat.completions.create(model=model, max_tokens=50,
                messages=[{"role": "user", "content": "In one sentence: what does ATP synthase do?"}])
            print("  chat     OK :", (r.choices[0].message.content or "").strip()[:150])
        except Exception as e:
            print("  chat     FAIL", short(e))
        try:
            r = client.responses.create(model=model, max_output_tokens=50, input="Reply with the word: ready")
            print("  resp     OK :", (r.output_text or "").strip()[:150])
        except Exception as e:
            print("  resp     FAIL", short(e))
        if pdf_part is None:
            print("  resp+pdf SKIP (toolkit/ missing)")
            continue
        try:
            r = client.responses.create(model=model, max_output_tokens=200, input=[{"role": "user", "content": [
                pdf_part, {"type": "input_text", "text": "What is the total number of points in this rubric? Answer briefly."}]}])
            print("  resp+pdf OK :", (r.output_text or "").strip()[:150])
        except Exception as e:
            print("  resp+pdf FAIL", short(e))


if __name__ == "__main__":
    main()
