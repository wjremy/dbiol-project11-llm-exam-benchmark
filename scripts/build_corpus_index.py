#!/usr/bin/env python3
"""Build a retrieval index from course-material PDFs (student summaries, lecture notes) for harness.py --strategy rag."""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
EMBED_MODEL = "RCP-AIaaS/Qwen/Qwen3-Embedding-8B"


def chunks_of(text: str, size: int, overlap: int):
    text = re.sub(r"[ \t]+", " ", text).strip()
    step = size - overlap
    for i in range(0, max(len(text) - overlap, 1), step):
        piece = text[i:i + size].strip()
        if len(piece) > 100:
            yield piece


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk-chars", type=int, default=1500)
    ap.add_argument("--overlap", type=int, default=250)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    if (args.out / "index.npz").exists():
        raise SystemExit(f"{args.out} already has an index")

    chunks, report = [], {"files": [], "embed_model": EMBED_MODEL, "chunk_chars": args.chunk_chars, "overlap": args.overlap}
    for pdf in args.pdfs:
        doc = pymupdf.open(pdf)
        skipped = 0
        for n, page in enumerate(doc, 1):
            t = page.get_text()
            if len(t.strip()) < 100:
                skipped += 1
                continue
            chunks += [{"source": pdf.name, "page": n, "text": c} for c in chunks_of(t, args.chunk_chars, args.overlap)]
        report["files"].append({"file": pdf.name, "pages": len(doc), "pages_without_text": skipped})
    if not chunks:
        raise SystemExit("No text found (scanned PDFs need OCR first)")

    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=300, max_retries=2)
    vecs = []
    for i in range(0, len(chunks), args.batch):
        r = client.embeddings.create(model=EMBED_MODEL, input=[c["text"] for c in chunks[i:i + args.batch]])
        vecs += [d.embedding for d in r.data]
    emb = np.array(vecs, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "index.npz", embeddings=emb.astype(np.float16))
    (args.out / "chunks.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
                                           encoding="utf-8", newline="\n")
    report["chunks"] = len(chunks)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
