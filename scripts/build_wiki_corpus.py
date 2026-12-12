#!/usr/bin/env python3
"""Build an offline Wikipedia library for the pq_wiki retrieval harness."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/course_materials/wikipedia/articles.jsonl"
OUT = ROOT / "data/corpus/wikipedia_bio"
EMBED_MODEL = "RCP-AIaaS/Qwen/Qwen3-Embedding-8B"
UA = "P11-DSL-ETH-exam-benchmark/1.0 (student research project; offline corpus build)"
API = {"en": "https://en.wikipedia.org/w/api.php", "de": "https://de.wikipedia.org/w/api.php"}
# Seed categories matching the official benchmark courses (Cellular Biochemistry, Proteins and Lipids,
# Concepts in Modern Genetics, Systembiologie).
CATS = {
    "en": ["Biochemistry", "Cell biology", "Molecular biology", "Genetics", "Proteins", "Protein structure", "Lipids",
           "Lipid metabolism", "Membrane biology", "Signal transduction", "Gene expression", "Systems biology"],
    "de": ["Biochemie", "Zellbiologie", "Molekularbiologie", "Genetik", "Protein", "Lipid", "Proteinstruktur",
           "Signaltransduktion", "Genexpression", "Systembiologie"],
}


def api(lang: str, **params) -> dict:
    params.update(format="json", formatversion="2")
    url = API[lang] + "?" + urllib.parse.urlencode(params)
    for attempt in range(60):  # rides out ~1 h of lost connection or throttling
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                time.sleep(0.15)  # polite: well under Wikimedia's limits
                return json.loads(r.read().decode("utf-8"))
        except Exception as err:  # noqa: BLE001 - network hiccup or 429: back off and retry
            wait = min(60, 5 * (attempt + 1))
            print(f"  {lang} request failed ({str(err)[:60]}), waiting {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit(f"{lang}: Wikipedia API not reachable")


def members(lang: str, cat: str, depth: int, seen_cats: set) -> set[str]:
    pages, todo = set(), [(cat, 0)]
    while todo:
        c, d = todo.pop()
        if c in seen_cats:
            continue
        seen_cats.add(c)
        cont = {}
        while True:
            r = api(lang, action="query", list="categorymembers", cmtitle=f"{'Category' if lang == 'en' else 'Kategorie'}:{c}",
                    cmtype="page|subcat", cmlimit="500", **cont)
            for m in r.get("query", {}).get("categorymembers", []):
                if m["ns"] == 0:
                    pages.add(m["title"])
                elif m["ns"] == 14 and d < depth:
                    todo.append((m["title"].split(":", 1)[1], d + 1))
            if "continue" not in r:
                break
            cont = {"cmcontinue": r["continue"]["cmcontinue"]}
    return pages


def chunks_of(text: str, size: int, overlap: int):
    text = re.sub(r"[ \t]+", " ", text).strip()
    for i in range(0, max(len(text) - overlap, 1), size - overlap):
        piece = text[i:i + size].strip()
        if len(piece) > 100:
            yield piece


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=1, help="subcategory levels below each seed category")
    ap.add_argument("--max-articles", type=int, default=6000, help="cap per language")
    ap.add_argument("--max-chars", type=int, default=8000, help="characters kept per article (lead + first sections)")
    ap.add_argument("--chunk-chars", type=int, default=1500)
    ap.add_argument("--overlap", type=int, default=250)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    titles: dict[str, list[str]] = {}
    for lang, cats in CATS.items():
        seen_cats, allp = set(), set()
        for c in cats:
            got = members(lang, c, args.depth, seen_cats)
            print(f"{lang} {c}: {len(got)} articles", flush=True)
            allp |= got
        # random sample with a fixed seed (alphabetical cut-offs would skew topics); same seed -> same snapshot list
        ordered = sorted(allp)
        titles[lang] = sorted(random.Random(0).sample(ordered, min(args.max_articles, len(ordered))))
        print(f"{lang}: {len(allp)} unique articles (keeping {len(titles[lang])})", flush=True)
    if args.dry_run:
        return

    RAW.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if RAW.exists():
        have = {(a["lang"], a["title"]) for a in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())}
    with RAW.open("a", encoding="utf-8", newline="\n") as fh:
        for lang, ts in titles.items():
            todo = [t for t in ts if (lang, t) not in have]
            for n, t in enumerate(todo, 1):
                r = api(lang, action="query", prop="extracts|revisions", rvprop="ids", explaintext="1",
                        exsectionformat="plain", redirects="1", titles=t)
                for p in r.get("query", {}).get("pages", []):
                    text = (p.get("extract") or "").strip()
                    if len(text) > 200:
                        fh.write(json.dumps({"lang": lang, "title": p["title"], "pageid": p.get("pageid"),
                                             "revid": (p.get("revisions") or [{}])[0].get("revid"),
                                             "text": text[: args.max_chars]}, ensure_ascii=False) + "\n")
                if n % 200 == 0:
                    print(f"  {lang}: downloaded {n}/{len(todo)}", flush=True)
                    fh.flush()

    arts = [json.loads(l) for l in RAW.read_text(encoding="utf-8").splitlines()]
    chunks = [{"source": f"Wikipedia ({a['lang']}): {a['title']}", "page": k + 1, "text": c}
              for a in arts for k, c in enumerate(chunks_of(a["text"], args.chunk_chars, args.overlap))]
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=300, max_retries=2)
    vecs = []
    for i in range(0, len(chunks), args.batch):
        for attempt in range(20):
            try:
                r = client.embeddings.create(model=EMBED_MODEL, input=[c["text"] for c in chunks[i:i + args.batch]])
                break
            except RateLimitError:
                time.sleep(62)
        vecs += [d.embedding for d in r.data]
        if (i // args.batch) % 50 == 0:
            print(f"  embedded {i + len(r.data)}/{len(chunks)}", flush=True)
    emb = np.array(vecs, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "index.npz", embeddings=emb.astype(np.float16))
    (OUT / "chunks.jsonl").write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
                                      encoding="utf-8", newline="\n")
    report = {"articles": {lang: sum(a["lang"] == lang for a in arts) for lang in CATS}, "chunks": len(chunks),
              "seed_categories": CATS, "depth": args.depth, "max_chars": args.max_chars, "embed_model": EMBED_MODEL,
              "snapshot_utc": datetime.now(timezone.utc).isoformat()}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
