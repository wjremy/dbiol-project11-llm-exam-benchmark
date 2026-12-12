#!/usr/bin/env python3
"""Answer an exam with a harness strategy, as a new submission next to the baseline one."""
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

import numpy as np
import pymupdf
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import INSTRUCTIONS, page_images, render_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EMBED_MODEL = "RCP-AIaaS/Qwen/Qwen3-Embedding-8B"

REFLECT = INSTRUCTIONS + """
You already answered this exam once; your first answer sheet is below the exam pages. Now act as a
careful examiner checking that sheet:
- Re-read every question on the exam pages. Check that every question and sub-question is answered.
- Redo every calculation independently and compare with your first result.
- Check signs, units, special cases, and whether each answer actually answers what was asked.
- Keep answers that are correct; fix the ones that are wrong or incomplete.
Output the COMPLETE final answer sheet (all questions, same labels), not a list of changes."""

REVIEW_REQUEST = """Now check your answer sheet above as a careful examiner would:
- Re-read every question on the exam pages and make sure every question and sub-question is answered.
- Redo every calculation independently and compare with your first result.
- Check signs, units, special cases, and whether each answer answers what was asked.
- Keep correct answers unchanged; fix wrong or incomplete ones.
Output the COMPLETE final answer sheet (all questions, same labels as before), not a list of changes."""

LABEL = re.compile(r"(?m)^\W{0,4}(?:Aufgabe\s*)?\d+\s*[.(]?\s*[a-zA-Z]?\)?")


def labels(text: str) -> int:
    return len(LABEL.findall(text))


RAG = INSTRUCTIONS + """
Before the exam pages you get excerpts from course material (student summaries of the course).
They may help; they may also be incomplete, irrelevant or wrong. Use them only where they fit the
question, and rely on your own knowledge otherwise."""


TYPED_NOTE = """
This is a typed answer sheet. There are no separate sheets, answer boxes or extra paper: write every
answer and all working that the question asks for right here. Never write "see separate sheet"."""


def tile_images(pdf: Path, dpi: int, pages: list[int] | None = None) -> list[dict]:
    import base64
    out = []
    doc = pymupdf.open(pdf)
    for page in (doc[i] for i in (pages if pages is not None else range(len(doc)))):
        r = page.rect
        for y0, y1 in ((0, 0.55), (0.45, 1.0)):
            clip = pymupdf.Rect(r.x0, r.y0 + y0 * r.height, r.x1, r.y0 + y1 * r.height)
            png = page.get_pixmap(dpi=dpi, clip=clip).tobytes("png")
            out.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
    return out


PER_QUESTION = """
You answer ONE problem of this exam per request. You see the whole exam for context, but answer ONLY
the problem named below, with all its sub-questions, using the exam's own labels. Do not answer other
problems."""
REVIEW_ONE = """Now check your answer above as a careful examiner would:
- Re-read this problem on the exam pages and make sure every sub-question is answered.
- Redo every calculation independently and compare with your first result.
- Check signs, units, special cases, and whether each answer answers what was asked.
- Keep correct answers unchanged; fix wrong or incomplete ones.
Output the COMPLETE final answer to this problem (same labels as before), not a list of changes. Do not answer other problems."""
MAX_GROUPS = 12  # at most this many requests per exam; consecutive problems are merged above it

# Harnesses on top of the per_question baseline (2026-11-21 restart). Each works per problem group; requests per
# problem in brackets: pq_prompt (1), pq_rag (1), pq_parallel (3), pq_revision (3), pq_mixture (3), pq_debate (7).
PQ_STRATEGIES = ("pq_prompt", "pq_rag", "pq_textbook", "pq_parallel", "pq_revision", "pq_mixture", "pq_debate", "pq_wiki")
WIKI_NOTE = """
Before the exam pages you get excerpts from Wikipedia articles (English and German) on related topics. They may
help; they may also be irrelevant or imprecise. Use them only where they fit, and rely on your own knowledge otherwise."""
TEXTBOOK_NOTE = """
Before the exam pages you get excerpts from a textbook for this subject. They may help; they may also be
irrelevant to the question. Use them only where they fit, and rely on your own knowledge otherwise."""
PROMPT_PLUS = """
How to answer like a top student:
- Read the whole problem first, including any figure, table or data it refers to.
- Answer EVERY sub-question separately under its own label; never skip one. If unsure, give your best answer.
- Give exactly what is asked: the specific name, term, mechanism, number or structure, then a brief justification.
- Use the points as a guide to depth: more points need more key facts or steps, 1 point needs one precise fact.
- Use correct technical terms. Do not list several alternative answers to hedge; commit to the best one.
- For calculations, show the formula, the numbers with units, and the result."""
COMBINE = """Below are several independent answers to the same exam problem(s). Compare them, work out which statements
are correct, and write ONE final answer that keeps every correct point and fixes or drops wrong ones. Keep the exam's
labels and answer every sub-question. Output only the final answer, not a comparison."""
DEBATE_ROUND = """Other students answered the same problem(s) independently; their answers are below. Consider their
reasoning critically: where they are right and you were wrong, correct your answer; where you are right, keep it.
Output your COMPLETE updated answer (same labels), not a discussion."""
MIXTURE = """Another model also answered this problem; its answer is below. It may be right or wrong. Use it only
where it is correct, and rely on your own reasoning otherwise. Output your COMPLETE final answer (same labels)."""


def usable(new: str, ref: str) -> bool:
    """Guard for combined/revised answers: drop ones that lost much text or many labels (broken generations)."""
    return 0.5 * len(ref) <= len(new) <= 2.5 * len(ref) and labels(new) >= 0.7 * labels(ref)


def problem_groups(manifest: Path) -> list[list[tuple[str, list[dict]]]]:
    items = json.loads(manifest.read_text(encoding="utf-8"))["items"]
    probs: dict[str, list[dict]] = {}
    for it in items:
        probs.setdefault(it["problem_id"], []).append(it)
    plist = list(probs.items())
    size = -(-len(plist) // MAX_GROUPS)
    return [plist[i:i + size] for i in range(0, len(plist), size)]


RATE_LIMIT_WAITS = 12  # Swiss AI allows 15 requests/min; a 429 says "Retry after N seconds"
CONNECTION_WAITS = 45  # 1 min each: rides out a network or endpoint outage of up to ~45 min


def create(client, **kw):
    """chat.completions.create that waits out 429 rate-limit errors (2026-11-09: retrying at once lost 63 of 489
    Mistral and 79 of 489 Apertus per_question_review problems) and connection errors (2026-11-20: a lost
    connection failed every request of an 8-hour run) instead of failing."""
    rate = conn = 0
    while True:
        try:
            return client.chat.completions.create(**kw)
        except RateLimitError as err:
            rate += 1
            if rate > RATE_LIMIT_WAITS:
                raise
            m = re.search(r"[Rr]etry after (\d+)", str(err))
            wait = (int(m.group(1)) if m else 60) + 1 + rate
            print(f"rate limited, waiting {wait}s (wait {rate} of {RATE_LIMIT_WAITS})", flush=True)
        except (APIConnectionError, InternalServerError) as err:  # also covers timeouts (APITimeoutError is a subclass)
            if isinstance(err, APITimeoutError):
                raise  # a 30-min timeout is a model problem, not an outage: don't repeat it
            if isinstance(err, InternalServerError) and getattr(err, "status_code", None) not in (502, 503, 504):
                raise
            conn += 1
            if conn > CONNECTION_WAITS:
                raise
            wait = 60
            print(f"connection error or endpoint unavailable, waiting {wait}s (wait {conn} of {CONNECTION_WAITS})", flush=True)
        time.sleep(wait)


def stream(client, model, messages, max_tokens):
    pieces, finish, usage, reported = [], None, None, None
    for chunk in create(client, model=model, max_tokens=max_tokens, stream=True,
                        stream_options={"include_usage": True}, messages=messages):
        reported = chunk.model or reported
        usage = getattr(chunk, "usage", None) or usage
        for c in chunk.choices or []:
            if c.delta and c.delta.content:
                pieces.append(c.delta.content)
            finish = c.finish_reason or finish
    text = re.sub(r"<think>.*?</think>", "", "".join(pieces), flags=re.S).strip()
    if finish != "stop" or not text:
        raise SystemExit(f"Unusable response: finish_reason={finish!r}, {len(text)} chars (raise --max-tokens if 'length')")
    return text, {"reported_model": reported, "completion_tokens": getattr(usage, "completion_tokens", None),
                  "prompt_tokens": getattr(usage, "prompt_tokens", None)}


def embed_texts(client, texts):
    """Embeddings with the same waits as create() (2026-11-26: 6 of 35 per-problem runs died on a 429 or a network
    drop in the embedding call, which had no retry)."""
    rate = conn = 0
    while True:
        try:
            return client.embeddings.create(model=EMBED_MODEL, input=texts).data
        except RateLimitError:
            rate += 1
            if rate > RATE_LIMIT_WAITS:
                raise
            print(f"embedding rate limited, waiting 61s (wait {rate} of {RATE_LIMIT_WAITS})", flush=True)
        except APIConnectionError:  # includes timeouts and DNS failures
            conn += 1
            if conn > CONNECTION_WAITS:
                raise
            print(f"embedding connection error, waiting 60s (wait {conn} of {CONNECTION_WAITS})", flush=True)
        time.sleep(61)


def retrieve(client, corpus: Path, exam: Path, per_page: int, max_chars: int) -> tuple[str, dict]:
    idx = np.load(corpus / "index.npz")
    emb = idx["embeddings"].astype(np.float32)
    chunks = [json.loads(l) for l in (corpus / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    pages = [p.get_text().strip() for p in pymupdf.open(exam)]
    queries = [t[:4000] for t in pages if len(t) > 80]
    scan = exam.with_name("exam_query_text.txt")  # scanned exams: page transcripts from scripts/make_query_text.py
    if not queries and scan.exists():
        queries = [t.strip()[:4000] for t in scan.read_text(encoding="utf-8").split("\f") if len(t.strip()) > 80]
    if not queries:
        raise SystemExit(f"{exam} has no text layer to build retrieval queries from")
    q = np.array([d.embedding for d in embed_texts(client, queries)], dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    picked: list[int] = []
    for row in q @ emb.T:
        for i in np.argsort(-row)[:per_page]:
            if int(i) not in picked:
                picked.append(int(i))
    out, used = [], 0
    for i in picked:
        c = chunks[i]
        block = f"[{c['source']} p.{c['page']}]\n{c['text']}"
        if used + len(block) > max_chars:
            break
        out.append(block)
        used += len(block)
    return "\n\n---\n\n".join(out), {"corpus": str(corpus), "chunks_used": len(out), "context_chars": used,
                                     "per_page": per_page, "max_chars": max_chars, "queries": len(queries)}


def retrieve_problems(client, corpus: Path, exam: Path, groups, k: int, max_chars: int) -> tuple[list[str], dict]:
    """Per-problem retrieval (2026-11-26, Semeli: "yes retrieval per problem"). One query per request (problem
    group): the item names of its sub-questions (from the manifest, built from the exam only) plus the text of the
    exam page that matches them best. The top-k chunks of that query go into that request only, so every problem
    gets excerpts about its own topic instead of one shared set for the whole exam."""
    idx = np.load(corpus / "index.npz")
    emb = idx["embeddings"].astype(np.float32)
    chunks = [json.loads(l) for l in (corpus / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    pages = [p.get_text().strip()[:4000] for p in pymupdf.open(exam)]
    scan = exam.with_name("exam_query_text.txt")  # scanned exams: page transcripts from scripts/make_query_text.py
    if not any(len(t) > 80 for t in pages) and scan.exists():
        pages = [t.strip()[:4000] for t in scan.read_text(encoding="utf-8").split("\f")]
    pages = [t for t in pages if len(t) > 80]
    names = ["\n".join(f"Problem {pid}: " + "; ".join(i["rubric_name"] for i in its) for pid, its in g) for g in groups]

    def embed(texts):
        v = np.array([d.embedding for d in embed_texts(client, texts)], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    nq = embed(names)
    if pages:  # add the best-matching exam page to each query (item names alone are short)
        best = (nq @ embed(pages).T).argmax(axis=1)
        nq = embed([f"{n}\n\n{pages[int(b)]}" for n, b in zip(names, best)])
    out, sizes = [], []
    for row in nq @ emb.T:
        blocks, used = [], 0
        for i in np.argsort(-row)[:k]:
            c = chunks[int(i)]
            block = f"[{c['source']} p.{c['page']}]\n{c['text']}"
            if used + len(block) > max_chars:
                break
            blocks.append(block)
            used += len(block)
        out.append("\n\n---\n\n".join(blocks))
        sizes.append(used)
    return out, {"corpus": str(corpus), "retrieval": "problem", "per_problem_k": k, "max_chars_per_request": max_chars,
                 "context_chars_per_request": sizes, "page_text_in_query": bool(pages)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", required=True, choices=["reflect", "review", "text", "tiles", "hires", "hires_text", "rag",
                                                          "per_question", "per_question_review", *PQ_STRATEGIES])
    ap.add_argument("--partner", help="pq_mixture: model id of the second model whose answer is shown")
    ap.add_argument("--exam", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True, help="the workspace's RawExams folder")
    ap.add_argument("--corpus", type=Path, help="rag: folder with index.npz + chunks.jsonl")
    ap.add_argument("--per-page", type=int, default=4, help="rag: chunks retrieved per exam page")
    ap.add_argument("--max-context-chars", type=int, default=24000)
    ap.add_argument("--retrieval", choices=["page", "problem"], default="page",
                    help="pq_rag/pq_textbook/pq_wiki: one shared set of excerpts from per-page queries (page, the "
                         "original) or separate excerpts per problem (problem; sheet name gets _pp)")
    ap.add_argument("--per-problem", type=int, default=8, help="retrieval problem: chunks per problem")
    ap.add_argument("--max-problem-chars", type=int, default=12000, help="retrieval problem: excerpt cap per request")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--sample", type=int, default=1, help="repeat index; >1 adds _s<k> to the name (leaderboard averages samples)")
    args = ap.parse_args()

    base = args.model.split("/")[-1]
    per_problem = args.retrieval == "problem" and args.strategy in ("pq_rag", "pq_textbook", "pq_wiki")
    name = f"{base}__{args.strategy}" + ("_pp" if per_problem else "") + (f"_s{args.sample}" if args.sample > 1 else "")
    answers_dir = args.out.parent / "answers"
    submission = args.out / f"{name}.pdf"
    if submission.exists():
        raise SystemExit(f"{submission} exists")
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    images = page_images(args.exam, args.dpi)
    extra: dict = {}

    if args.strategy == "reflect":
        first = answers_dir / f"{base}.md"
        if not first.exists():
            raise SystemExit(f"reflect needs the vanilla answer sheet {first} (run answer_exam.py first)")
        first_text = first.read_text(encoding="utf-8")
        messages = [{"role": "system", "content": REFLECT},
                    {"role": "user", "content": [{"type": "text", "text": "The exam pages follow as images."}] + images +
                     [{"type": "text", "text": "YOUR FIRST ANSWER SHEET:\n\n" + first_text}]}]
        extra = {"first_answer_sha256": hashlib.sha256(first_text.encode()).hexdigest()}
        system = REFLECT
    elif args.strategy == "text":
        layer = "\n\n".join(f"--- Page {i+1} ---\n{p.get_text()}" for i, p in enumerate(pymupdf.open(args.exam)))
        messages = [{"role": "system", "content": INSTRUCTIONS},
                    {"role": "user", "content": [{"type": "text", "text": "The exam pages follow as images."}] + images +
                     [{"type": "text", "text": "The same exam as extracted text (formulas may be garbled; "
                       "use it to read small print, and the images for layout and figures):\n\n" + layer}]}]
        system = INSTRUCTIONS
    elif args.strategy == "tiles":
        tiles = tile_images(args.exam, args.dpi)
        messages = [{"role": "system", "content": INSTRUCTIONS},
                    {"role": "user", "content": [{"type": "text", "text": "The exam pages follow as images; each page "
                     "is split into an overlapping top half and bottom half, in reading order."}] + tiles}]
        system = INSTRUCTIONS
    elif args.strategy in ("hires", "hires_text"):
        from answer_exam import MAX_IMAGES
        doc = pymupdf.open(args.exam)
        per = max(1, MAX_IMAGES // 2)
        groups = [list(range(i, min(i + per, len(doc)))) for i in range(0, len(doc), per)]
        system = INSTRUCTIONS + TYPED_NOTE
        if len(groups) > 1:
            system += ("\nYou see only part of the exam (some pages). Answer every question that appears on these "
                       "pages, including questions whose text started on the previous page. Do not answer questions "
                       "from other pages.")
        extra = {"chunks": len(groups), "pages_per_chunk": per}
        messages = []
        for g in groups:
            content = [{"type": "text", "text": f"Exam pages {g[0] + 1}-{g[-1] + 1} of {len(doc)} follow as images; each page "
                        "is split into an overlapping top half and bottom half, in reading order."}] + tile_images(args.exam, args.dpi, g)
            if args.strategy == "hires_text":
                layer = "\n\n".join(f"--- Page {i + 1} ---\n{doc[i].get_text()}" for i in g)
                content.append({"type": "text", "text": "The same pages as extracted text (formulas may be garbled; use it "
                                "to read small print, and the images for layout and figures):\n\n" + layer})
            messages.append([{"role": "system", "content": system}, {"role": "user", "content": content}])
    elif args.strategy in ("per_question", "per_question_review", *PQ_STRATEGIES):
        manifest = args.out.parent / "rubric_manifest.json"
        if not manifest.exists():
            raise SystemExit(f"{args.strategy} needs {manifest} (build_workspace.py)")
        if args.strategy == "pq_mixture" and not args.partner:
            raise SystemExit("pq_mixture needs --partner")
        groups = problem_groups(manifest)
        system = INSTRUCTIONS + TYPED_NOTE + PER_QUESTION + (PROMPT_PLUS if args.strategy == "pq_prompt" else "")
        base_head = [{"type": "text", "text": "The exam pages follow as images."}]
        heads = [base_head] * len(groups)
        if args.strategy in ("pq_rag", "pq_textbook", "pq_wiki"):
            if not args.corpus:
                raise SystemExit(f"{args.strategy} needs --corpus")
            system += {"pq_textbook": TEXTBOOK_NOTE, "pq_wiki": WIKI_NOTE}.get(args.strategy, "\n" + RAG[len(INSTRUCTIONS):])
            label = {"pq_textbook": "TEXTBOOK EXCERPTS", "pq_wiki": "WIKIPEDIA EXCERPTS"}.get(args.strategy, "COURSE MATERIAL EXCERPTS")
            if per_problem:
                contexts, extra = retrieve_problems(client, args.corpus, args.exam, groups, args.per_problem, args.max_problem_chars)
            else:
                context, extra = retrieve(client, args.corpus, args.exam, args.per_page, args.max_context_chars)
                contexts = [context] * len(groups)
            heads = [[{"type": "text", "text": f"{label}:\n\n" + c}] + base_head for c in contexts]
        messages = []
        for g, head in zip(groups, heads):
            ask = "\n".join(f"Problem {pid}: sub-questions " + ", ".join(
                f"{i['rubric_item']} ({i['rubric_name']}, {i['max_points']} pt)" for i in its) for pid, its in g)
            messages.append(([pid for pid, _ in g], [
                {"role": "system", "content": system},
                {"role": "user", "content": head + images +
                 [{"type": "text", "text": "Answer ONLY this (these) problem(s) now:\n" + ask}]}]))
        extra.update({"requests": len(groups), "problems": sum(len(g) for g in groups)})
    elif args.strategy == "review":
        first = answers_dir / f"{base}.md"
        if not first.exists():
            raise SystemExit(f"review needs the vanilla answer sheet {first} (run answer_exam.py first)")
        first_text = first.read_text(encoding="utf-8")
        messages = [{"role": "system", "content": INSTRUCTIONS},
                    {"role": "user", "content": [{"type": "text", "text": "The exam pages follow as images."}] + images},
                    {"role": "assistant", "content": first_text},
                    {"role": "user", "content": REVIEW_REQUEST}]
        extra = {"first_answer_sha256": hashlib.sha256(first_text.encode()).hexdigest()}
        system = INSTRUCTIONS + "\n" + REVIEW_REQUEST
    else:
        if not args.corpus:
            raise SystemExit("rag needs --corpus")
        context, extra = retrieve(client, args.corpus, args.exam, args.per_page, args.max_context_chars)
        messages = [{"role": "system", "content": RAG},
                    {"role": "user", "content": [{"type": "text", "text": "COURSE MATERIAL EXCERPTS:\n\n" + context},
                                                 {"type": "text", "text": "The exam pages follow as images."}] + images}]
        system = RAG

    start = time.monotonic()
    if args.strategy in ("hires", "hires_text"):
        parts, usage = [], {"completion_tokens": 0, "prompt_tokens": 0}
        for msgs in messages:
            text, u = stream(client, args.model, msgs, args.max_tokens)
            parts.append(text)
            for k in ("completion_tokens", "prompt_tokens"):
                usage[k] += u.get(k) or 0
            usage["reported_model"] = u.get("reported_model")
        answer = "\n\n".join(parts)
    elif args.strategy in ("per_question", "per_question_review", *PQ_STRATEGIES):
        parts, usage, failed, no_answer = [], {"completion_tokens": 0, "prompt_tokens": 0}, [], []
        checks = {"revised": 0, "kept_first": 0, "check_failed": 0}

        last_err = {"msg": ""}

        def call(msgs, model=None, what=""):
            """One request, two tries; returns text or None. Adds token usage."""
            for attempt in (1, 2):
                try:
                    t, u = stream(client, model or args.model, msgs, args.max_tokens)
                    for k in ("completion_tokens", "prompt_tokens"):
                        usage[k] += u.get(k) or 0
                    usage["reported_model"] = usage.get("reported_model") or u.get("reported_model")
                    return t
                except (SystemExit, Exception) as err:  # noqa: BLE001 - one failed request must not sink the exam
                    last_err["msg"] = str(err)
                    print(f"problem(s) {pids} {what}attempt {attempt} failed: {str(err)[:150]}", flush=True)
            return None

        def follow_up(msgs, first, prompt):
            return msgs + [{"role": "assistant", "content": first}, {"role": "user", "content": prompt}]

        def harness_step(msgs, first):
            """Extra requests of the pq_* harnesses; returns the final answer (or the first one if a step breaks)."""
            s = args.strategy
            if s in ("per_question", "pq_prompt", "pq_rag", "pq_textbook", "pq_wiki"):
                return first
            if s == "pq_revision":
                cur = first
                for rnd in (1, 2):
                    new = call(follow_up(msgs, cur, REVIEW_ONE), what=f"revision {rnd} ")
                    if new and usable(new, cur):
                        cur = new; checks["revised"] += 1
                    else:
                        checks["kept_first" if new else "check_failed"] += 1
                return cur
            if s == "pq_parallel":
                second = call(msgs, what="sample 2 ")
                if not second:
                    checks["check_failed"] += 1; return first
                answers = [first, second]
            elif s == "pq_mixture":
                other = call(msgs, model=args.partner, what="partner ")
                if not other:
                    checks["check_failed"] += 1; return first
                new = call(follow_up(msgs, first, MIXTURE + "\n\nOTHER MODEL'S ANSWER:\n" + other), what="mixture ")
                ok = bool(new) and usable(new, first)
                checks["revised" if ok else "kept_first"] += 1
                return new if ok else first
            else:  # pq_debate: 3 agents, 1 round, then combine
                agents = [first] + [call(msgs, what=f"agent {k} ") for k in (2, 3)]
                agents = [a for a in agents if a]
                if len(agents) < 2:
                    checks["check_failed"] += 1; return first
                rnd = []
                for k, own in enumerate(agents):
                    others = "\n\n".join(f"OTHER ANSWER {j + 1}:\n{o}" for j, o in enumerate(agents) if j != k)
                    new = call(follow_up(msgs, own, DEBATE_ROUND + "\n\n" + others), what=f"debate {k + 1} ")
                    rnd.append(new if new and usable(new, own) else own)
                answers = rnd
            merged = call(follow_up(msgs, answers[0], COMBINE + "\n\n" + "\n\n".join(
                f"ANSWER {k + 1}:\n{a}" for k, a in enumerate(answers))), what="combine ")
            ok = bool(merged) and usable(merged, first)
            checks["revised" if ok else "kept_first"] += 1
            return merged if ok else answers[0]

        for pids, msgs in messages:
            text = call(msgs)
            if text is None and "finish_reason='length'" in last_err["msg"]:
                # The model itself never finished (thinking loop up to the token cap, twice): a real non-answer that
                # scores 0 like a blank answer, NOT an infrastructure failure, so run_batch does not retry it.
                no_answer.append(pids)
                text = "\n".join(f"Problem {pid}: (no answer: the model did not finish within the token limit)" for pid in pids)
            elif text is None:
                failed.append(pids)
                text = "\n".join(f"Problem {pid}: (no answer: request failed)" for pid in pids)
            elif args.strategy in PQ_STRATEGIES:
                text = harness_step(msgs, text)
            if args.strategy == "per_question_review" and pids not in failed:
                second = None
                chat = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": REVIEW_ONE}]
                for attempt in (1, 2):
                    try:
                        second, u2 = stream(client, args.model, chat, args.max_tokens)
                        break
                    except (SystemExit, Exception) as err:  # noqa: BLE001 - a failed check keeps the first answer
                        print(f"problem(s) {pids} check attempt {attempt} failed: {str(err)[:150]}", flush=True)
                if second is None:
                    checks["check_failed"] += 1
                else:
                    for k in ("completion_tokens", "prompt_tokens"):
                        usage[k] += u2.get(k) or 0
                    if 0.5 * len(text) <= len(second) <= 2 * len(text) and labels(second) >= 0.7 * labels(text):
                        text = second
                        checks["revised"] += 1
                    else:
                        checks["kept_first"] += 1
            parts.append(text)
        if len(failed) + len(no_answer) == len(messages):
            raise SystemExit(f"{args.strategy}: every request failed")
        extra["failed_problems"] = failed
        extra["no_answer_token_limit"] = no_answer
        if args.strategy == "per_question_review" or args.strategy in PQ_STRATEGIES:
            extra["checks"] = checks
        if args.partner:
            extra["partner"] = args.partner
        answer = "\n\n".join(parts)
    else:
        answer, usage = stream(client, args.model, messages, args.max_tokens)
    elapsed = round(time.monotonic() - start, 1)
    if args.strategy == "review":
        n1, n2 = labels(first_text), labels(answer)
        kept = len(answer) < 0.5 * len(first_text) or n2 < 0.7 * n1
        extra.update({"first_chars": len(first_text), "revised_chars": len(answer), "first_labels": n1,
                      "revised_labels": n2, "kept_first": kept})
        if kept:
            answer = first_text
    answers_dir.mkdir(parents=True, exist_ok=True)
    (answers_dir / f"{name}.md").write_text(answer, encoding="utf-8", newline="\n")
    render_pdf(answer, f"Submission: {name}", submission)
    meta = {"model": args.model, "name": name, "strategy": args.strategy, "input_mode": f"images@{args.dpi}dpi",
            "max_tokens": args.max_tokens, "elapsed_seconds": elapsed, **usage, **extra,
            "exam_sha256": hashlib.sha256(args.exam.read_bytes()).hexdigest(), "exam_path": str(args.exam),
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    (answers_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"{name}: {len(answer)} chars in {elapsed}s -> {submission}")


if __name__ == "__main__":
    main()
