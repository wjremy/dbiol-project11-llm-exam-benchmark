#!/usr/bin/env python3
"""Answer an exam one problem per request, as the baseline (per_question) or inside a harness (pq_*)."""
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
MAX_GROUPS = 12
RATE_LIMIT_WAITS, CONNECTION_WAITS = 12, 45
LABEL = re.compile(r"(?m)^\W{0,4}(?:Aufgabe\s*)?\d+\s*[.(]?\s*[a-zA-Z]?\)?")
RETRIEVAL = {"pq_textbook": "TEXTBOOK EXCERPTS", "pq_wiki": "WIKIPEDIA EXCERPTS"}
STRATEGIES = ("per_question", "pq_prompt", "pq_textbook", "pq_wiki", "pq_parallel", "pq_revision", "pq_mixture", "pq_debate")

TYPED_NOTE = """
This is a typed answer sheet. There are no separate sheets, answer boxes or extra paper: write every
answer and all working that the question asks for right here. Never write "see separate sheet"."""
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
    return 0.5 * len(ref) <= len(new) <= 2.5 * len(ref) and len(LABEL.findall(new)) >= 0.7 * len(LABEL.findall(ref))


def problem_groups(manifest: Path) -> list[list[tuple[str, list[dict]]]]:
    probs: dict[str, list[dict]] = {}
    for it in json.loads(manifest.read_text(encoding="utf-8"))["items"]:
        probs.setdefault(it["problem_id"], []).append(it)
    plist = list(probs.items())
    size = -(-len(plist) // MAX_GROUPS)
    return [plist[i:i + size] for i in range(0, len(plist), size)]


def with_retry(fn, **kw):
    rate = conn = 0
    while True:
        try:
            return fn(**kw)
        except RateLimitError as err:
            rate += 1
            if rate > RATE_LIMIT_WAITS:
                raise
            m = re.search(r"[Rr]etry after (\d+)", str(err))
            wait = (int(m.group(1)) if m else 60) + 1 + rate
        except (APIConnectionError, InternalServerError) as err:
            if isinstance(err, APITimeoutError) or (
                    isinstance(err, InternalServerError) and getattr(err, "status_code", None) not in (502, 503, 504)):
                raise
            conn += 1
            if conn > CONNECTION_WAITS:
                raise
            wait = 60
        print(f"waiting {wait}s (rate limit {rate}, connection {conn})", flush=True)
        time.sleep(wait)


def stream(client, model, messages, max_tokens):
    pieces, finish, usage, reported = [], None, None, None
    for chunk in with_retry(client.chat.completions.create, model=model, max_tokens=max_tokens, stream=True,
                            stream_options={"include_usage": True}, messages=messages):
        reported = chunk.model or reported
        usage = getattr(chunk, "usage", None) or usage
        for c in chunk.choices or []:
            if c.delta and c.delta.content:
                pieces.append(c.delta.content)
            finish = c.finish_reason or finish
    text = re.sub(r"<think>.*?</think>", "", "".join(pieces), flags=re.S).strip()
    if finish != "stop" or not text:
        raise SystemExit(f"Unusable response: finish_reason={finish!r}, {len(text)} chars")
    return text, {"reported_model": reported, "completion_tokens": getattr(usage, "completion_tokens", None),
                  "prompt_tokens": getattr(usage, "prompt_tokens", None)}


def embed(client, texts):
    v = np.array([d.embedding for d in with_retry(client.embeddings.create, model=EMBED_MODEL, input=texts).data],
                 dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def exam_pages(exam: Path) -> list[str]:
    pages = [p.get_text().strip()[:4000] for p in pymupdf.open(exam)]
    scan = exam.with_name("exam_query_text.txt")
    if not any(len(t) > 80 for t in pages) and scan.exists():
        pages = [t.strip()[:4000] for t in scan.read_text(encoding="utf-8").split("\f")]
    return [t for t in pages if len(t) > 80]


def top_chunks(order, chunks, max_chars):
    blocks, used = [], 0
    for i in order:
        c = chunks[int(i)]
        block = f"[{c['source']} p.{c['page']}]\n{c['text']}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return blocks, used


def retrieve(client, corpus: Path, exam: Path, groups, per_problem: bool, k: int, max_chars: int):
    emb = np.load(corpus / "index.npz")["embeddings"].astype(np.float32)
    chunks = [json.loads(line) for line in (corpus / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    pages = exam_pages(exam)
    if not per_problem:
        if not pages:
            raise SystemExit(f"{exam} has no text to build retrieval queries from")
        picked = dict.fromkeys(int(i) for row in embed(client, pages) @ emb.T for i in np.argsort(-row)[:k])
        blocks, used = top_chunks(picked, chunks, max_chars)
        return ["\n\n---\n\n".join(blocks)] * len(groups), {"retrieval": "page", "context_chars": used}
    names = ["\n".join(f"Problem {pid}: " + "; ".join(i["rubric_name"] for i in its) for pid, its in g) for g in groups]
    q = embed(client, names)
    if pages:
        best = (q @ embed(client, pages).T).argmax(axis=1)
        q = embed(client, [f"{n}\n\n{pages[int(b)]}" for n, b in zip(names, best)])
    out, sizes = [], []
    for row in q @ emb.T:
        blocks, used = top_chunks(np.argsort(-row)[:k], chunks, max_chars)
        out.append("\n\n---\n\n".join(blocks))
        sizes.append(used)
    return out, {"retrieval": "problem", "context_chars_per_request": sizes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategy", required=True, choices=STRATEGIES)
    ap.add_argument("--partner", help="pq_mixture: model whose answer is shown")
    ap.add_argument("--exam", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True, help="the workspace's RawExams folder")
    ap.add_argument("--corpus", type=Path, help="retrieval: folder with index.npz + chunks.jsonl")
    ap.add_argument("--retrieval", choices=["page", "problem"], default="page")
    ap.add_argument("--per-page", type=int, default=4)
    ap.add_argument("--max-context-chars", type=int, default=24000)
    ap.add_argument("--per-problem", type=int, default=8)
    ap.add_argument("--max-problem-chars", type=int, default=12000)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--sample", type=int, default=1)
    args = ap.parse_args()
    s = args.strategy
    per_problem = args.retrieval == "problem" and s in RETRIEVAL
    base = args.model.split("/")[-1]
    name = f"{base}__{s}" + ("_pp" if per_problem else "") + (f"_s{args.sample}" if args.sample > 1 else "")
    answers_dir, submission = args.out.parent / "answers", args.out / f"{name}.pdf"
    manifest = args.out.parent / "rubric_manifest.json"
    if submission.exists():
        raise SystemExit(f"{submission} exists")
    if not manifest.exists():
        raise SystemExit(f"needs {manifest} (build_workspace.py)")
    if s == "pq_mixture" and not args.partner:
        raise SystemExit("pq_mixture needs --partner")
    if s in RETRIEVAL and not args.corpus:
        raise SystemExit(f"{s} needs --corpus")
    load_dotenv(ROOT / ".env")
    client = OpenAI(api_key=os.environ["SWISSAI_API_KEY"], base_url=os.environ["SWISSAI_BASE_URL"], timeout=1800, max_retries=1)
    images = page_images(args.exam, args.dpi)
    groups = problem_groups(manifest)
    system = INSTRUCTIONS + TYPED_NOTE + PER_QUESTION + (PROMPT_PLUS if s == "pq_prompt" else "")
    head = [{"type": "text", "text": "The exam pages follow as images."}]
    heads, extra = [head] * len(groups), {}
    if s in RETRIEVAL:
        system += {"pq_textbook": TEXTBOOK_NOTE, "pq_wiki": WIKI_NOTE}[s]
        k, cap = (args.per_problem, args.max_problem_chars) if per_problem else (args.per_page, args.max_context_chars)
        contexts, extra = retrieve(client, args.corpus, args.exam, groups, per_problem, k, cap)
        heads = [[{"type": "text", "text": f"{RETRIEVAL[s]}:\n\n" + c}] + head for c in contexts]
    usage, failed, no_answer, parts = {"completion_tokens": 0, "prompt_tokens": 0}, [], [], []
    checks = {"revised": 0, "kept_first": 0, "check_failed": 0}
    last_err = ""

    def call(msgs, model=None):
        nonlocal last_err
        for attempt in (1, 2):
            try:
                t, u = stream(client, model or args.model, msgs, args.max_tokens)
                for key in ("completion_tokens", "prompt_tokens"):
                    usage[key] += u.get(key) or 0
                usage["reported_model"] = usage.get("reported_model") or u.get("reported_model")
                return t
            except (SystemExit, Exception) as err:  # noqa: BLE001
                last_err = str(err)
                print(f"attempt {attempt} failed: {last_err[:150]}", flush=True)
        return None

    def follow(msgs, first, prompt):
        return msgs + [{"role": "assistant", "content": first}, {"role": "user", "content": prompt}]

    def keep(new, ref):
        ok = bool(new) and usable(new, ref)
        checks["revised" if ok else "kept_first" if new else "check_failed"] += 1
        return new if ok else ref

    def harness_step(msgs, first):
        if s == "pq_revision":
            for _ in (1, 2):
                first = keep(call(follow(msgs, first, REVIEW_ONE)), first)
            return first
        if s == "pq_mixture":
            other = call(msgs, model=args.partner)
            return keep(other and call(follow(msgs, first, MIXTURE + "\n\nOTHER MODEL'S ANSWER:\n" + other)), first)
        if s == "pq_parallel":
            answers = [a for a in (first, call(msgs)) if a]
        else:
            agents = [a for a in (first, call(msgs), call(msgs)) if a]
            answers = [keep(call(follow(msgs, own, DEBATE_ROUND + "\n\n" + "\n\n".join(
                f"OTHER ANSWER {j + 1}:\n{o}" for j, o in enumerate(agents) if j != k))), own)
                for k, own in enumerate(agents)] if len(agents) > 1 else agents
        if len(answers) < 2:
            checks["check_failed"] += 1
            return first
        merged = call(follow(msgs, answers[0], COMBINE + "\n\n" + "\n\n".join(
            f"ANSWER {k + 1}:\n{a}" for k, a in enumerate(answers))))
        ok = bool(merged) and usable(merged, first)
        checks["revised" if ok else "kept_first"] += 1
        return merged if ok else answers[0]

    start = time.monotonic()
    for g, h in zip(groups, heads):
        pids = [pid for pid, _ in g]
        ask = "\n".join(f"Problem {pid}: sub-questions " + ", ".join(
            f"{i['rubric_item']} ({i['rubric_name']}, {i['max_points']} pt)" for i in its) for pid, its in g)
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": h + images + [{"type": "text", "text": "Answer ONLY this (these) problem(s) now:\n" + ask}]}]
        text = call(msgs)
        if text is None:
            limit = "finish_reason='length'" in last_err
            (no_answer if limit else failed).append(pids)
            reason = "the model did not finish within the token limit" if limit else "request failed"
            text = "\n".join(f"Problem {pid}: (no answer: {reason})" for pid in pids)
        elif s not in ("per_question", "pq_prompt", *RETRIEVAL):
            text = harness_step(msgs, text)
        parts.append(text)
    if len(failed) + len(no_answer) == len(groups):
        raise SystemExit(f"{s}: every request failed")
    answer = "\n\n".join(parts)
    elapsed = round(time.monotonic() - start, 1)
    answers_dir.mkdir(parents=True, exist_ok=True)
    (answers_dir / f"{name}.md").write_text(answer, encoding="utf-8", newline="\n")
    render_pdf(answer, f"Submission: {name}", submission)
    meta = {"model": args.model, "name": name, "strategy": s, "input_mode": f"images@{args.dpi}dpi",
            "max_tokens": args.max_tokens, "elapsed_seconds": elapsed, **usage, **extra, "checks": checks,
            "requests": len(groups), "failed_problems": failed, "no_answer_token_limit": no_answer, "partner": args.partner,
            "exam_sha256": hashlib.sha256(args.exam.read_bytes()).hexdigest(), "exam_path": str(args.exam),
            "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    (answers_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"{name}: {len(answer)} chars in {elapsed}s -> {submission}")


if __name__ == "__main__":
    main()
