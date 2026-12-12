#!/usr/bin/env python3
"""Run test-takers and/or the judge over a set of exam workspaces, in parallel."""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
WS = ROOT / "data/workspaces"
EXAM_DIRS = ROOT / "data/exams"

# Short name -> Swiss AI model id. Exam pages are sent as images, except for TEXT_ONLY models (exam text layer).
# 2026-11-21 restart (official exams): test-takers Mistral Small 3.2, Apertus 70B, GLM-5.3 Flash, DeepSeek V4.1 Flash
# (Qwen3.8 dropped as a test-taker because it is the judge; its baseline sheets stay unused). Full
# GLM-5.3 is text-only on Swiss AI ("not a multimodal model", 2026-11-21), so the image-reading Flash is used.
# The one GLM-drafted key's exam is not in the official set. Qwen3.8 is also the judge: report it with that caveat.
MODELS = {
    "qwen38": "SwissAI-Research/Qwen/Qwen3.8-27B",
    "glm": "CSCS-Inference/zai-org/GLM-5.3-Flash",
    "gemma": "CSCS-Inference/google/gemma-4-31B-it",
    "deepseek": "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",  # renamed by Swiss AI (old id returns 503 since ~6 Nov; found 2026-11-21)
    "kimi": "CSCS-Inference/moonshotai/Kimi-K2.7-Code",
    "mistral": "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "qwen36": "RCP-AIaaS/Qwen/Qwen3.6-35B-A3B",
    # Swiss open model (EPFL/ETH/CSCS). Id verified 2026-11-05 (check_swissai.py). A "-thinking" variant also exists;
    # override with APERTUS_MODEL in .env.
    "apertus": os.getenv("APERTUS_MODEL", "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"),
}
# Models without image input get answer_exam.py --text (scanned exams without a text layer can't be used).
# Empty for now: Apertus v1.5 reads images (synthetic image test, 2026-11-05), so it gets page images like the others.
TEXT_ONLY: set[str] = set()
DEFAULT_TEST_TAKERS = ["mistral", "apertus", "glm", "deepseek"]  # 2026-11-21: Qwen3.8 out (it is the judge), DeepSeek back
# Judges (see docs/PROJECT_LOG.md "Decisions"). Output goes to <workspace>/evals_<tag>. "qwen38" is the main judge.
_COMMON = {"OPENAI_TIMEOUT_SECONDS": "1800", "SCORING_MAX_RETRIES": "1", "JUDGE_PAGE_DPI": "120"}
JUDGES = {
    "qwen38": {"OPENAI_MODEL": "SwissAI-Research/Qwen/Qwen3.8-27B", "OPENAI_REASONING_EFFORT": "medium",
               "OPENAI_MAX_OUTPUT_TOKENS": "48000", **_COMMON},
    # Same settings as qwen38, separate folder: repeat runs to average out judge noise (~4 points on identical answers).
    "qwen38r2": {"OPENAI_MODEL": "SwissAI-Research/Qwen/Qwen3.8-27B", "OPENAI_REASONING_EFFORT": "medium",
                 "OPENAI_MAX_OUTPUT_TOKENS": "48000", **_COMMON},
    "qwen38r3": {"OPENAI_MODEL": "SwissAI-Research/Qwen/Qwen3.8-27B", "OPENAI_REASONING_EFFORT": "medium",
                 "OPENAI_MAX_OUTPUT_TOKENS": "48000", **_COMMON},
    "qwen36": {"OPENAI_MODEL": "RCP-AIaaS/Qwen/Qwen3.6-35B-A3B", "OPENAI_REASONING_EFFORT": "medium",
               "OPENAI_MAX_OUTPUT_TOKENS": "48000", **_COMMON},
}
# Textbook corpora for --strategy pq_textbook (2026-11-23): course-listed textbook (Proteins and Lipids: Berg/Tymoczko/
# Stryer, German edition "Biochemie"). Add related textbooks as separate corpora so results stay separable by source.
TEXTBOOKS = {"bio_proteins_and_lipids_": "textbook_proteins_and_lipids",  # Stryer Biochemie (course-listed)
             # 2026-11-24, open textbooks (related, not course-listed): Wong "Cells: Molecules and Mechanisms";
             # Nickle & Barrette-Ng "Online Open Genetics". Leak check: 0 overlaps.
             "bio_cellular_biochemistry_": "textbook_cellular_biochemistry",
             "bio_concepts_in_modern_genetics_": "textbook_genetics"}
# Course-material corpora for --strategy rag --corpus auto (workspace-name prefix -> data/corpus/<name>).
# Built with scripts/build_corpus_index.py; checked for copied exam text (see PROJECT_LOG).
CORPORA = {"bio_biochemie_": "biochemie", "bio_cellular_biochemistry_": "cellular_biochemistry",
           "bio_concepts_in_modern_genetics_": "concepts_in_modern_genetics"}
STATUS = re.compile(r"waiting \d+s|Sending|Response received|FAILED|ERROR|Error|Traceback|chars in|Scored|Skipp|Unusable|finish_reason|Timeout|Gateway|Preflight|changed request|output-dir|pending", re.I)


def exam_pdf(ws: Path) -> Path:
    src = json.loads((ws / "build_report.json").read_text(encoding="utf-8"))["source_exam"] \
        if (ws / "build_report.json").exists() else None
    if src:
        return ROOT / src
    # hand-built workspace: <workspace>
    return EXAM_DIRS / "<course>/<exam>/exam.pdf"


MIN_SHEET_CHARS = 300  # an answer sheet shorter than this is a failed try (empty stream), not a 0% answer
FAILED_PROBLEM = "(no answer: request failed)"  # harness.py per_question* line for a problem whose request failed


def answered(ws: Path, name: str) -> bool:
    """True if <name>.pdf exists with a usable answer sheet. Unusable sheets are moved aside so they are answered
    again and regraded: empty ones (seen 2026-11-07: Gemma returned 1-5 characters and was graded 0%) to
    RawExams/_empty/, and sheets with a failed problem request (2026-11-09: rate limits) to RawExams/_failed/."""
    pdf = ws / "RawExams" / f"{name}.pdf"
    if not pdf.exists():
        return False
    md = ws / "answers" / f"{name}.md"
    if not md.exists():
        return True
    text = md.read_text(encoding="utf-8", errors="replace")
    if len(text.strip()) < MIN_SHEET_CHARS:
        why = "_empty"
    elif FAILED_PROBLEM in text:
        why = "_failed"
    else:
        return True
    set_aside(ws, name, why)
    print(f"{why[1:]} sheet moved aside, will retry: {ws.name} {name}", flush=True)
    return False


def set_aside(ws: Path, name: str, folder: str) -> None:
    """Move a submission (pdf, md, meta) to RawExams/<folder>/ and its judge files out of evals_*."""
    bad = ws / "RawExams" / folder
    bad.mkdir(exist_ok=True)
    for f in (ws / "RawExams" / f"{name}.pdf", ws / "answers" / f"{name}.md", ws / "answers" / f"{name}.meta.json"):
        if f.exists():
            f.replace(bad / f.name)
    stale_grades(ws, name)


def stale_grades(ws: Path, name: str) -> None:
    """Move the judge files of a replaced sheet out of every evals_* folder (by file name only, never opened),
    so the scorer grades the new sheet instead of stopping with 'changed exam_sha256'."""
    for ev in ws.glob("evals_*"):
        for f in (ev / f"{name}.json", ev / ".provenance" / f"{name}.json", ev / ".locks" / f"{name}.lock"):
            if f.exists():
                dest = ws / "_stale_grades" / ev.name / f.relative_to(ev)
                dest.parent.mkdir(parents=True, exist_ok=True)
                f.replace(dest)


def run(cmd: list[str], log: Path, env: dict | None = None) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = (p.stdout + p.stderr).splitlines()
    lines = [l[:300] for l in out if STATUS.search(l) and "HUMAN REVIEW" not in l]
    if p.returncode and not cmd[1].endswith("judge.py"):  # test-taker output has no solution content
        lines += [l[:300] for l in out[-4:]]
    log.write_text("\n".join(lines + [f"exit={p.returncode}"]) + "\n", encoding="utf-8")
    return p.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["answer", "harness", "judge"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", help="a key of benchmark/splits.json, e.g. tuning, heldout, bio_tuning, bio_heldout")
    g.add_argument("--exams", nargs="+")
    ap.add_argument("--models", nargs="+", default=DEFAULT_TEST_TAKERS, choices=list(MODELS), help="test-takers")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--judge", default="qwen38", choices=list(JUDGES))
    ap.add_argument("--strategy", choices=["reflect", "review", "text", "tiles", "hires", "hires_text", "rag", "per_question", "per_question_review", "pq_prompt", "pq_rag", "pq_textbook", "pq_parallel", "pq_revision", "pq_mixture", "pq_debate", "pq_wiki"], help="harness phase: strategy for scripts/harness.py")
    ap.add_argument("--corpus", help="harness phase, rag: corpus index folder, or auto (per course, see CORPORA)")
    ap.add_argument("--retrieval", choices=["page", "problem"], default="page", help="harness phase, pq_rag/pq_textbook/pq_wiki: per-page (shared) or per-problem excerpts (sheet name gets _pp)")
    ap.add_argument("--samples", type=int, default=1, help="answer/harness: number of independent samples (1..N)")
    ap.add_argument("--max-tokens", type=int, default=64000, help="test-taker output cap (reasoning models think first)")
    args = ap.parse_args()
    exams = args.exams or json.loads((ROOT / "benchmark/splits.json").read_text(encoding="utf-8"))[args.split]
    logs = ROOT / "data/runs/logs"

    jobs = []
    if args.phase == "answer":
        for e in exams:
            for m in args.models:
                for k in range(1, args.samples + 1):
                    name = MODELS[m].split("/")[-1] + (f"_s{k}" if k > 1 else "")
                    if answered(WS / e, name):
                        continue
                    cmd = [PY, "scripts/answer_exam.py", "--exam", str(exam_pdf(WS / e)), "--model", MODELS[m],
                           "--name", name, "--out", str(WS / e / "RawExams"), "--max-tokens", str(args.max_tokens)]
                    if m in TEXT_ONLY:
                        cmd.append("--text")
                    jobs.append((cmd, logs / f"answer_{e}_{m}_s{k}.log", None, f"{e} {m} s{k}"))
    elif args.phase == "harness":
        if not args.strategy:
            raise SystemExit("harness phase needs --strategy")
        if TEXT_ONLY & set(args.models):
            raise SystemExit(f"harness strategies send page images; text-only models {sorted(TEXT_ONLY & set(args.models))} "
                             "are not supported yet")
        for e in exams:
            for m in args.models:
                for k in range(1, args.samples + 1):
                    pp = "_pp" if args.retrieval == "problem" and args.strategy in ("pq_rag", "pq_textbook", "pq_wiki") else ""
                    name = MODELS[m].split("/")[-1] + "__" + args.strategy + pp + (f"_s{k}" if k > 1 else "")
                    if answered(WS / e, name):
                        continue
                    cmd = [PY, "scripts/harness.py", "--strategy", args.strategy, "--exam", str(exam_pdf(WS / e)),
                           "--model", MODELS[m], "--out", str(WS / e / "RawExams"), "--max-tokens", str(args.max_tokens),
                           "--sample", str(k), "--retrieval", args.retrieval]
                    if args.strategy == "pq_mixture":  # partner: DeepSeek (strongest test-taker); for DeepSeek itself, GLM
                        cmd += ["--partner", MODELS["glm" if m == "deepseek" else "deepseek"]]
                    if args.strategy == "pq_textbook":  # textbook corpora per course (data/corpus/textbook_*)
                        book = next((c for pre, c in TEXTBOOKS.items() if e.startswith(pre)), None)
                        if book is None:
                            continue  # no textbook for this course
                        cmd += ["--corpus", str(ROOT / "data/corpus" / book)]
                    elif args.strategy == "pq_wiki":  # offline Wikipedia library, same for every course
                        cmd += ["--corpus", str(ROOT / "data/corpus/wikipedia_bio")]
                    elif args.corpus == "auto":
                        hit = next((c for pre, c in CORPORA.items() if e.startswith(pre)), None)
                        if hit is None:
                            continue  # no course material for this course
                        cmd += ["--corpus", str(ROOT / "data/corpus" / hit)]
                    elif args.corpus:
                        cmd += ["--corpus", args.corpus]
                    jobs.append((cmd, logs / f"harness_{args.strategy}{pp}_{e}_{m}_s{k}.log", None, f"{e} {m} {args.strategy}{pp} s{k}"))
    else:
        for e in exams:
            jobs.append(([PY, "scripts/judge.py", "--config", str(WS / e / "exam_config.json"),
                          "--output-dir", str(WS / e / f"evals_{args.judge}")], logs / f"judge_{args.judge}_{e}.log",
                         JUDGES[args.judge], e))

    print(f"{len(jobs)} jobs, {args.workers} at a time", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run, c, l, env): (tag, l) for c, l, env, tag in jobs}
        for f, (tag, l) in futures.items():
            print(f"{tag}: exit={f.result()}  (log {l.relative_to(ROOT)})", flush=True)


if __name__ == "__main__":
    main()
