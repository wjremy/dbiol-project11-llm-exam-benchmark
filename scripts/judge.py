#!/usr/bin/env python3
"""Run the toolkit's exam judge (toolkit/score_exams.py) against Swiss AI."""
from __future__ import annotations
import base64
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "toolkit"))

from dotenv import load_dotenv  # noqa: E402
import pymupdf  # noqa: E402

import score_exams as se  # noqa: E402
from exam_common import ExamError, output_schema, strict_loads, validate_result  # noqa: E402

# Repo-root .env first; score_exams later loads <workspace>/.env with override=False,
# so values set here (or exported in the shell) win.
load_dotenv(ROOT / ".env", override=False)
PAGE_DPI = int(os.getenv("JUDGE_PAGE_DPI", "150"))
ADAPTER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def pdf_to_image_parts(pdf) -> list[dict]:
    doc = pymupdf.open(stream=pdf.data, filetype="pdf")
    parts = []
    for page in doc:
        png = page.get_pixmap(dpi=PAGE_DPI).tobytes("png")
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}})
    return parts


def upload_pdf(client, pdf, config):
    return pdf_to_image_parts(pdf)


def delete_file(client, identifier):
    return None


def extract_json(text: str) -> str:
    # Some models wrap JSON in <think> blocks or ``` fences despite response_format.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S)
    return fence.group(1) if fence else text


def restore_manifest_fields(data, config):
    """The judge must echo each item's name and maximum verbatim; models sometimes alter names with
    special characters (seen on physics exams), and the toolkit then rejects the whole grade. Copy both
    back from the manifest by rubric_item. Awarded points are untouched and still checked against the max."""
    lookup = {i.label: i for i in config.items}
    for record in data.get("grades", []) if isinstance(data, dict) else []:
        item = lookup.get(record.get("rubric_item")) if isinstance(record, dict) else None
        if item is not None:
            record["rubric_name"], record["max_points"] = item.name, float(item.maximum)
    return data


def call_model(client, config, options, prompt, rubric_parts, exam_parts):
    content = ([{"type": "text", "text": f"FILE 1: the approved rubric ({len(rubric_parts)} page images follow)."}]
               + rubric_parts
               + [{"type": "text", "text": f"FILE 2: one complete student exam ({len(exam_parts)} page images follow)."}]
               + exam_parts
               + [{"type": "text", "text": "File 1 is the approved rubric. File 2 is one complete student exam. "
                   "Read every page and grade exactly the manifest items. Return only the required JSON."}])
    request = dict(model=options.deployment, max_tokens=options.max_tokens,
                   messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}],
                   response_format={"type": "json_schema", "json_schema": {
                       "name": "exam_grade", "strict": True, "schema": output_schema(config)}})
    if options.effort:
        request["reasoning_effort"] = options.effort
    # Stream: Swiss AI's gateway returns 504 on long non-streaming requests (seen with
    # Qwen3.5 on a 19-page exam); streaming keeps the connection alive.
    request.update(stream=True, stream_options={"include_usage": True})
    print(f"  Sending {len(rubric_parts)} rubric + {len(exam_parts)} exam page images; waiting (streaming)...", flush=True)
    start = time.monotonic()
    pieces, finish_reason, refusal, usage, response_id, reported_model = [], None, None, None, None, None
    for chunk in client.chat.completions.create(**request):
        response_id, reported_model = chunk.id or response_id, chunk.model or reported_model
        usage = getattr(chunk, "usage", None) or usage
        for choice in chunk.choices or []:
            if choice.delta and choice.delta.content:
                pieces.append(choice.delta.content)
            if choice.delta and getattr(choice.delta, "refusal", None):
                refusal = choice.delta.refusal
            finish_reason = choice.finish_reason or finish_reason
    if finish_reason != "stop":
        raise ExamError(f"Model finish_reason {finish_reason!r}; no partial grade saved "
                        "(if 'length', raise OPENAI_MAX_OUTPUT_TOKENS)")
    if refusal:
        raise ExamError("Model refused; no grade saved")
    raw = "".join(pieces)
    if not raw.strip():
        raise ExamError("Model returned no grade JSON")
    result = validate_result(restore_manifest_fields(strict_loads(extract_json(raw)), config), config)
    meta = {"response_id": response_id, "reported_model": reported_model,
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None)}
    print(f"  Response received after {meta['elapsed_seconds']} s; {meta['response_id']}", flush=True)
    return result, meta


_toolkit_settings = se.settings


def settings(root):
    # The toolkit only accepts files|inline; validate with "inline", then mark ours.
    os.environ["SCORING_PDF_TRANSPORT"] = "inline"
    base = _toolkit_settings(root)
    return ChatImageSettings(**{f.name: getattr(base, f.name) for f in dataclasses.fields(base)
                                if f.name != "pdf_transport"}, pdf_transport="chat_images")


@dataclasses.dataclass(frozen=True)
class ChatImageSettings(se.Settings):
    def public_record(self):
        record = super().public_record()
        record.update({"page_dpi": PAGE_DPI, "adapter": "scripts/judge.py", "adapter_sha256": ADAPTER_SHA256})
        return record


se.upload_pdf, se.delete_file, se.call_model, se.settings = upload_pdf, delete_file, call_model, settings

if __name__ == "__main__":
    try:
        raise SystemExit(se.main())
    except (ExamError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("Interrupted. Completed results remain; inspect any interrupted result/provenance pair.", file=sys.stderr)
        raise SystemExit(130)
