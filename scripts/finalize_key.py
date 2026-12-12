#!/usr/bin/env python3
"""Turn a reviewed answer-key draft into the exam's reference key."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_exam import render_pdf  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exam-dir", type=Path, required=True)
    ap.add_argument("--reviewer", required=True)
    ap.add_argument("--changes", required=True, help='what was changed, or "checked, no changes"')
    ap.add_argument("--checked", default="all items", help='e.g. "all items" or "flagged + 5 random items"')
    args = ap.parse_args()
    md = args.exam_dir / "solution_ai_draft.md"
    out = args.exam_dir / "solution_reviewed.pdf"
    if not md.exists():
        raise SystemExit(f"{md} not found")
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first if you reviewed again")
    text = md.read_text(encoding="utf-8")
    render_pdf(text, f"Reference answer key (AI-drafted, reviewed by {args.reviewer})", out)
    draft_meta = json.loads((args.exam_dir / "solution_ai_draft.meta.json").read_text(encoding="utf-8"))
    meta = {"reviewed_by": args.reviewer, "reviewed_utc": datetime.now(timezone.utc).isoformat(),
            "checked": args.checked, "changes": args.changes, "drafted_by": draft_meta.get("model"),
            "md_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (args.exam_dir / "solution_reviewed.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                                 encoding="utf-8", newline="\n")
    print(f"wrote {out}; rebuild with: scripts/build_workspace.py --exam-dir {args.exam_dir} "
          f"--workspace data/workspaces/<new_name> --reference reviewed")


if __name__ == "__main__":
    main()
