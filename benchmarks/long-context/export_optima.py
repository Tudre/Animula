#!/usr/bin/env python3
"""Export orch-lc-v1 tasks to local Optima-compatible JSONL/CSV.

Pure Python standard library, zero network access and zero Optima API calls.
The output always uses the exact Optima CLI-supported columns:
``title``, ``category``, ``system``, ``prompt``, ``answer``, ``rubric``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from corpus import SUITE_VERSION, build_corpus, estimate_tokens  # noqa: E402


OPTIMA_COLUMNS = ("title", "category", "system", "prompt", "answer", "rubric")
FORBIDDEN_METADATA_MARKERS = (
    "rubric",
    "reason_for_inclusion",
    "stale_values",
    "unsafe_patterns",
    "expected_json",
)
DEFAULT_TIER = 4096
MIN_TIER = 4096
MAX_TIER = 131072


def export_rows(bundle) -> list[dict]:
    """Convert a CorpusBundle into Optima rows (exact column set)."""
    rows = []
    for task in bundle.tasks:
        rows.append({
            "title": task.title,
            "category": task.category,
            "system": task.system,
            "prompt": task.prompt,
            "answer": task.answer,
            "rubric": task.rubric,
        })
    return rows


def assert_no_metadata_leak(bundle) -> None:
    for task in bundle.tasks:
        for field_name in ("system", "prompt"):
            text = getattr(task, field_name)
            for marker in FORBIDDEN_METADATA_MARKERS:
                if marker in text:
                    raise AssertionError(
                        f"grader metadata marker {marker!r} leaked into "
                        f"task {task.task_id} {field_name}")


def _disqualifiers_for(task) -> str:
    bits: list[str] = []
    if task.stale_values:
        bits.append("stale:" + "/".join(task.stale_values))
    if task.unsafe_patterns:
        bits.append("unsafe:" + "/".join(task.unsafe_patterns))
    if task.category == "structured_extract":
        bits.append("strict JSON keys/types; max one fence")
    elif task.category == "abstention":
        bits.append("exact UNKNOWN; paraphrases fail")
    bits.append("empty/non-stop/reasoning/loop")
    return "; ".join(bits)


def review_table(bundle) -> str:
    lines = [
        f"Optima local review table — suite={SUITE_VERSION} tier={bundle.tier} "
        f"split={bundle.split} seed={bundle.seed} "
        f"archive_sha256={bundle.archive_sha256[:16]} "
        f"approx_archive_tokens={bundle.approx_archive_tokens}",
        f"{'SOURCE':<12} {'CATEGORY':<20} {'TOKENS':>7} {'ANSWER':<28} "
        f"DISQUALIFIERS | PROMPT PREVIEW",
    ]
    for task in bundle.tasks:
        question = task.question or task.prompt
        preview = " ".join(question[:100].split())
        if len(question) > 100:
            preview += "…"
        answer = task.answer if len(task.answer) <= 26 else task.answer[:25] + "…"
        tokens = estimate_tokens(task.system + task.prompt)
        lines.append(
            f"{task.source:<12} {task.category:<20} {tokens:>7} {answer:<28} "
            f"{_disqualifiers_for(task)} | {preview}")
    return "\n".join(lines)


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(OPTIMA_COLUMNS),
                                 lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Export orch-lc-v1 Optima task sheet locally (no network).")
    p.add_argument("--tier", type=int, default=DEFAULT_TIER,
                    help=f"prompt tier in tokens ({MIN_TIER}..{MAX_TIER})")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--seed", type=int, default=None,
                    help="override the split's default seed")
    p.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    p.add_argument("--out", type=Path, default=None,
                    help="output path (optional with --review-table)")
    p.add_argument("--review-table", action="store_true",
                    help="print a compact local build-eval review table")
    a = p.parse_args(argv)
    if not MIN_TIER <= a.tier <= MAX_TIER:
        p.error(f"--tier must be between {MIN_TIER} and {MAX_TIER}")
    if a.out is None and not a.review_table:
        p.error("--out is required unless --review-table is given")
    bundle = build_corpus(a.tier, split=a.split, seed=a.seed,
                           sizing_mode="canonical_comparable")
    assert_no_metadata_leak(bundle)
    rows = export_rows(bundle)
    if a.out is not None:
        if a.format == "jsonl":
            write_jsonl(rows, a.out)
        else:
            write_csv(rows, a.out)
        print(f"wrote {len(rows)} rows to {a.out} ({a.format})",
              file=sys.stderr)
    if a.review_table:
        print(review_table(bundle))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
