#!/usr/bin/env python3
"""Prepare a read-only manual-review manifest for Stage 04 Top-20 recall.

The script reads Stage 04 ``verifier_input.jsonl`` files and writes a flat,
deterministically ordered JSONL/CSV review table. It never changes Stage 04
outputs and it does not feed data into Stage 05 or Stage 06.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
LOCKED_TOP_K = 20

CSV_FIELDS = [
    "review_row_id",
    "pipeline_item_id",
    "pair_key",
    "candidate_rank_zero_based",
    "candidate_rank_one_based",
    "retained_pair_count",
    "top_k_shortage",
    "subject_candidate_id",
    "object_candidate_id",
    "subject_original_candidate_id",
    "object_original_candidate_id",
    "subject",
    "relation",
    "object",
    "caption",
    "image_path",
    "subject_mask_path",
    "subject_mask_sha256",
    "object_mask_path",
    "object_mask_sha256",
    "cleaned_full_path",
    "cleaned_full_sha256",
    "cleaned_context_path",
    "cleaned_context_sha256",
    "cleaned_isolated_path",
    "cleaned_isolated_sha256",
    "manual_correct",
    "manual_notes",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def safe_rank(row: dict[str, Any]) -> int:
    try:
        rank = int(row["candidate_rank"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid candidate_rank for pair {row.get('pair_key')!r}"
        ) from exc
    if rank < 0:
        raise ValueError(f"Negative candidate_rank: {rank}")
    return rank


def path_hash(value: Any) -> tuple[str, str | None, bool]:
    if value in (None, ""):
        return "", None, False
    path = Path(str(value))
    if not path.is_file():
        return str(path), None, False
    return str(path), sha256_file(path), True


def ensure_outputs_outside_stage04(stage04_root: Path, outputs: Iterable[Path]) -> None:
    stage04_resolved = stage04_root.resolve()
    for output in outputs:
        resolved = output.resolve(strict=False)
        if resolved == stage04_resolved or stage04_resolved in resolved.parents:
            raise ValueError(
                "Recall-audit outputs must be outside the Stage 04 output root: "
                f"{resolved}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage04-root", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=LOCKED_TOP_K)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    if args.top_k != LOCKED_TOP_K:
        raise ValueError(
            f"Top-K recall audit is locked to {LOCKED_TOP_K}; got {args.top_k}"
        )

    stage04_root = args.stage04_root.resolve()
    if not stage04_root.is_dir():
        raise FileNotFoundError(f"Missing Stage 04 root: {stage04_root}")

    outputs = [args.output_jsonl, args.output_csv, args.summary_json]
    ensure_outputs_outside_stage04(stage04_root, outputs)

    for output in outputs:
        if output.exists() and not args.force:
            raise FileExistsError(
                f"Output already exists; use --force to replace it: {output}"
            )

    relation_files = sorted(
        stage04_root.glob("relations/*/verifier_input.jsonl")
    )
    if not relation_files:
        relation_files = sorted(stage04_root.rglob("verifier_input.jsonl"))
    if not relation_files:
        raise FileNotFoundError(
            f"No verifier_input.jsonl files found under {stage04_root}"
        )

    review_rows: list[dict[str, Any]] = []
    relation_summaries: list[dict[str, Any]] = []
    missing_artifacts = 0

    for relation_index, verifier_path in enumerate(relation_files, start=1):
        rows = read_jsonl(verifier_path)
        if not rows:
            raise ValueError(f"Empty verifier input: {verifier_path}")

        rows = sorted(rows, key=lambda row: (safe_rank(row), str(row.get("pair_key", ""))))
        ranks = [safe_rank(row) for row in rows]
        if len(ranks) != len(set(ranks)):
            raise ValueError(f"Duplicate candidate ranks in {verifier_path}")

        retained = rows[:LOCKED_TOP_K]
        pipeline_item_ids = {str(row.get("pipeline_item_id", "")) for row in retained}
        if len(pipeline_item_ids) != 1 or "" in pipeline_item_ids:
            raise ValueError(
                f"Expected one non-empty pipeline_item_id in {verifier_path}"
            )
        pipeline_item_id = next(iter(pipeline_item_ids))

        pair_keys = [str(row.get("pair_key", "")) for row in retained]
        if "" in pair_keys or len(pair_keys) != len(set(pair_keys)):
            raise ValueError(f"Missing or duplicate pair_key in {verifier_path}")

        shortage = len(retained) < LOCKED_TOP_K
        relation_summaries.append(
            {
                "pipeline_item_id": pipeline_item_id,
                "verifier_input_jsonl": str(verifier_path),
                "verifier_input_sha256": sha256_file(verifier_path),
                "available_pair_rows": len(rows),
                "retained_pair_rows": len(retained),
                "top_k_shortage": shortage,
                "top_k_shortage_count": max(0, LOCKED_TOP_K - len(retained)),
            }
        )

        for row in retained:
            rank_zero = safe_rank(row)
            artifacts: dict[str, tuple[str, str | None, bool]] = {}
            for field in (
                "subject_mask_path",
                "object_mask_path",
                "cleaned_full_path",
                "cleaned_context_path",
                "cleaned_isolated_path",
            ):
                artifacts[field] = path_hash(row.get(field))
                if not artifacts[field][2]:
                    missing_artifacts += 1

            pair_key = str(row["pair_key"])
            review_rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "review_row_id": f"{pipeline_item_id}::{pair_key}",
                    "pipeline_item_id": pipeline_item_id,
                    "pair_key": pair_key,
                    "candidate_rank_zero_based": rank_zero,
                    "candidate_rank_one_based": rank_zero + 1,
                    "retained_pair_count": len(retained),
                    "top_k_shortage": shortage,
                    "subject_candidate_id": row.get("subject_candidate_id"),
                    "object_candidate_id": row.get("object_candidate_id"),
                    "subject_original_candidate_id": row.get(
                        "subject_original_candidate_id"
                    ),
                    "object_original_candidate_id": row.get(
                        "object_original_candidate_id"
                    ),
                    "subject": row.get("subject"),
                    "relation": row.get("relation", row.get("predicate")),
                    "object": row.get("object"),
                    "caption": row.get("caption"),
                    "image_path": row.get("image_path"),
                    "subject_mask_path": artifacts["subject_mask_path"][0],
                    "subject_mask_sha256": artifacts["subject_mask_path"][1],
                    "object_mask_path": artifacts["object_mask_path"][0],
                    "object_mask_sha256": artifacts["object_mask_path"][1],
                    "cleaned_full_path": artifacts["cleaned_full_path"][0],
                    "cleaned_full_sha256": artifacts["cleaned_full_path"][1],
                    "cleaned_context_path": artifacts["cleaned_context_path"][0],
                    "cleaned_context_sha256": artifacts["cleaned_context_path"][1],
                    "cleaned_isolated_path": artifacts["cleaned_isolated_path"][0],
                    "cleaned_isolated_sha256": artifacts["cleaned_isolated_path"][1],
                    "manual_correct": "",
                    "manual_notes": "",
                }
            )

        print(
            f"[RTPT] Top-20 review | relation {relation_index}/{len(relation_files)} "
            f"| {pipeline_item_id} | retained={len(retained)}"
        )

    review_rows.sort(
        key=lambda row: (
            str(row["pipeline_item_id"]),
            int(row["candidate_rank_zero_based"]),
            str(row["pair_key"]),
        )
    )

    jsonl_text = "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in review_rows
    )
    atomic_write_text(args.output_jsonl, jsonl_text)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = args.output_csv.with_name(
        args.output_csv.name + f".tmp.{os.getpid()}"
    )
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(review_rows)
    csv_tmp.replace(args.output_csv)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "stage": "stage04_top20_recall_review_preparation",
        "status": "passed",
        "locked_top_k": LOCKED_TOP_K,
        "stage04_root": str(stage04_root),
        "production_stage04_modified": False,
        "stage05_input_modified": False,
        "stage06_input_modified": False,
        "review_jsonl": str(args.output_jsonl.resolve()),
        "review_jsonl_sha256": sha256_file(args.output_jsonl),
        "review_csv": str(args.output_csv.resolve()),
        "review_csv_sha256": sha256_file(args.output_csv),
        "counts": {
            "relations": len(relation_summaries),
            "review_pair_rows": len(review_rows),
            "relations_with_exactly_20": sum(
                item["retained_pair_rows"] == LOCKED_TOP_K
                for item in relation_summaries
            ),
            "relations_with_shortage": sum(
                bool(item["top_k_shortage"]) for item in relation_summaries
            ),
            "missing_referenced_artifacts": missing_artifacts,
        },
        "relations": relation_summaries,
        "wall_clock_seconds": round(time.perf_counter() - started, 6),
        "completed_at_utc": utc_now(),
    }
    atomic_write_text(
        args.summary_json,
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )

    print("TOP20_RECALL_REVIEW_STATUS=passed")
    print(f"TOP20_RECALL_RELATIONS={len(relation_summaries)}")
    print(f"TOP20_RECALL_PAIR_ROWS={len(review_rows)}")
    print(f"TOP20_RECALL_MISSING_ARTIFACTS={missing_artifacts}")


if __name__ == "__main__":
    main()
