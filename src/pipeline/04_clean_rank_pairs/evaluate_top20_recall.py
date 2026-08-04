#!/usr/bin/env python3
"""Evaluate manually annotated Stage 04 Top-20 pair recall.

Annotations are relation-level CSV rows with these columns:

``pipeline_item_id,correct_pair_key,manual_notes``

Use ``ABSENT`` as ``correct_pair_key`` when the visually correct pair is not
present in the retained Top-20 review manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ABSENT_SENTINELS = {"absent", "not_in_top20", "none"}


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


def read_review(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    relations: dict[str, dict[str, dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            pipeline_item_id = str(row.get("pipeline_item_id", ""))
            pair_key = str(row.get("pair_key", ""))
            if not pipeline_item_id or not pair_key:
                raise ValueError(
                    f"Missing pipeline_item_id/pair_key at {path}:{line_number}"
                )
            relation = relations.setdefault(pipeline_item_id, {})
            if pair_key in relation:
                raise ValueError(
                    f"Duplicate pair_key {pair_key!r} for {pipeline_item_id}"
                )
            rank = int(row["candidate_rank_one_based"])
            if rank < 1 or rank > 20:
                raise ValueError(
                    f"Review rank outside Top-20: {pipeline_item_id}/{pair_key}={rank}"
                )
            relation[pair_key] = row
    if not relations:
        raise ValueError("Review JSONL is empty")
    return relations


def read_annotations(path: Path) -> dict[str, dict[str, str]]:
    annotations: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"pipeline_item_id", "correct_pair_key"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Annotations CSV lacks required columns: " + ", ".join(sorted(missing))
            )
        for row_number, row in enumerate(reader, start=2):
            pipeline_item_id = str(row.get("pipeline_item_id", "")).strip()
            correct_pair_key = str(row.get("correct_pair_key", "")).strip()
            if not pipeline_item_id or not correct_pair_key:
                raise ValueError(
                    f"Empty pipeline_item_id/correct_pair_key at row {row_number}"
                )
            if pipeline_item_id in annotations:
                raise ValueError(
                    f"Duplicate annotation for {pipeline_item_id!r}"
                )
            annotations[pipeline_item_id] = {
                "correct_pair_key": correct_pair_key,
                "manual_notes": str(row.get("manual_notes", "")),
            }
    if not annotations:
        raise ValueError("Annotations CSV is empty")
    return annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-jsonl", required=True, type=Path)
    parser.add_argument("--annotations-csv", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()

    for source in (args.review_jsonl, args.annotations_csv):
        if not source.is_file():
            raise FileNotFoundError(source)
    for output in (args.output_json, args.output_csv):
        if output.exists() and not args.force:
            raise FileExistsError(
                f"Output already exists; use --force to replace it: {output}"
            )

    relations = read_review(args.review_jsonl)
    annotations = read_annotations(args.annotations_csv)

    unknown_annotations = sorted(set(annotations) - set(relations))
    if unknown_annotations:
        raise ValueError(
            "Annotations reference unknown relations: "
            + ", ".join(unknown_annotations)
        )

    missing_annotations = sorted(set(relations) - set(annotations))
    if missing_annotations and not args.allow_partial:
        raise ValueError(
            "Missing annotations for relations: "
            + ", ".join(missing_annotations)
        )

    evaluated: list[dict[str, Any]] = []

    for index, pipeline_item_id in enumerate(sorted(annotations), start=1):
        annotation = annotations[pipeline_item_id]
        requested_key = annotation["correct_pair_key"]
        normalized = requested_key.strip().lower()

        if normalized in ABSENT_SENTINELS:
            rank: int | None = None
            category = "absent_from_top20"
            pair_key: str | None = None
        else:
            pair = relations[pipeline_item_id].get(requested_key)
            if pair is None:
                raise ValueError(
                    f"Annotated pair {requested_key!r} is not present for "
                    f"{pipeline_item_id}; use ABSENT only after visual review"
                )
            rank = int(pair["candidate_rank_one_based"])
            pair_key = requested_key
            if rank == 1:
                category = "top1"
            elif rank <= 5:
                category = "top5"
            else:
                category = "top20"

        evaluated.append(
            {
                "pipeline_item_id": pipeline_item_id,
                "correct_pair_key": pair_key or "ABSENT",
                "correct_rank_one_based": rank if rank is not None else "",
                "category": category,
                "within_top1": rank == 1,
                "within_top5": rank is not None and rank <= 5,
                "within_top20": rank is not None and rank <= 20,
                "absent_from_top20": rank is None,
                "manual_notes": annotation["manual_notes"],
            }
        )
        print(
            f"[RTPT] Top-20 evaluation | relation {index}/{len(annotations)} "
            f"| {pipeline_item_id} | {category}"
        )

    relation_count = len(relations)
    annotated_count = len(evaluated)
    top1_count = sum(bool(row["within_top1"]) for row in evaluated)
    top5_count = sum(bool(row["within_top5"]) for row in evaluated)
    top20_count = sum(bool(row["within_top20"]) for row in evaluated)
    absent_count = sum(bool(row["absent_from_top20"]) for row in evaluated)

    output_fields = [
        "pipeline_item_id",
        "correct_pair_key",
        "correct_rank_one_based",
        "category",
        "within_top1",
        "within_top5",
        "within_top20",
        "absent_from_top20",
        "manual_notes",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = args.output_csv.with_name(
        args.output_csv.name + f".tmp.{os.getpid()}"
    )
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(evaluated)
    csv_tmp.replace(args.output_csv)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "stage": "stage04_top20_recall_evaluation",
        "status": "passed",
        "review_jsonl": str(args.review_jsonl.resolve()),
        "review_jsonl_sha256": sha256_file(args.review_jsonl),
        "annotations_csv": str(args.annotations_csv.resolve()),
        "annotations_csv_sha256": sha256_file(args.annotations_csv),
        "production_stage04_modified": False,
        "stage05_input_modified": False,
        "stage06_input_modified": False,
        "counts": {
            "review_relations": relation_count,
            "annotated_relations": annotated_count,
            "missing_annotations": len(missing_annotations),
            "correct_at_rank_1": top1_count,
            "correct_within_top_5": top5_count,
            "correct_within_top_20": top20_count,
            "correct_absent_from_top_20": absent_count,
        },
        "rates": {
            "rank_1_recall": top1_count / annotated_count,
            "top_5_recall": top5_count / annotated_count,
            "top_20_recall": top20_count / annotated_count,
        },
        "acceptance": {
            "all_review_relations_annotated": not missing_annotations,
            "all_annotated_correct_pairs_within_top20": absent_count == 0,
            "locked_acceptance_condition_passed": (
                not missing_annotations and absent_count == 0
            ),
        },
        "relations": evaluated,
        "relation_csv": str(args.output_csv.resolve()),
        "relation_csv_sha256": sha256_file(args.output_csv),
        "wall_clock_seconds": round(time.perf_counter() - started, 6),
        "completed_at_utc": utc_now(),
    }
    atomic_write_text(
        args.output_json,
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
    )

    print("TOP20_RECALL_EVALUATION_STATUS=passed")
    print(f"TOP20_RECALL_TOP1={top1_count}")
    print(f"TOP20_RECALL_TOP5={top5_count}")
    print(f"TOP20_RECALL_TOP20={top20_count}")
    print(f"TOP20_RECALL_ABSENT={absent_count}")
    print(
        "TOP20_RECALL_ACCEPTANCE="
        + (
            "passed"
            if summary["acceptance"]["locked_acceptance_condition_passed"]
            else "failed"
        )
    )


if __name__ == "__main__":
    main()
