#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REQUIRED_INPUT_NAMES = {
    "recovery_summary": "recovery_summary.json",
    "subject_candidates": "retained_subject_candidates.jsonl",
    "object_candidates": "retained_object_candidates.jsonl",
    "pair_metrics": "all_augmented_pair_metrics.csv",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_relation_id(value: Any) -> str:
    relation_id = str(value or "").strip()
    if not RELATION_ID_PATTERN.fullmatch(relation_id):
        raise ValueError(
            "Unsafe relation ID. Allowed pattern: "
            "^[A-Za-z0-9][A-Za-z0-9._-]*$; received "
            f"{relation_id!r}"
        )
    return relation_id


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(path)


def format_seconds(value: float) -> str:
    seconds = max(0, int(round(value)))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"


def build_manifest_row(
    relation_dir: Path,
    relation_index: int,
    relations_root: Path,
) -> dict[str, Any]:
    relation_id = validate_relation_id(relation_dir.name)
    if not is_within(relation_dir, relations_root):
        raise RuntimeError(f"Relation directory escapes root: {relation_dir}")

    required_paths = {
        key: (relation_dir / filename).resolve()
        for key, filename in REQUIRED_INPUT_NAMES.items()
    }
    for key, path in required_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{relation_id}: missing {key}: {path}")
        if not is_within(path, relation_dir):
            raise RuntimeError(f"{relation_id}: input path escapes relation root: {path}")

    summary = read_json(required_paths["recovery_summary"])
    summary_relation_id = str(
        summary.get("pipeline_item_id")
        or summary.get("relation_id")
        or summary.get("item_id")
        or ""
    ).strip()
    if summary_relation_id and summary_relation_id != relation_id:
        raise ValueError(
            f"{relation_id}: summary relation ID mismatch: {summary_relation_id!r}"
        )

    diagnostics = summary.get("mask_loading_diagnostics", {})
    if isinstance(diagnostics, dict):
        fallback_count = diagnostics.get("box_fallback_masks_created")
        if fallback_count is not None and int(fallback_count) != 0:
            raise RuntimeError(
                f"{relation_id}: unsafe box fallback count: {fallback_count}"
            )

    input_hashes = {
        key: sha256_file(path)
        for key, path in required_paths.items()
    }
    input_sizes = {
        key: path.stat().st_size
        for key, path in required_paths.items()
    }

    base = {
        "schema_version": 1,
        "stage": "04_clean_rank_pairs",
        "relation_index": relation_index,
        "relation_id": relation_id,
        "pipeline_item_id": relation_id,
        "stage03_relation_root": str(relation_dir),
        "stage03_required_inputs": {
            key: str(path)
            for key, path in required_paths.items()
        },
        "stage03_input_sha256": input_hashes,
        "stage03_input_size_bytes": input_sizes,
    }
    base["manifest_row_fingerprint"] = canonical_sha256(base)
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage03-output-root", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    started = time.time()
    started_utc = datetime.now(timezone.utc)
    stage03_output_root = Path(args.stage03_output_root).resolve()
    relations_root = (stage03_output_root / "relations").resolve()
    output_path = Path(args.output_jsonl).resolve()
    summary_path = Path(args.summary_json).resolve()

    if not relations_root.is_dir():
        raise FileNotFoundError(relations_root)

    relation_dirs = sorted(
        path.resolve()
        for path in relations_root.iterdir()
        if path.is_dir()
    )
    if not relation_dirs:
        raise RuntimeError(f"No relation directories found under {relations_root}")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, relation_dir in enumerate(relation_dirs, start=1):
        row = build_manifest_row(relation_dir, index - 1, relations_root)
        relation_id = row["relation_id"]
        if relation_id in seen:
            raise ValueError(f"Duplicate relation ID: {relation_id}")
        seen.add(relation_id)
        rows.append(row)

        elapsed = time.time() - started
        average = elapsed / index
        remaining = average * (len(relation_dirs) - index)
        print(
            f"[RTPT] Stage04 manifest {index}/{len(relation_dirs)} "
            f"relation={relation_id} elapsed={format_seconds(elapsed)} "
            f"remaining={format_seconds(remaining)}",
            flush=True,
        )

    write_jsonl(output_path, rows)
    summary = {
        "schema_version": 1,
        "stage": "04_prepare_clean_rank_manifest",
        "status": "complete",
        "started_at_utc": started_utc.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "inputs": {
            "stage03_output_root": str(stage03_output_root),
            "relations_root": str(relations_root),
        },
        "outputs": {
            "manifest_jsonl": str(output_path),
            "manifest_sha256": sha256_file(output_path),
        },
        "counts": {
            "relation_rows": len(rows),
        },
        "relation_ids": [row["relation_id"] for row in rows],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    print("STAGE04_MANIFEST_STATUS=complete")
    print(f"STAGE04_MANIFEST_RELATION_COUNT={len(rows)}")
    print(f"STAGE04_MANIFEST={output_path}")


if __name__ == "__main__":
    main()
