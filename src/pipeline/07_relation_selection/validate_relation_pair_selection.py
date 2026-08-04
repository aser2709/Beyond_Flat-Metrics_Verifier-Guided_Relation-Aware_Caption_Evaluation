#!/usr/bin/env python3
"""Independent validator for locked Stage 07 selected-relation output."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "stage07_relation_selection_v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise RuntimeError(f"Expected object at {path}:{line_number}")
        rows.append(row)
    return rows


def load_bool_mask(path: Path) -> np.ndarray:
    value = np.load(path, allow_pickle=True)
    while isinstance(value, np.ndarray) and value.dtype == object and value.ndim == 0:
        value = value.item()
    if isinstance(value, dict):
        for key in ("segmentation", "mask", "masks"):
            if key in value:
                value = value[key]
                break
    mask = np.asarray(value).squeeze().astype(bool)
    if mask.ndim != 2:
        raise RuntimeError(f"Expected 2-D mask at {path}; shape={mask.shape}")
    if not mask.any():
        raise RuntimeError(f"Empty mask: {path}")
    return mask


def logical_mask_sha256(path: Path) -> str:
    mask = load_bool_mask(path)
    digest = hashlib.sha256()
    digest.update(str(mask.shape).encode("utf-8"))
    digest.update(mask.tobytes())
    return digest.hexdigest()


def validate_file_hash(path_value: Any, hash_value: Any, label: str, group_id: str) -> None:
    if not isinstance(path_value, str) or not Path(path_value).is_file():
        raise RuntimeError(f"Missing {label} path for {group_id}: {path_value!r}")
    if not isinstance(hash_value, str) or len(hash_value) != 64:
        raise RuntimeError(f"Missing {label} sha256 for {group_id}")
    actual = sha256_file(Path(path_value))
    if actual != hash_value:
        raise RuntimeError(f"{label} file sha256 mismatch for {group_id}")


def validate_mask_hash(path_value: Any, hash_value: Any, label: str, group_id: str) -> None:
    if not isinstance(path_value, str) or not Path(path_value).is_file():
        raise RuntimeError(f"Missing {label} path for {group_id}: {path_value!r}")
    if not isinstance(hash_value, str) or len(hash_value) != 64:
        raise RuntimeError(f"Missing {label} sha256 for {group_id}")
    actual = logical_mask_sha256(Path(path_value))
    if actual != hash_value:
        raise RuntimeError(f"{label} logical mask sha256 mismatch for {group_id}")



def is_full_image_fallback_pair_key(pair_key: Any) -> bool:
    return str(pair_key or "") == "full_image_no_usable_crop_fallback_v1"


def validate_mask_hash_or_fallback(
    path_value: Any,
    hash_value: Any,
    label: str,
    group_id: str,
    pair_key: Any,
) -> None:
    if is_full_image_fallback_pair_key(pair_key):
        if path_value is not None or hash_value is not None:
            raise RuntimeError(
                f"Full-image fallback mask fields must be null for {group_id}: "
                f"{label}_path={path_value!r}, {label}_sha256={hash_value!r}"
            )
        return

    validate_mask_hash(path_value, hash_value, label, group_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--validation-json", required=True)
    args = parser.parse_args()

    input_path = Path(args.input_jsonl).resolve()
    summary_path = Path(args.summary_json).resolve()
    validation_path = Path(args.validation_json).resolve()
    rows = read_jsonl(input_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    group_ids = [row.get("pipeline_item_id") for row in rows]
    if group_ids != sorted(group_ids):
        raise RuntimeError("Stage 07 output rows are not sorted by pipeline_item_id")
    if len(group_ids) != len(set(group_ids)):
        raise RuntimeError("Duplicate pipeline_item_id in Stage 07 output")
    if summary.get("output_sha256") != sha256_file(input_path):
        raise RuntimeError("Stage 07 summary output hash mismatch")
    if summary.get("relation_count") != len(rows):
        raise RuntimeError("Stage 07 summary relation count mismatch")

    found = 0
    all_no = 0
    candidate_total = 0
    for row in rows:
        group_id = str(row.get("pipeline_item_id"))
        if row.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(f"Schema mismatch for {group_id}")
        audit = row.get("ordered_candidate_audit")
        if not isinstance(audit, list) or not audit:
            raise RuntimeError(f"Missing candidate audit list for {group_id}")
        if int(row.get("candidate_count", -1)) != len(audit):
            raise RuntimeError(f"Candidate count mismatch for {group_id}")
        candidate_total += len(audit)
        positive_count = sum(1 for candidate in audit if candidate.get("verifier_positive") is True)
        if int(row.get("positive_candidate_count", -1)) != positive_count:
            raise RuntimeError(f"Positive candidate count mismatch for {group_id}")

        expected_order = sorted(
            audit,
            key=lambda c: (
                -float(c["yes_probability"]),
                int(c["candidate_rank"]),
                str(c["pair_key"]),
                str(c["candidate_uid"]),
            ),
        )
        if audit != expected_order:
            raise RuntimeError(f"Candidate audit order is not deterministic for {group_id}")

        for candidate in audit:
            yes = float(candidate["yes_probability"])
            no = float(candidate["no_probability"])
            if not math.isfinite(yes + no) or abs((yes + no) - 1.0) > 1e-5:
                raise RuntimeError(f"Invalid probability sum in audit for {group_id}")

        relation_found = row.get("relation_found") is True
        selected_for_replacement = row.get("selected_for_replacement") is True
        if relation_found != selected_for_replacement:
            raise RuntimeError(f"relation_found/replacement mismatch for {group_id}")

        if relation_found:
            found += 1
            expected = next(candidate for candidate in audit if candidate.get("verifier_positive") is True)
            if row.get("selected_candidate_uid") != expected.get("candidate_uid"):
                raise RuntimeError(f"Wrong selected candidate for {group_id}")
            if row.get("evidence_candidate_uid") != row.get("selected_candidate_uid"):
                raise RuntimeError(f"Positive evidence/selection mismatch for {group_id}")
            validate_mask_hash_or_fallback(
                row.get("selected_subject_mask_path"),
                row.get("selected_subject_mask_sha256"),
                "selected subject mask",
                group_id,
                row.get("selected_pair_key"),
            )
            validate_mask_hash_or_fallback(
                row.get("selected_object_mask_path"),
                row.get("selected_object_mask_sha256"),
                "selected object mask",
                group_id,
                row.get("selected_pair_key"),
            )
            validate_file_hash(row.get("selected_crop_path"), row.get("selected_locked_crop_sha256"), "selected crop", group_id)
        else:
            all_no += 1
            if positive_count != 0:
                raise RuntimeError(f"All-NO row contains positive candidate for {group_id}")
            for key in (
                "selected_candidate_uid",
                "selected_pair_key",
                "selected_subject_mask_path",
                "selected_object_mask_path",
            ):
                if row.get(key) is not None:
                    raise RuntimeError(f"All-NO selected field must be null for {group_id}: {key}")
            if row.get("evidence_candidate_uid") != audit[0].get("candidate_uid"):
                raise RuntimeError(f"Wrong evidence candidate for all-NO group {group_id}")

        validate_mask_hash_or_fallback(
            row.get("evidence_subject_mask_path"),
            row.get("evidence_subject_mask_sha256"),
            "evidence subject mask",
            group_id,
            row.get("evidence_pair_key"),
        )
        validate_mask_hash_or_fallback(
            row.get("evidence_object_mask_path"),
            row.get("evidence_object_mask_sha256"),
            "evidence object mask",
            group_id,
            row.get("evidence_pair_key"),
        )
        validate_file_hash(row.get("evidence_crop_path"), row.get("evidence_locked_crop_sha256"), "evidence crop", group_id)

    validation = {
        "status": "passed",
        "schema_version": SCHEMA_VERSION,
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "relation_count": len(rows),
        "candidate_count": candidate_total,
        "relation_found_count": found,
        "all_no_count": all_no,
        "deterministic_order": True,
        "mask_hashes_verified": True,
        "mask_hash_contract": "stage05_logical_bool_mask_v1",
        "crop_file_hashes_verified": True,
        "selection_semantics_verified": True,
    }
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = validation_path.with_name(validation_path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, validation_path)
    print(json.dumps(validation, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STAGE07_VALIDATION_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
