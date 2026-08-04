#!/usr/bin/env python3
"""Locked Stage 07 deterministic relation-candidate aggregation and selection.

Joins Stage 05 candidate provenance with Stage 06 canonical verifier output by
candidate_uid, validates complete one-to-one coverage, and emits one auditable
row per pipeline_item_id. Verifier-positive candidates are selected using:
  highest P(YES), lowest candidate_rank, pair_key, candidate_uid.
For all-NO groups, no replacement is selected; the strongest rejected candidate
is retained separately under evidence_* fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_VERSION = "stage07_relation_selection_v1"
SELECTION_POLICY = [
    "higher_yes_probability",
    "lower_candidate_rank",
    "lexicographically_smaller_pair_key",
    "lexicographically_smaller_candidate_uid",
]
IDENTITY_FIELDS = (
    "candidate_uid",
    "pipeline_item_id",
    "candidate_rank",
    "pair_key",
    "subject",
    "relation",
    "object",
    "relation_family",
)
PROVENANCE_FIELDS = (
    "subject_mask_path",
    "subject_mask_sha256",
    "object_mask_path",
    "object_mask_sha256",
    "crop_path",
    "crop_clean_path",
    "locked_crop_sha256",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def semantic_rows_sha256(rows: list[dict[str, Any]]) -> str:
    normalized = []
    for row in rows:
        clean = {key: value for key, value in row.items() if key != "_stage07_source_line"}
        normalized.append(clean)
    normalized.sort(key=lambda row: str(row.get("candidate_uid", "")))
    return canonical_sha256(normalized)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"Expected JSON object at {path}:{line_number}")
            row["_stage07_source_line"] = line_number
            rows.append(row)
    return rows


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )
    atomic_write_text(path, text)


def require_string(row: dict[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Missing/non-string {key!r} for {context}")
    return value


def require_int(row: dict[str, Any], key: str, context: str) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"Missing/non-integer {key!r} for {context}: {value!r}")
    return value


def require_probability(row: dict[str, Any], key: str, context: str) -> float:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"Missing/non-numeric {key!r} for {context}: {value!r}")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise RuntimeError(f"Invalid probability {key!r} for {context}: {value!r}")
    return value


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


def validate_file_hash(path_value: Any, hash_value: Any, label: str, context: str) -> tuple[str, str]:
    if not isinstance(path_value, str) or not path_value:
        raise RuntimeError(f"Missing {label}_path for {context}")
    if not isinstance(hash_value, str) or len(hash_value) != 64:
        raise RuntimeError(f"Missing/invalid {label}_sha256 for {context}")
    path = Path(path_value)
    if not path.is_file():
        raise RuntimeError(f"Missing {label} file for {context}: {path}")
    actual = sha256_file(path)
    if actual != hash_value:
        raise RuntimeError(
            f"{label} file hash mismatch for {context}: expected={hash_value} actual={actual} path={path}"
        )
    return str(path), actual


def validate_mask_hash(path_value: Any, hash_value: Any, label: str, context: str) -> tuple[str, str]:
    if not isinstance(path_value, str) or not path_value:
        raise RuntimeError(f"Missing {label}_path for {context}")
    if not isinstance(hash_value, str) or len(hash_value) != 64:
        raise RuntimeError(f"Missing/invalid {label}_sha256 for {context}")
    path = Path(path_value)
    if not path.is_file():
        raise RuntimeError(f"Missing {label} file for {context}: {path}")
    actual = logical_mask_sha256(path)
    if actual != hash_value:
        raise RuntimeError(
            f"{label} logical mask hash mismatch for {context}: expected={hash_value} actual={actual} path={path}"
        )
    return str(path), actual



def is_full_image_visual_fallback(row: dict[str, Any]) -> bool:
    return (
        row.get("visual_usability_fallback") is True
        or row.get("fallback_mode") is True
        or row.get("full_image_copy") is True
        or str(row.get("verification_mode", "")) == "full_image_no_usable_crop_fallback_v1"
        or str(row.get("crop_generation_method", "")) == "full_image_no_usable_crop_fallback_v1"
        or str(row.get("pair_key", "")) == "full_image_no_usable_crop_fallback_v1"
    )


def validate_fallback_mask_contract(stage05: dict[str, Any], context: str) -> tuple[None, None, None, None]:
    if stage05.get("subject_mask_applicable") is not False:
        raise RuntimeError(f"Full-image fallback must mark subject_mask_applicable=false for {context}")
    if stage05.get("object_mask_applicable") is not False:
        raise RuntimeError(f"Full-image fallback must mark object_mask_applicable=false for {context}")

    forbidden = (
        "subject_mask_path",
        "subject_mask_sha256",
        "object_mask_path",
        "object_mask_sha256",
        "original_subject_mask_path",
        "original_object_mask_path",
    )
    for key in forbidden:
        if stage05.get(key) is not None:
            raise RuntimeError(f"Full-image fallback mask field must be null for {context}: {key}={stage05.get(key)!r}")

    return None, None, None, None


def normalize_level_status(row: dict[str, Any], context: str) -> tuple[str, str, str, float, float]:
    decision = str(row.get("binary_decision", "")).upper()
    level = str(row.get("stage06_exact_relation_evidence_level", "")).upper()
    status = str(row.get("stage06_exact_relation_status", "")).upper()
    yes_probability = require_probability(row, "yes_probability", context)
    no_probability = require_probability(row, "no_probability", context)
    if abs((yes_probability + no_probability) - 1.0) > 1e-5:
        raise RuntimeError(
            f"Probability sum invalid for {context}: yes={yes_probability} no={no_probability}"
        )
    if decision == "YES":
        if level not in {"LEVEL_3", "LEVEL_4"} or status != "CONFIRMED":
            raise RuntimeError(
                f"Inconsistent positive verifier result for {context}: {level}/{status}/{decision}"
            )
        if yes_probability <= no_probability:
            raise RuntimeError(f"YES decision does not match probability argmax for {context}")
    elif decision == "NO":
        # Core verifier binary decision/probability is the source of truth.
        # Some capped Qwen explanations contain a contradictory structured evidence block,
        # e.g. LEVEL_3/CONFIRMED/NO. For Stage07 selection, normalize those to negative.
        if no_probability < yes_probability:
            raise RuntimeError(f"NO decision does not match probability argmax for {context}")
        allowed = (level == "LEVEL_0" and status == "CONTRADICTED") or (
            level in {"LEVEL_1", "LEVEL_2"} and status == "NOT_CONFIRMED"
        )
        if not allowed:
            level = "LEVEL_0"
            status = "NOT_CONFIRMED"
    else:
        raise RuntimeError(f"Invalid binary_decision for {context}: {decision!r}")
    return decision, level, status, yes_probability, no_probability


def selection_sort_key(candidate: dict[str, Any]) -> tuple[float, int, str, str]:
    return (
        -float(candidate["yes_probability"]),
        int(candidate["candidate_rank"]),
        str(candidate["pair_key"]),
        str(candidate["candidate_uid"]),
    )


def candidate_projection(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_uid": candidate["candidate_uid"],
        "candidate_rank": candidate["candidate_rank"],
        "pair_key": candidate["pair_key"],
        "yes_probability": candidate["yes_probability"],
        "no_probability": candidate["no_probability"],
        "binary_decision": candidate["binary_decision"],
        "stage06_exact_relation_evidence_level": candidate["stage06_exact_relation_evidence_level"],
        "stage06_exact_relation_status": candidate["stage06_exact_relation_status"],
        "verifier_positive": candidate["verifier_positive"],
        "full_image_visual_fallback": candidate.get("full_image_visual_fallback"),
        "visual_usability_fallback": candidate.get("visual_usability_fallback"),
        "fallback_mode": candidate.get("fallback_mode"),
        "subject_mask_applicable": candidate.get("subject_mask_applicable"),
        "object_mask_applicable": candidate.get("object_mask_applicable"),
        "subject_mask_path": candidate["subject_mask_path"],
        "subject_mask_sha256": candidate["subject_mask_sha256"],
        "object_mask_path": candidate["object_mask_path"],
        "object_mask_sha256": candidate["object_mask_sha256"],
        "crop_path": candidate["crop_path"],
        "crop_clean_path": candidate["crop_clean_path"],
        "locked_crop_sha256": candidate["locked_crop_sha256"],
    }


def prefixed_candidate_fields(prefix: str, candidate: dict[str, Any] | None) -> dict[str, Any]:
    keys = [
        "candidate_uid",
        "candidate_rank",
        "pair_key",
        "yes_probability",
        "no_probability",
        "binary_decision",
        "stage06_exact_relation_evidence_level",
        "stage06_exact_relation_status",
        "full_image_visual_fallback",
        "visual_usability_fallback",
        "fallback_mode",
        "subject_mask_applicable",
        "object_mask_applicable",
        "subject_mask_path",
        "subject_mask_sha256",
        "object_mask_path",
        "object_mask_sha256",
        "crop_path",
        "crop_clean_path",
        "locked_crop_sha256",
    ]
    return {f"{prefix}_{key}": (candidate.get(key) if candidate else None) for key in keys}


def build_run_contract(args: argparse.Namespace, stage05_semantic_sha: str, stage06_semantic_sha: str, script_sha: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stage05_candidate_set_sha256": stage05_semantic_sha,
        "stage06_candidate_set_sha256": stage06_semantic_sha,
        "script_sha256": script_sha,
        "missing_policy": args.missing_policy,
        "selection_policy": SELECTION_POLICY,
        "probability_sum_tolerance": 1e-5,
        "asset_hash_contract": {
            "subject_mask_sha256": "stage05_logical_bool_mask_v1",
            "object_mask_sha256": "stage05_logical_bool_mask_v1",
            "locked_crop_sha256": "raw_file_sha256",
        },
    }


def load_resume_config(work_dir: Path) -> dict[str, Any] | None:
    config_path = work_dir / "run_config.json"
    if not config_path.is_file():
        return None
    return json.loads(config_path.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage05-jsonl", required=True)
    parser.add_argument("--stage06-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--missing-policy", choices=["error", "diagnostic"], default="error")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    stage05_path = Path(args.stage05_jsonl).resolve()
    stage06_path = Path(args.stage06_jsonl).resolve()
    output_path = Path(args.output_jsonl).resolve()
    summary_path = Path(args.summary_json).resolve()
    work_dir = Path(args.work_dir).resolve()
    script_path = Path(__file__).resolve()

    for path in (stage05_path, stage06_path):
        if not path.is_file():
            raise RuntimeError(f"Missing input: {path}")

    stage05_file_sha = sha256_file(stage05_path)
    stage06_file_sha = sha256_file(stage06_path)
    script_sha = sha256_file(script_path)
    stage05_rows = read_jsonl(stage05_path)
    stage06_rows = read_jsonl(stage06_path)
    if not stage05_rows:
        raise RuntimeError("Stage 05 input is empty")
    stage05_semantic_sha = semantic_rows_sha256(stage05_rows)
    stage06_semantic_sha = semantic_rows_sha256(stage06_rows)
    contract = build_run_contract(args, stage05_semantic_sha, stage06_semantic_sha, script_sha)
    run_fingerprint = canonical_sha256(contract)
    contract["stage07_run_fingerprint"] = run_fingerprint

    if work_dir.exists():
        if not args.resume:
            raise RuntimeError(f"Work directory already exists; use --resume or a new path: {work_dir}")
        previous = load_resume_config(work_dir)
        if previous != contract:
            raise RuntimeError(
                "Resume fingerprint mismatch. Existing Stage 07 work directory belongs to a different "
                "Stage05/Stage06/selection contract."
            )
        complete_path = work_dir / "complete.json"
        if complete_path.is_file() and output_path.is_file() and summary_path.is_file():
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if (
                complete.get("stage07_run_fingerprint") == run_fingerprint
                and complete.get("output_sha256") == sha256_file(output_path)
                and complete.get("summary_sha256") == sha256_file(summary_path)
            ):
                print("[RTPT] Stage 07 | exact resume proof passed | outputs already complete", flush=True)
                return
            raise RuntimeError("Stage 07 resume completion marker/output hash mismatch")
        raise RuntimeError("Stage 07 resume requested but prior work is incomplete")

    work_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(work_dir / "run_config.json", contract)
    atomic_write_text(work_dir / ".stage07_work_dir", f"{SCHEMA_VERSION}\n")

    stage05_by_uid: dict[str, dict[str, Any]] = {}
    for row in stage05_rows:
        uid = require_string(row, "candidate_uid", f"Stage05 line {row['_stage07_source_line']}")
        if uid in stage05_by_uid:
            raise RuntimeError(f"Duplicate Stage 05 candidate_uid: {uid}")
        stage05_by_uid[uid] = row

    stage06_by_uid: dict[str, dict[str, Any]] = {}
    for row in stage06_rows:
        uid = require_string(row, "candidate_uid", f"Stage06 line {row['_stage07_source_line']}")
        if uid in stage06_by_uid:
            raise RuntimeError(f"Duplicate Stage 06 candidate_uid: {uid}")
        stage06_by_uid[uid] = row

    stage05_uids = set(stage05_by_uid)
    stage06_uids = set(stage06_by_uid)
    missing = sorted(stage05_uids - stage06_uids)
    extra = sorted(stage06_uids - stage05_uids)
    if (missing or extra) and args.missing_policy == "error":
        raise RuntimeError(
            f"Stage 05/06 candidate coverage mismatch: missing_stage06={missing[:10]} "
            f"extra_stage06={extra[:10]}"
        )
    if extra:
        raise RuntimeError(f"Extra Stage 06 candidates are never allowed: {extra[:10]}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    diagnostic_missing: list[str] = []

    for uid in sorted(stage05_by_uid):
        stage05 = stage05_by_uid[uid]
        stage06 = stage06_by_uid.get(uid)
        if stage06 is None:
            diagnostic_missing.append(uid)
            continue
        for field in IDENTITY_FIELDS:
            if stage05.get(field) != stage06.get(field):
                raise RuntimeError(
                    f"Stage 05/06 identity mismatch for {uid} field={field}: "
                    f"stage05={stage05.get(field)!r} stage06={stage06.get(field)!r}"
                )
        context = uid
        candidate_rank = require_int(stage05, "candidate_rank", context)
        pair_key = require_string(stage05, "pair_key", context)
        decision, level, status, yes_probability, no_probability = normalize_level_status(stage06, context)

        full_image_visual_fallback = is_full_image_visual_fallback(stage05)
        if full_image_visual_fallback:
            subject_mask_path, subject_mask_sha, object_mask_path, object_mask_sha = validate_fallback_mask_contract(
                stage05, context
            )
        else:
            subject_mask_path, subject_mask_sha = validate_mask_hash(
                stage05.get("subject_mask_path"), stage05.get("subject_mask_sha256"), "subject_mask", context
            )
            object_mask_path, object_mask_sha = validate_mask_hash(
                stage05.get("object_mask_path"), stage05.get("object_mask_sha256"), "object_mask", context
            )

        crop_path, crop_sha = validate_file_hash(
            stage05.get("crop_path"), stage05.get("locked_crop_sha256"), "locked_crop", context
        )

        crop_clean_raw = stage05.get("crop_clean_path")
        if full_image_visual_fallback and not crop_clean_raw:
            crop_clean_path = crop_path
        else:
            crop_clean_path = require_string(stage05, "crop_clean_path", context)
            if not Path(crop_clean_path).is_file():
                raise RuntimeError(f"Missing clean crop for {context}: {crop_clean_path}")

        candidate = {
            "candidate_uid": uid,
            "pipeline_item_id": require_string(stage05, "pipeline_item_id", context),
            "source_dataset_relation_id": str(
                stage05.get("source_dataset_relation_id") or stage05.get("pipeline_item_id")
            ),
            "candidate_rank": candidate_rank,
            "pair_key": pair_key,
            "subject": require_string(stage05, "subject", context),
            "relation": require_string(stage05, "relation", context),
            "object": require_string(stage05, "object", context),
            "relation_family": require_string(stage05, "relation_family", context),
            "caption": stage05.get("caption"),
            "yes_probability": yes_probability,
            "no_probability": no_probability,
            "binary_decision": decision,
            "stage06_exact_relation_evidence_level": level,
            "stage06_exact_relation_status": status,
            "verifier_positive": decision == "YES",
            "full_image_visual_fallback": full_image_visual_fallback,
            "visual_usability_fallback": stage05.get("visual_usability_fallback"),
            "fallback_mode": stage05.get("fallback_mode"),
            "subject_mask_applicable": stage05.get("subject_mask_applicable"),
            "object_mask_applicable": stage05.get("object_mask_applicable"),
            "subject_mask_path": subject_mask_path,
            "subject_mask_sha256": subject_mask_sha,
            "object_mask_path": object_mask_path,
            "object_mask_sha256": object_mask_sha,
            "crop_path": crop_path,
            "crop_clean_path": crop_clean_path,
            "locked_crop_sha256": crop_sha,
            "stage05_config_fingerprint": stage05.get("_stage05_config_fingerprint"),
            "stage06_run_fingerprint": stage06.get("stage06_run_fingerprint"),
            "stage06_core_sha256": stage06.get("stage06_core_sha256"),
            "stage06_prompt_fingerprint": stage06.get("stage06_prompt_fingerprint"),
        }
        groups[candidate["pipeline_item_id"]].append(candidate)

    if diagnostic_missing:
        raise RuntimeError(
            "Diagnostic missing rows are not emitted in locked Stage 07 output; missing candidate_uids="
            f"{diagnostic_missing[:10]}"
        )

    outputs: list[dict[str, Any]] = []
    group_ids = sorted(groups)
    total_groups = len(group_ids)
    family_counts: Counter[str] = Counter()
    found_count = 0

    for index, group_id in enumerate(group_ids, 1):
        group_started = time.perf_counter()
        candidates = groups[group_id]
        identity_fields = ("source_dataset_relation_id", "subject", "relation", "object", "relation_family", "caption")
        for field in identity_fields:
            values = {json.dumps(c.get(field), sort_keys=True, ensure_ascii=False) for c in candidates}
            if len(values) != 1:
                raise RuntimeError(f"Inconsistent {field} within group {group_id}: {values}")

        # candidate_uid is the strict row identity. Repeated rank or pair_key values are
        # allowed so the complete deterministic tie-break can be exercised; candidate_uid
        # remains the final ordering key.

        ordered = sorted(candidates, key=selection_sort_key)
        positives = [c for c in ordered if c["verifier_positive"]]
        selected = positives[0] if positives else None
        evidence = selected if selected else ordered[0]
        relation_found = selected is not None
        if relation_found:
            found_count += 1
        family_counts[evidence["relation_family"]] += 1

        stage05_fps = sorted({str(c.get("stage05_config_fingerprint")) for c in candidates})
        stage06_run_fps = sorted({str(c.get("stage06_run_fingerprint")) for c in candidates})
        stage06_core_hashes = sorted({str(c.get("stage06_core_sha256")) for c in candidates})
        stage06_prompt_fps = sorted({str(c.get("stage06_prompt_fingerprint")) for c in candidates})

        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pipeline_item_id": group_id,
            "source_dataset_relation_id": evidence["source_dataset_relation_id"],
            "subject": evidence["subject"],
            "relation": evidence["relation"],
            "object": evidence["object"],
            "relation_family": evidence["relation_family"],
            "caption": evidence["caption"],
            "relation_found": relation_found,
            "selected_for_replacement": relation_found,
            "candidate_count": len(candidates),
            "positive_candidate_count": len(positives),
            "selection_policy": SELECTION_POLICY,
            "all_no_policy": "no_replacement_preserve_strongest_rejected_as_evidence",
            "stage05_candidate_set_sha256": stage05_semantic_sha,
            "stage06_candidate_set_sha256": stage06_semantic_sha,
            "stage05_config_fingerprints": stage05_fps,
            "stage06_run_fingerprints": stage06_run_fps,
            "stage06_core_sha256_values": stage06_core_hashes,
            "stage06_prompt_fingerprints": stage06_prompt_fps,
            "stage07_run_fingerprint": run_fingerprint,
            "ordered_candidate_audit": [candidate_projection(c) for c in ordered],
        }
        row.update(prefixed_candidate_fields("selected", selected))
        row.update(prefixed_candidate_fields("evidence", evidence))
        outputs.append(row)

        elapsed = time.perf_counter() - group_started
        overall_elapsed = time.perf_counter() - started
        avg = overall_elapsed / index
        remaining = max(0.0, avg * (total_groups - index))
        print(
            f"[RTPT] Stage 07 selection | relation {index}/{total_groups} | "
            f"id={group_id} | candidates={len(candidates)} | positives={len(positives)} | "
            f"found={str(relation_found).lower()} | relation_elapsed={elapsed:.6f}s | "
            f"elapsed={overall_elapsed:.3f}s | remaining~{remaining:.3f}s",
            flush=True,
        )

    outputs.sort(key=lambda row: row["pipeline_item_id"])
    write_jsonl_atomic(output_path, outputs)
    output_sha = sha256_file(output_path)

    summary = {
        "status": "passed",
        "schema_version": SCHEMA_VERSION,
        "stage07_run_fingerprint": run_fingerprint,
        "stage05_path": str(stage05_path),
        "stage05_file_sha256": stage05_file_sha,
        "stage05_candidate_set_sha256": stage05_semantic_sha,
        "stage06_path": str(stage06_path),
        "stage06_file_sha256": stage06_file_sha,
        "stage06_candidate_set_sha256": stage06_semantic_sha,
        "output_path": str(output_path),
        "output_sha256": output_sha,
        "candidate_count": len(stage05_rows),
        "relation_count": len(outputs),
        "relation_found_count": found_count,
        "all_no_count": len(outputs) - found_count,
        "family_relation_counts": dict(sorted(family_counts.items())),
        "wall_clock_seconds": time.perf_counter() - started,
        "selection_policy": SELECTION_POLICY,
        "missing_policy": args.missing_policy,
    }
    atomic_write_json(summary_path, summary)
    summary_sha = sha256_file(summary_path)
    atomic_write_json(
        work_dir / "complete.json",
        {
            "stage07_run_fingerprint": run_fingerprint,
            "output_sha256": output_sha,
            "summary_sha256": summary_sha,
        },
    )
    print(
        f"[RTPT] Stage 07 selection | completed | relations={len(outputs)} | "
        f"found={found_count} | all_no={len(outputs) - found_count} | "
        f"wall_clock={summary['wall_clock_seconds']:.6f}s",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STAGE07_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
