#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
CORE_REQUIRED_OUTPUTS = [
    "retained_subject_candidates_cleaned.jsonl",
    "retained_object_candidates_cleaned.jsonl",
    "candidate_cluster_audit.csv",
    "all_current_pairs.csv",
    "all_cleaned_pairs.csv",
    "rejected_near_duplicate_pairs.csv",
    "top_cleaned_pairs.csv",
    "verifier_input.jsonl",
    "cleaned_pair_summary.json",
    "index.html",
    "current_top20_contact_sheet.jpg",
    "cleaned_top20_contact_sheet.jpg",
    "rejected_top20_contact_sheet.jpg",
]
RELATION_SUMMARY_NAME = "stage04_relation_summary.json"
LOCKED_TOP_K = 20
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"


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
        raise ValueError(f"Unsafe relation ID: {relation_id!r}")
    return relation_id


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def read_csv_allow_empty(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    if path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def pair_identity(row: dict[str, Any]) -> str | None:
    pair_key = row.get("pair_key")
    if pair_key not in (None, ""):
        return "pair:" + str(pair_key)
    subject_id = row.get("subject_candidate_id")
    object_id = row.get("object_candidate_id")
    if subject_id not in (None, "") and object_id not in (None, ""):
        return f"ids:{subject_id}::{object_id}"
    return None


def integer_rank(row: dict[str, Any]) -> int | None:
    try:
        return int(row.get("candidate_rank"))
    except (TypeError, ValueError):
        return None


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    seen: set[str] = set()
    for row in rows:
        relation_id = validate_relation_id(row.get("relation_id"))
        if relation_id in seen:
            raise ValueError(f"Duplicate relation ID in manifest: {relation_id}")
        seen.add(relation_id)
    return rows


def current_input_hashes(manifest_row: dict[str, Any]) -> dict[str, str]:
    paths = manifest_row.get("stage03_required_inputs", {})
    if not isinstance(paths, dict):
        raise TypeError("stage03_required_inputs must be an object")
    result: dict[str, str] = {}
    for key, value in paths.items():
        path = Path(str(value)).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        result[str(key)] = sha256_file(path)
    return result


def core_output_inventory(relation_output: Path) -> list[dict[str, Any]]:
    files = sorted(
        path
        for path in relation_output.rglob("*")
        if path.is_file() and path.name != RELATION_SUMMARY_NAME
    )
    return [
        {
            "relative_path": path.relative_to(relation_output).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
    ]


def validate_relation_output(
    manifest_row: dict[str, Any],
    relation_output: Path,
    core_path: Path,
    *,
    expected_fingerprint: str | None = None,
    require_relation_summary: bool = True,
) -> dict[str, Any]:
    relation_id = validate_relation_id(manifest_row.get("relation_id"))
    relation_output = relation_output.resolve()
    core_path = core_path.resolve()
    errors: list[str] = []

    if relation_output.name != relation_id:
        errors.append(
            f"relation output directory name mismatch: {relation_output.name!r}"
        )

    for name in CORE_REQUIRED_OUTPUTS:
        if not (relation_output / name).is_file():
            errors.append(f"missing required output: {name}")

    relation_summary_path = relation_output / RELATION_SUMMARY_NAME
    relation_summary = read_json(relation_summary_path)
    if require_relation_summary and not relation_summary:
        errors.append(f"missing or invalid {RELATION_SUMMARY_NAME}")

    actual_core_sha = sha256_file(core_path) if core_path.is_file() else "missing"
    if not core_path.is_file():
        errors.append(f"core file is missing: {core_path}")

    expected_input_hashes = manifest_row.get("stage03_input_sha256", {})
    try:
        actual_input_hashes = current_input_hashes(manifest_row)
    except Exception as exc:
        actual_input_hashes = {}
        errors.append(f"cannot hash Stage03 inputs: {exc}")

    if actual_input_hashes != expected_input_hashes:
        errors.append("Stage03 input hashes do not match the manifest")

    if relation_summary:
        if relation_summary.get("relation_id") != relation_id:
            errors.append("relation summary relation ID mismatch")
        if relation_summary.get("status") != "complete":
            errors.append("relation summary status is not complete")
        if relation_summary.get("configuration_fingerprint") != canonical_sha256(
            relation_summary.get("fingerprint_payload", {})
        ):
            errors.append("relation summary fingerprint is invalid")
        if expected_fingerprint is not None and relation_summary.get(
            "configuration_fingerprint"
        ) != expected_fingerprint:
            errors.append("relation summary fingerprint does not match expected")
        provenance = relation_summary.get("provenance", {})
        if provenance.get("core_sha256") != actual_core_sha:
            errors.append("relation summary core hash mismatch")
        if relation_summary.get("stage03_input_sha256") != actual_input_hashes:
            errors.append("relation summary Stage03 input hashes mismatch")
        timing = relation_summary.get("timing", {})
        if not timing.get("started_at_utc") or not timing.get("finished_at_utc"):
            errors.append("relation summary timing fields are missing")
        try:
            if float(timing.get("wall_clock_seconds", -1)) < 0:
                errors.append("relation summary wall-clock time is invalid")
        except (TypeError, ValueError):
            errors.append("relation summary wall-clock time is invalid")

    input_subjects = read_jsonl(
        Path(str(manifest_row["stage03_required_inputs"]["subject_candidates"]))
    )
    input_objects = read_jsonl(
        Path(str(manifest_row["stage03_required_inputs"]["object_candidates"]))
    )
    input_pairs = read_csv_allow_empty(
        Path(str(manifest_row["stage03_required_inputs"]["pair_metrics"]))
    )
    stage03_summary = read_json(
        Path(str(manifest_row["stage03_required_inputs"]["recovery_summary"]))
    )

    clean_subjects = read_jsonl(
        relation_output / "retained_subject_candidates_cleaned.jsonl"
    )
    clean_objects = read_jsonl(
        relation_output / "retained_object_candidates_cleaned.jsonl"
    )
    cluster_audit = read_csv_allow_empty(
        relation_output / "candidate_cluster_audit.csv"
    )
    current_pairs = read_csv_allow_empty(
        relation_output / "all_current_pairs.csv"
    )
    cleaned_pairs = read_csv_allow_empty(
        relation_output / "all_cleaned_pairs.csv"
    )
    rejected_path = relation_output / "rejected_near_duplicate_pairs.csv"
    rejected_pairs = read_csv_allow_empty(rejected_path)
    top_pairs = read_csv_allow_empty(
        relation_output / "top_cleaned_pairs.csv"
    )
    verifier_rows = read_jsonl(
        relation_output / "verifier_input.jsonl"
    )
    cleaned_summary = read_json(
        relation_output / "cleaned_pair_summary.json"
    )
    terminal_no_pair = (
        stage03_summary.get("relation_result_status")
        == NO_VALID_DISTINCT_PAIR_STATUS
        and cleaned_summary.get("relation_result_status")
        == NO_VALID_DISTINCT_PAIR_STATUS
    )
    summary_counts = cleaned_summary.get("counts", {})
    if not isinstance(summary_counts, dict):
        summary_counts = {}
        errors.append("cleaned_pair_summary counts is not an object")

    if not terminal_no_pair and not input_subjects:
        errors.append("Stage03 subject candidates are empty")
    if not terminal_no_pair and not input_objects:
        errors.append("Stage03 object candidates are empty")
    if not terminal_no_pair and not input_pairs:
        errors.append("Stage03 pair table is empty")
    if not terminal_no_pair and not clean_subjects:
        errors.append("cleaned subject candidates are empty")
    if not terminal_no_pair and not clean_objects:
        errors.append("cleaned object candidates are empty")
    if not terminal_no_pair and not cleaned_pairs:
        errors.append("cleaned pair table is empty")
    if terminal_no_pair:
        if input_subjects or input_objects or input_pairs:
            errors.append("terminal no-pair Stage03 inputs are nonempty")
        if clean_subjects or clean_objects or current_pairs or cleaned_pairs or top_pairs or verifier_rows:
            errors.append("terminal no-pair Stage04 outputs are nonempty")
        if cleaned_summary.get("upstream_terminal_reason") is None:
            errors.append("terminal no-pair upstream reason is missing")

    subject_ids = [str(row.get("candidate_id", "")) for row in clean_subjects]
    object_ids = [str(row.get("candidate_id", "")) for row in clean_objects]
    if any(not value for value in subject_ids):
        errors.append("a cleaned subject candidate ID is missing")
    if any(not value for value in object_ids):
        errors.append("a cleaned object candidate ID is missing")
    if len(set(subject_ids)) != len(subject_ids):
        errors.append("cleaned subject candidate IDs are not unique")
    if len(set(object_ids)) != len(object_ids):
        errors.append("cleaned object candidate IDs are not unique")

    subject_id_set = set(subject_ids)
    object_id_set = set(object_ids)
    for role, rows in (("subject", clean_subjects), ("object", clean_objects)):
        for row_number, row in enumerate(rows, start=1):
            mask_value = row.get("mask_path")
            if not mask_value:
                errors.append(f"{role} candidate {row_number} has no mask_path")
                continue
            mask_path = Path(str(mask_value)).resolve()
            if not mask_path.is_file():
                errors.append(f"{role} candidate mask is missing: {mask_path}")
            elif not is_within(mask_path, relation_output):
                errors.append(f"{role} candidate mask escapes relation output")

    for category, rows in (
        ("cleaned", cleaned_pairs),
        ("rejected", rejected_pairs),
        ("top", top_pairs),
    ):
        for row_number, row in enumerate(rows, start=1):
            if str(row.get("subject_candidate_id", "")) not in subject_id_set:
                errors.append(
                    f"{category} pair {row_number} references unknown subject"
                )
            if str(row.get("object_candidate_id", "")) not in object_id_set:
                errors.append(
                    f"{category} pair {row_number} references unknown object"
                )

    if len(cluster_audit) != len(input_subjects) + len(input_objects):
        errors.append("candidate_cluster_audit row count mismatch")
    if len(current_pairs) != len(input_pairs):
        errors.append("all_current_pairs row count mismatch")

    cartesian_count = len(clean_subjects) * len(clean_objects)
    if len(cleaned_pairs) + len(rejected_pairs) != cartesian_count:
        errors.append("cleaned plus rejected rows do not equal Cartesian product")

    try:
        summary_rejected = int(
            summary_counts.get("rejected_cross_role_near_duplicates", -1)
        )
    except (TypeError, ValueError):
        summary_rejected = -1
    if summary_rejected != len(rejected_pairs):
        errors.append("rejected-pair count does not match cleaned summary")
    if summary_rejected == 0 and rejected_path.is_file():
        pass
    elif summary_rejected > 0 and rejected_path.stat().st_size == 0:
        errors.append("nonzero rejected count has an empty rejected CSV")

    parameters = relation_summary.get("parameters", {}) if relation_summary else {}
    try:
        top_limit = int(parameters.get("top_pairs", -1))
    except (TypeError, ValueError):
        top_limit = -1

    if top_limit != LOCKED_TOP_K:
        errors.append(
            "Stage04 Top-K parameter is not locked to "
            f"{LOCKED_TOP_K}: {top_limit}"
        )

    expected_top_count = min(
        LOCKED_TOP_K,
        len(cleaned_pairs),
    )
    expected_shortage = (
        len(cleaned_pairs) < LOCKED_TOP_K
    )
    expected_shortage_count = max(
        0,
        LOCKED_TOP_K - len(cleaned_pairs),
    )

    if len(top_pairs) != expected_top_count:
        errors.append(
            "top_cleaned_pairs row count mismatch"
        )
    if len(verifier_rows) != len(top_pairs):
        errors.append(
            "verifier_input row count mismatch"
        )

    top_k_contract = cleaned_summary.get(
        "top_k_contract",
        {},
    )
    if not isinstance(top_k_contract, dict):
        top_k_contract = {}
        errors.append(
            "cleaned_pair_summary top_k_contract "
            "is not an object"
        )

    contract_expectations = {
        "requested_top_k": LOCKED_TOP_K,
        "available_valid_pairs": len(cleaned_pairs),
        "selected_top_k": expected_top_count,
        "shortage_count": expected_shortage_count,
    }

    for key, expected in contract_expectations.items():
        try:
            actual = int(
                top_k_contract.get(key, -1)
            )
        except (TypeError, ValueError):
            actual = -1

        if actual != expected:
            errors.append(
                "top_k_contract mismatch for "
                f"{key}: {actual} != {expected}"
            )

    if (
        top_k_contract.get("shortage")
        is not expected_shortage
    ):
        errors.append(
            "top_k_contract shortage flag does not "
            "match available pairs"
        )

    cleaned_ranks = [integer_rank(row) for row in cleaned_pairs]
    if cleaned_ranks != list(range(len(cleaned_pairs))):
        errors.append("cleaned pair ranks are not contiguous zero-based ranks")
    top_ranks = [integer_rank(row) for row in top_pairs]
    if top_ranks != list(range(len(top_pairs))):
        errors.append("top pair ranks are not contiguous zero-based ranks")

    cleaned_ids = [pair_identity(row) for row in cleaned_pairs]
    top_ids = [pair_identity(row) for row in top_pairs]
    verifier_ids = [pair_identity(row) for row in verifier_rows]
    rejected_ids = {
        value for value in map(pair_identity, rejected_pairs) if value is not None
    }
    if any(value is None for value in cleaned_ids):
        errors.append("a cleaned pair has no identity")
    if any(value is None for value in top_ids):
        errors.append("a top pair has no identity")
    if any(value is None for value in verifier_ids):
        errors.append("a verifier row has no identity")
    if top_ids != cleaned_ids[: len(top_ids)]:
        errors.append("top pairs are not the leading cleaned pairs")
    if verifier_ids != top_ids:
        errors.append("verifier rows do not match top pairs")
    if any(value in rejected_ids for value in verifier_ids if value is not None):
        errors.append("a rejected pair appears in verifier input")

    summary_expectations = {
        "input_subject_candidates": len(input_subjects),
        "input_object_candidates": len(input_objects),
        "cleaned_subject_instances": len(clean_subjects),
        "cleaned_object_instances": len(clean_objects),
        "current_pairs": len(current_pairs),
        "cleaned_pairs": len(cleaned_pairs),
        "rejected_cross_role_near_duplicates": len(rejected_pairs),
        "top_pairs_for_verifier": len(verifier_rows),
    }
    for key, expected in summary_expectations.items():
        try:
            actual = int(summary_counts.get(key, -1))
        except (TypeError, ValueError):
            actual = -1
        if actual != expected:
            errors.append(
                f"cleaned summary count mismatch for {key}: {actual} != {expected}"
            )

    if relation_summary:
        expected_inventory = relation_summary.get("core_output_inventory", [])
        actual_inventory = core_output_inventory(relation_output)
        if expected_inventory != actual_inventory:
            errors.append("core output inventory differs from relation summary")

    return {
        "relation_id": relation_id,
        "status": "passed" if not errors else "failed",
        "relation_result_status": (
            NO_VALID_DISTINCT_PAIR_STATUS
            if terminal_no_pair and not errors
            else "ordinary"
        ),
        "relation_output": str(relation_output),
        "configuration_fingerprint": relation_summary.get(
            "configuration_fingerprint"
        ),
        "top_k_contract": {
            "requested_top_k": LOCKED_TOP_K,
            "available_valid_pairs": len(cleaned_pairs),
            "selected_top_k": len(top_pairs),
            "shortage": (
                len(cleaned_pairs) < LOCKED_TOP_K
            ),
            "shortage_count": max(
                0,
                LOCKED_TOP_K - len(cleaned_pairs),
            ),
        },
        "counts": {
            "requested_top_k": LOCKED_TOP_K,
            "available_valid_pairs": len(cleaned_pairs),
            "selected_top_k": len(top_pairs),
            "top_k_shortage": int(
                len(cleaned_pairs) < LOCKED_TOP_K
            ),
            "top_k_shortage_count": max(
                0,
                LOCKED_TOP_K - len(cleaned_pairs),
            ),
            "input_subject_candidates": len(input_subjects),
            "input_object_candidates": len(input_objects),
            "input_pairs": len(input_pairs),
            "cleaned_subject_candidates": len(clean_subjects),
            "cleaned_object_candidates": len(clean_objects),
            "cluster_audit_rows": len(cluster_audit),
            "current_pairs": len(current_pairs),
            "cleaned_pairs": len(cleaned_pairs),
            "rejected_pairs": len(rejected_pairs),
            "top_pairs": len(top_pairs),
            "verifier_rows": len(verifier_rows),
            "core_output_files": len(core_output_inventory(relation_output))
            if relation_output.is_dir()
            else 0,
        },
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--core", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    started = time.time()
    started_utc = datetime.now(timezone.utc)
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    relations_root = (output_root / "relations").resolve()
    core_path = Path(args.core).resolve()
    summary_path = Path(args.summary_json).resolve()

    rows = load_manifest(manifest_path)
    results: list[dict[str, Any]] = []
    all_errors: list[str] = []
    aggregate: dict[str, int] = {
        "requested_top_k": 0,
        "available_valid_pairs": 0,
        "selected_top_k": 0,
        "top_k_shortage": 0,
        "top_k_shortage_count": 0,
        "input_subject_candidates": 0,
        "input_object_candidates": 0,
        "input_pairs": 0,
        "cleaned_subject_candidates": 0,
        "cleaned_object_candidates": 0,
        "cluster_audit_rows": 0,
        "current_pairs": 0,
        "cleaned_pairs": 0,
        "rejected_pairs": 0,
        "top_pairs": 0,
        "verifier_rows": 0,
        "core_output_files": 0,
    }

    for index, row in enumerate(rows, start=1):
        relation_id = validate_relation_id(row.get("relation_id"))
        relation_output = (relations_root / relation_id).resolve()
        if not is_within(relation_output, relations_root):
            result = {
                "relation_id": relation_id,
                "status": "failed",
                "counts": {},
                "errors": ["relation output escapes Stage04 relations root"],
            }
        else:
            result = validate_relation_output(row, relation_output, core_path)
        results.append(result)
        for key in aggregate:
            aggregate[key] += int(result.get("counts", {}).get(key, 0))
        for error in result.get("errors", []):
            all_errors.append(f"{relation_id}: {error}")

        elapsed = time.time() - started
        average = elapsed / index
        remaining = average * (len(rows) - index)
        print(
            f"[RTPT] Stage04 validate {index}/{len(rows)} "
            f"relation={relation_id} status={result['status']} "
            f"elapsed={elapsed:.2f}s remaining={remaining:.2f}s",
            flush=True,
        )

    report = {
        "schema_version": 1,
        "stage": "04_clean_rank_pairs_validation",
        "status": "passed" if not all_errors else "failed",
        "started_at_utc": started_utc.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "output_root": str(output_root),
        "core": str(core_path),
        "core_sha256": sha256_file(core_path),
        "counts": {
            "relation_rows": len(rows),
            "passed_relations": sum(result["status"] == "passed" for result in results),
            "failed_relations": sum(result["status"] != "passed" for result in results),
            "ordinary_relation_count": sum(
                result["status"] == "passed"
                and result.get("relation_result_status") == "ordinary"
                for result in results
            ),
            "zero_pair_terminal_relation_count": sum(
                result["status"] == "passed"
                and result.get("relation_result_status")
                == NO_VALID_DISTINCT_PAIR_STATUS
                for result in results
            ),
            "failed_relation_count": sum(
                result["status"] != "passed"
                for result in results
            ),
            **aggregate,
            "errors": len(all_errors),
        },
        "relations": results,
        "errors": all_errors,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)

    print(f"STAGE04_VALIDATION_STATUS={report['status']}")
    print(f"STAGE04_VALIDATION_RELATIONS={len(rows)}")
    print(f"STAGE04_VALIDATION_ERRORS={len(all_errors)}")
    print(f"STAGE04_VALIDATION_SUMMARY={summary_path}")
    if all_errors:
        for error in all_errors[:100]:
            print("ERROR:", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
