#!/usr/bin/env python3
"""Byte-preserving numeric merge for caption-level relation-extraction shards.

This is Step 4 of the locked relation-aware HiFi pipeline. It validates the
Step 3 shard contract, then concatenates relation JSONL and raw-audit JSONL
files in numeric shard order without parsing/re-writing the merged content,
adding separators, sorting records, deduplicating, or modifying fields.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:
    from rtpt.rtpt import RTPT
except ImportError as exc:
    raise ImportError(
        "RTPT is required. Install it with: python -m pip install rtpt==0.0.4"
    ) from exc


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes_from_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def load_json_object(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def active_manifest_row_count(manifest_path: Path, limit_source_rows: int) -> int:
    count = 0
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid manifest JSONL at {manifest_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise TypeError(f"Expected object at {manifest_path}:{line_number}")
            count += 1
            if limit_source_rows > 0 and count >= limit_source_rows:
                break
    if count < 1:
        raise ValueError(f"Manifest contains no active rows: {manifest_path}")
    return count


def expected_indices(row_count: int, shard_id: int, num_shards: int) -> Set[int]:
    return {index for index in range(row_count) if index % num_shards == shard_id}


def shard_paths(shard_root: Path, dataset_id: str, shard_id: int, num_shards: int) -> Dict[str, Path]:
    width = max(3, len(str(max(0, num_shards - 1))))
    stem = f"{dataset_id}_relations_shard{shard_id:0{width}d}"
    return {
        "relations": shard_root / f"{stem}.jsonl",
        "audit": shard_root / f"{stem}.raw_audit.jsonl",
        "summary": shard_root / f"{stem}.summary.json",
    }


def read_jsonl_for_validation(
    path: Path,
    *,
    required_source_indices: Optional[Set[int]] = None,
    relation_ids: Optional[Set[str]] = None,
    unique_source_indices: bool = False,
) -> Tuple[int, Set[int]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    count = 0
    seen_indices: Set[int] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            if "source_sample_index" not in row:
                raise KeyError(f"Missing source_sample_index at {path}:{line_number}")
            source_index = int(row["source_sample_index"])
            if required_source_indices is not None and source_index not in required_source_indices:
                raise ValueError(
                    f"Wrong shard membership at {path}:{line_number}: source_sample_index={source_index}"
                )
            if unique_source_indices and source_index in seen_indices:
                raise ValueError(
                    f"Duplicate source_sample_index at {path}:{line_number}: {source_index}"
                )
            seen_indices.add(source_index)

            if relation_ids is not None:
                relation_id = str(row.get("relation_id", ""))
                if not relation_id:
                    raise ValueError(f"Missing relation_id at {path}:{line_number}")
                if relation_id in relation_ids:
                    raise ValueError(f"Duplicate relation_id across shards: {relation_id}")
                relation_ids.add(relation_id)
            count += 1
    return count, seen_indices


def validate_shards(
    *,
    run_config: Mapping[str, Any],
    run_config_path: Path,
    shard_root: Path,
    dataset_id: str,
    num_shards: int,
) -> Dict[str, Any]:
    signature = run_config.get("signature", {})
    manifest_path = Path(str(signature.get("manifest_jsonl", ""))).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest from run_config does not exist: {manifest_path}")

    manifest_hash = str(signature.get("manifest_sha256", ""))
    actual_manifest_hash = sha256_file(manifest_path)
    if manifest_hash != actual_manifest_hash:
        raise RuntimeError(
            "Manifest hash no longer matches run_config. "
            f"saved={manifest_hash} actual={actual_manifest_hash}"
        )

    limit_source_rows = int(signature.get("limit_source_rows", 0))
    row_count = active_manifest_row_count(manifest_path, limit_source_rows)
    relation_ids: Set[str] = set()
    shard_records: List[Dict[str, Any]] = []
    total_relations = 0
    total_audit = 0
    total_calls = 0
    total_missing_hsg = 0

    for shard_id in range(num_shards):
        paths = shard_paths(shard_root, dataset_id, shard_id, num_shards)
        for role, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing shard {role}: {path}")

        summary = load_json_object(paths["summary"])
        expected = expected_indices(row_count, shard_id, num_shards)
        expected_count = len(expected)
        timing = summary.get("timing", {})
        config = summary.get("config", {})
        calls = int(summary.get("caption_level_llm_calls", -1))
        missing_hsg = int(summary.get("skipped", {}).get("missing_hsg_for_caption", 0))
        accepted = int(summary.get("accepted_relations", -1))

        checks = {
            "source_rows_seen": int(summary.get("source_rows_seen", -1)) == expected_count,
            "calls_plus_missing_hsg": calls >= 0 and calls + missing_hsg == expected_count,
            "processed_caption_iterations": int(timing.get("processed_caption_iterations", -1)) == expected_count,
            "expected_caption_iterations": int(timing.get("expected_caption_iterations", -1)) == expected_count,
            "num_shards": int(config.get("num_shards", -1)) == num_shards,
            "shard_id": int(config.get("shard_id", -1)) == shard_id,
            "accepted_relations_nonnegative": accepted >= 0,
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise RuntimeError(
                f"Shard {shard_id} summary validation failed: {failed_checks}; summary={paths['summary']}"
            )

        relation_count, relation_source_indices = read_jsonl_for_validation(
            paths["relations"],
            required_source_indices=expected,
            relation_ids=relation_ids,
        )
        audit_count, audit_source_indices = read_jsonl_for_validation(
            paths["audit"],
            required_source_indices=expected,
            unique_source_indices=True,
        )

        if relation_count != accepted:
            raise RuntimeError(
                f"Shard {shard_id}: relation rows={relation_count}, accepted_relations={accepted}"
            )
        if audit_count != calls:
            raise RuntimeError(f"Shard {shard_id}: raw-audit rows={audit_count}, LLM calls={calls}")
        missing_audit_indices = expected - audit_source_indices
        if missing_hsg == 0 and audit_source_indices != expected:
            raise RuntimeError(
                f"Shard {shard_id}: full-HSG shard lacks raw-audit coverage; "
                f"first_missing={sorted(missing_audit_indices)[:10]}"
            )
        if missing_hsg > 0 and len(missing_audit_indices) != missing_hsg:
            raise RuntimeError(
                f"Shard {shard_id}: missing raw-audit indices={len(missing_audit_indices)}, "
                f"missing_hsg_for_caption={missing_hsg}"
            )

        shard_records.append(
            {
                "shard_id": shard_id,
                "expected_source_rows": expected_count,
                "relation_rows": relation_count,
                "raw_audit_rows": audit_count,
                "llm_calls": calls,
                "missing_hsg_rows": missing_hsg,
                "relations_path": str(paths["relations"]),
                "relations_sha256": sha256_file(paths["relations"]),
                "relations_bytes": paths["relations"].stat().st_size,
                "raw_audit_path": str(paths["audit"]),
                "raw_audit_sha256": sha256_file(paths["audit"]),
                "raw_audit_bytes": paths["audit"].stat().st_size,
                "summary_path": str(paths["summary"]),
                "summary_sha256": sha256_file(paths["summary"]),
            }
        )
        total_relations += relation_count
        total_audit += audit_count
        total_calls += calls
        total_missing_hsg += missing_hsg

    return {
        "run_config_path": str(run_config_path),
        "run_config_sha256": sha256_file(run_config_path),
        "manifest_jsonl": str(manifest_path),
        "manifest_sha256": actual_manifest_hash,
        "active_manifest_rows": row_count,
        "num_shards": num_shards,
        "total_relation_rows": total_relations,
        "total_raw_audit_rows": total_audit,
        "total_llm_calls": total_calls,
        "total_missing_hsg_rows": total_missing_hsg,
        "unique_relation_ids": len(relation_ids),
        "shards": shard_records,
    }


def outputs_match_sources(
    relation_sources: Sequence[Path],
    audit_sources: Sequence[Path],
    relation_output: Path,
    audit_output: Path,
) -> bool:
    if not relation_output.is_file() or not audit_output.is_file():
        return False
    if relation_output.stat().st_size != sum(path.stat().st_size for path in relation_sources):
        return False
    if audit_output.stat().st_size != sum(path.stat().st_size for path in audit_sources):
        return False
    return (
        sha256_file(relation_output) == sha256_bytes_from_files(relation_sources)
        and sha256_file(audit_output) == sha256_bytes_from_files(audit_sources)
    )


def completed_merge_is_valid(
    *,
    relation_sources: Sequence[Path],
    audit_sources: Sequence[Path],
    relation_output: Path,
    audit_output: Path,
    summary_output: Path,
    run_config_path: Path,
    dataset_id: str,
    num_shards: int,
) -> bool:
    if not outputs_match_sources(
        relation_sources, audit_sources, relation_output, audit_output
    ):
        return False
    if not summary_output.is_file():
        return False
    try:
        summary = load_json_object(summary_output)
    except Exception:
        return False
    return (
        summary.get("status") == "complete"
        and summary.get("dataset_id") == dataset_id
        and int(summary.get("counts", {}).get("num_shards", -1)) == num_shards
        and summary.get("inputs", {}).get("run_config_sha256")
        == sha256_file(run_config_path)
        and summary.get("output_hashes", {}).get("relations_sha256")
        == sha256_file(relation_output)
        and summary.get("output_hashes", {}).get("raw_audit_sha256")
        == sha256_file(audit_output)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and byte-concatenate relation-extraction shards in numeric order"
    )
    parser.add_argument("--run_dir", required=True, help="Step 3 output directory containing run_config.json and shards/")
    parser.add_argument("--output_dir", default="", help="Default: <run_dir>/merged")
    parser.add_argument("--dataset_id", default="", help="Optional strict override; must match run_config")
    parser.add_argument("--num_shards", type=int, default=0, help="Optional strict override; must match run_config")
    parser.add_argument("--relations_output", default="")
    parser.add_argument("--raw_audit_output", default="")
    parser.add_argument("--summary_output", default="")
    parser.add_argument("--rtpt_initials", default="AH")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    args = parser.parse_args()

    if args.num_shards < 0:
        raise ValueError("--num_shards must be >= 0")
    if args.resume and args.force:
        raise ValueError("--resume and --force cannot be used together")

    run_dir = Path(args.run_dir).resolve()
    run_config_path = run_dir / "run_config.json"
    shard_root = run_dir / "shards"
    if not run_config_path.is_file():
        raise FileNotFoundError(run_config_path)
    if not shard_root.is_dir():
        raise NotADirectoryError(shard_root)

    run_config = load_json_object(run_config_path)
    signature = run_config.get("signature", {})
    dataset_id = str(signature.get("dataset_id", "")).strip()
    num_shards = int(signature.get("num_shards", 0))
    if not dataset_id or num_shards < 1:
        raise RuntimeError("run_config signature is missing dataset_id or a positive num_shards")
    if args.dataset_id and args.dataset_id != dataset_id:
        raise RuntimeError(f"--dataset_id={args.dataset_id!r} does not match run_config={dataset_id!r}")
    if args.num_shards and args.num_shards != num_shards:
        raise RuntimeError(f"--num_shards={args.num_shards} does not match run_config={num_shards}")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "merged"
    relation_output = Path(args.relations_output).resolve() if args.relations_output else output_dir / f"{dataset_id}_relations.jsonl"
    audit_output = Path(args.raw_audit_output).resolve() if args.raw_audit_output else output_dir / f"{dataset_id}_relations.raw_audit.jsonl"
    summary_output = Path(args.summary_output).resolve() if args.summary_output else output_dir / f"{dataset_id}_relation_merge.summary.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".merge.lock"
    lock_handle = lock_path.open("a+")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"Another merger is already using: {output_dir}") from exc

    started_at = utc_now()
    perf_started = time.perf_counter()
    validation = validate_shards(
        run_config=run_config,
        run_config_path=run_config_path,
        shard_root=shard_root,
        dataset_id=dataset_id,
        num_shards=num_shards,
    )

    relation_sources = [Path(record["relations_path"]) for record in validation["shards"]]
    audit_sources = [Path(record["raw_audit_path"]) for record in validation["shards"]]

    merge_is_valid = completed_merge_is_valid(
        relation_sources=relation_sources,
        audit_sources=audit_sources,
        relation_output=relation_output,
        audit_output=audit_output,
        summary_output=summary_output,
        run_config_path=run_config_path,
        dataset_id=dataset_id,
        num_shards=num_shards,
    )

    if args.validate_only:
        if not merge_is_valid:
            raise SystemExit(
                "VALIDATION FAILED: merged outputs or summary do not match the current numeric shard concatenation"
            )
        print("VALIDATION PASSED: merged outputs and summary match numeric shard concatenation")
        return

    if args.resume and merge_is_valid:
        print(f"SKIP: valid byte-preserving merged outputs already exist in {output_dir}")
        return

    existing_outputs = [path for path in (relation_output, audit_output, summary_output) if path.exists()]
    if existing_outputs and not args.force and not args.resume:
        raise FileExistsError(
            "Merged outputs already exist. Use --resume to validate/skip or --force to replace:\n"
            + "\n".join(str(path) for path in existing_outputs)
        )

    for path in (relation_output, audit_output, summary_output):
        path.with_name(path.name + ".tmp").unlink(missing_ok=True)
        if args.force:
            path.unlink(missing_ok=True)

    tracker = RTPT(
        name_initials=args.rtpt_initials,
        experiment_name=f"REL_MERGE_{dataset_id}",
        max_iterations=max(1, num_shards),
    )
    tracker.start()

    relation_tmp = relation_output.with_name(relation_output.name + ".tmp")
    audit_tmp = audit_output.with_name(audit_output.name + ".tmp")
    relation_tmp.parent.mkdir(parents=True, exist_ok=True)
    audit_tmp.parent.mkdir(parents=True, exist_ok=True)

    with relation_tmp.open("wb") as relation_handle, audit_tmp.open("wb") as audit_handle:
        for position, (relation_source, audit_source) in enumerate(zip(relation_sources, audit_sources), start=1):
            with relation_source.open("rb") as input_handle:
                for chunk in iter(lambda: input_handle.read(1024 * 1024), b""):
                    relation_handle.write(chunk)
            with audit_source.open("rb") as input_handle:
                for chunk in iter(lambda: input_handle.read(1024 * 1024), b""):
                    audit_handle.write(chunk)
            tracker.step(subtitle=f"shard {position - 1} merged {position}/{num_shards}")

        relation_handle.flush()
        os.fsync(relation_handle.fileno())
        audit_handle.flush()
        os.fsync(audit_handle.fileno())

    os.replace(relation_tmp, relation_output)
    os.replace(audit_tmp, audit_output)

    expected_relation_hash = sha256_bytes_from_files(relation_sources)
    expected_audit_hash = sha256_bytes_from_files(audit_sources)
    relation_hash = sha256_file(relation_output)
    audit_hash = sha256_file(audit_output)
    relation_bytes = relation_output.stat().st_size
    audit_bytes = audit_output.stat().st_size
    expected_relation_bytes = sum(path.stat().st_size for path in relation_sources)
    expected_audit_bytes = sum(path.stat().st_size for path in audit_sources)

    if relation_hash != expected_relation_hash or relation_bytes != expected_relation_bytes:
        raise RuntimeError("Merged relation output is not the exact numeric byte concatenation")
    if audit_hash != expected_audit_hash or audit_bytes != expected_audit_bytes:
        raise RuntimeError("Merged raw-audit output is not the exact numeric byte concatenation")

    completed_at = utc_now()
    elapsed_seconds = round(time.perf_counter() - perf_started, 3)
    summary = {
        "stage": "04_merge_relation_extraction_shards",
        "status": "complete",
        "dataset_id": dataset_id,
        "started_at": started_at,
        "completed_at": completed_at,
        "timing": {
            "started_at": started_at,
            "completed_at": completed_at,
            "elapsed_seconds": elapsed_seconds,
            "processed_shards": num_shards,
            "expected_shards": num_shards,
        },
        "inputs": validation,
        "outputs": {
            "relations_jsonl": str(relation_output),
            "raw_audit_jsonl": str(audit_output),
            "summary_json": str(summary_output),
        },
        "output_hashes": {
            "relations_sha256": relation_hash,
            "raw_audit_sha256": audit_hash,
        },
        "output_bytes": {
            "relations_bytes": relation_bytes,
            "raw_audit_bytes": audit_bytes,
        },
        "counts": {
            "num_shards": num_shards,
            "relation_rows": validation["total_relation_rows"],
            "raw_audit_rows": validation["total_raw_audit_rows"],
            "unique_relation_ids": validation["unique_relation_ids"],
            "active_manifest_rows": validation["active_manifest_rows"],
            "llm_calls": validation["total_llm_calls"],
            "missing_hsg_rows": validation["total_missing_hsg_rows"],
        },
        "merge_contract": {
            "numeric_shard_order": list(range(num_shards)),
            "byte_preserving": True,
            "inserted_separator_bytes": 0,
            "json_rewritten": False,
            "records_sorted": False,
            "records_deduplicated": False,
            "fields_modified": False,
        },
        "config": {
            "rtpt_initials": args.rtpt_initials,
            "resume": bool(args.resume),
            "force": bool(args.force),
        },
    }
    atomic_write_json(summary_output, summary)

    print("=" * 100)
    print("RELATION-EXTRACTION SHARD MERGE COMPLETE")
    print("=" * 100)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
