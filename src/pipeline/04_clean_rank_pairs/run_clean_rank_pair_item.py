#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object in {path}")
            rows.append(value)
    return rows


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def load_validator(path: Path):
    spec = importlib.util.spec_from_file_location("stage04_validator", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_manifest_row(
    manifest_path: Path,
    relation_id: str | None,
    relation_index: int | None,
) -> dict[str, Any]:
    rows = read_jsonl(manifest_path)
    if relation_id is not None:
        matches = [row for row in rows if str(row.get("relation_id")) == relation_id]
        if len(matches) != 1:
            raise KeyError(
                f"Expected one manifest row for {relation_id!r}; found {len(matches)}"
            )
        return matches[0]
    if relation_index is None or relation_index < 0 or relation_index >= len(rows):
        raise IndexError(f"Invalid relation index: {relation_index}")
    return rows[relation_index]


def build_fingerprint_payload(
    manifest_row: dict[str, Any],
    core_path: Path,
    worker_path: Path,
    validator_path: Path,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stage": "04_clean_rank_pairs",
        "relation_id": manifest_row["relation_id"],
        "manifest_row_fingerprint": manifest_row["manifest_row_fingerprint"],
        "stage03_input_sha256": manifest_row["stage03_input_sha256"],
        "implementation": {
            "core_sha256": sha256_file(core_path),
            "worker_sha256": sha256_file(worker_path),
            "validator_sha256": sha256_file(validator_path),
        },
        "parameters": parameters,
    }


def move_existing(path: Path, holding_root: Path, label: str) -> Path:
    holding_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = holding_root / f"{path.name}.{label}.{timestamp}.{os.getpid()}"
    counter = 0
    while destination.exists():
        counter += 1
        destination = holding_root / (
            f"{path.name}.{label}.{timestamp}.{os.getpid()}.{counter}"
        )
    path.replace(destination)
    return destination


def write_result(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--relation-id")
    selector.add_argument("--relation-index", type=int)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--core", required=True)
    parser.add_argument("--validator", required=True)
    parser.add_argument("--cluster-iou", type=float, default=0.72)
    parser.add_argument("--cluster-containment", type=float, default=0.88)
    parser.add_argument("--cluster-center", type=float, default=0.025)
    parser.add_argument("--cluster-area-ratio", type=float, default=0.62)
    parser.add_argument("--cross-role-duplicate-iou", type=float, default=0.85)
    parser.add_argument("--cross-role-duplicate-containment", type=float, default=0.94)
    parser.add_argument("--cross-role-duplicate-area-ratio", type=float, default=0.75)
    parser.add_argument("--cross-role-duplicate-center", type=float, default=0.015)
    parser.add_argument("--top-pairs", type=int, default=20)
    parser.add_argument("--render-pair-limit", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--result-json")
    args = parser.parse_args()

    started = time.time()
    started_utc = datetime.now(timezone.utc)
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    relations_root = (output_root / "relations").resolve()
    core_path = Path(args.core).resolve()
    validator_path = Path(args.validator).resolve()
    worker_path = Path(__file__).resolve()
    result_path = Path(args.result_json).resolve() if args.result_json else None

    validator = load_validator(validator_path)
    manifest_row = find_manifest_row(
        manifest_path,
        args.relation_id,
        args.relation_index,
    )
    relation_id = validator.validate_relation_id(manifest_row.get("relation_id"))
    relation_output = (relations_root / relation_id).resolve()
    if not validator.is_within(relation_output, relations_root):
        raise RuntimeError("Relation output escapes Stage04 relations root")

    parameters = {
        "cluster_iou": args.cluster_iou,
        "cluster_containment": args.cluster_containment,
        "cluster_center": args.cluster_center,
        "cluster_area_ratio": args.cluster_area_ratio,
        "cross_role_duplicate_iou": args.cross_role_duplicate_iou,
        "cross_role_duplicate_containment": args.cross_role_duplicate_containment,
        "cross_role_duplicate_area_ratio": args.cross_role_duplicate_area_ratio,
        "cross_role_duplicate_center": args.cross_role_duplicate_center,
        "top_pairs": args.top_pairs,
        "render_pair_limit": args.render_pair_limit,
    }
    fingerprint_payload = build_fingerprint_payload(
        manifest_row,
        core_path,
        worker_path,
        validator_path,
        parameters,
    )
    fingerprint = canonical_sha256(fingerprint_payload)

    base_result = {
        "schema_version": 1,
        "stage": "04_clean_rank_pair_item",
        "relation_id": relation_id,
        "configuration_fingerprint": fingerprint,
        "started_at_utc": started_utc.isoformat(),
    }

    if relation_output.exists() and not args.force:
        resume_report = validator.validate_relation_output(
            manifest_row,
            relation_output,
            core_path,
            expected_fingerprint=fingerprint,
        )
        if resume_report["status"] == "passed":
            payload = {
                **base_result,
                "status": "complete",
                "action": "skip_valid",
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "wall_clock_seconds": round(time.time() - started, 6),
                "validation": resume_report,
            }
            write_result(result_path, payload)
            print(
                f"[RTPT] Stage04 item relation={relation_id} "
                "action=skip_valid status=complete",
                flush=True,
            )
            return

    if relation_output.exists():
        stale_root = output_root / "_stale"
        moved = move_existing(relation_output, stale_root, "stale")
        print(f"Moved stale output to {moved}", flush=True)

    relations_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        str(core_path),
        "--existing_recovery_root",
        str(Path(str(manifest_row["stage03_relation_root"])).resolve()),
        "--output_root",
        str(relation_output),
        "--cluster_iou",
        str(args.cluster_iou),
        "--cluster_containment",
        str(args.cluster_containment),
        "--cluster_center",
        str(args.cluster_center),
        "--cluster_area_ratio",
        str(args.cluster_area_ratio),
        "--cross_role_duplicate_iou",
        str(args.cross_role_duplicate_iou),
        "--cross_role_duplicate_containment",
        str(args.cross_role_duplicate_containment),
        "--cross_role_duplicate_area_ratio",
        str(args.cross_role_duplicate_area_ratio),
        "--cross_role_duplicate_center",
        str(args.cross_role_duplicate_center),
        "--top_pairs",
        str(args.top_pairs),
        "--render_pair_limit",
        str(args.render_pair_limit),
    ]

    print(
        f"[RTPT] Stage04 item relation={relation_id} action=generate status=running",
        flush=True,
    )
    core_started = time.time()
    process = subprocess.run(command, check=False)
    core_seconds = time.time() - core_started

    if process.returncode != 0:
        failed_path = None
        if relation_output.exists():
            failed_path = move_existing(
                relation_output,
                output_root / "_failed",
                "failed",
            )
        payload = {
            **base_result,
            "status": "failed",
            "action": "generate",
            "core_return_code": process.returncode,
            "failed_output": str(failed_path) if failed_path else None,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": round(time.time() - started, 6),
        }
        write_result(result_path, payload)
        raise SystemExit(process.returncode)

    cleaned_summary = read_json(relation_output / "cleaned_pair_summary.json")
    relation_summary = {
        "schema_version": 1,
        "stage": "04_clean_rank_pairs",
        "status": "complete",
        "action": "generated",
        "relation_id": relation_id,
        "pipeline_item_id": relation_id,
        "stage03_relation_root": manifest_row["stage03_relation_root"],
        "stage03_input_sha256": manifest_row["stage03_input_sha256"],
        "parameters": parameters,
        "configuration_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "provenance": {
            "manifest": str(manifest_path),
            "manifest_sha256": sha256_file(manifest_path),
            "manifest_row_fingerprint": manifest_row["manifest_row_fingerprint"],
            "core_path": str(core_path),
            "core_sha256": sha256_file(core_path),
            "worker_path": str(worker_path),
            "worker_sha256": sha256_file(worker_path),
            "validator_path": str(validator_path),
            "validator_sha256": sha256_file(validator_path),
        },
        "timing": {
            "started_at_utc": started_utc.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": round(time.time() - started, 6),
            "core_wall_clock_seconds": round(core_seconds, 6),
        },
        "core_return_code": process.returncode,
        "counts": cleaned_summary.get("counts", {}),
        "core_output_inventory": validator.core_output_inventory(relation_output),
    }
    relation_summary_path = relation_output / validator.RELATION_SUMMARY_NAME
    relation_summary_path.write_text(
        json.dumps(
            relation_summary,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    validation_report = validator.validate_relation_output(
        manifest_row,
        relation_output,
        core_path,
        expected_fingerprint=fingerprint,
    )
    if validation_report["status"] != "passed":
        failed_path = move_existing(
            relation_output,
            output_root / "_failed",
            "invalid",
        )
        payload = {
            **base_result,
            "status": "failed",
            "action": "generate",
            "core_return_code": process.returncode,
            "failed_output": str(failed_path),
            "validation": validation_report,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": round(time.time() - started, 6),
        }
        write_result(result_path, payload)
        print(json.dumps(validation_report, indent=2, ensure_ascii=False))
        raise SystemExit(3)

    payload = {
        **base_result,
        "status": "complete",
        "action": "generated",
        "core_return_code": process.returncode,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "validation": validation_report,
    }
    write_result(result_path, payload)
    print(
        f"[RTPT] Stage04 item relation={relation_id} "
        f"action=generated status=complete "
        f"elapsed={payload['wall_clock_seconds']:.3f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
