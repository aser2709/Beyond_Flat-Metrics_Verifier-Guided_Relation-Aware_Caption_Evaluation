#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REQUIRED_OUTPUTS = (
    "recovery_summary.json",
    "retained_subject_candidates.jsonl",
    "retained_object_candidates.jsonl",
    "all_augmented_pair_metrics.csv",
    "glip_independent_evidence.jsonl",
    "candidate_admission_audit.csv",
)
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def csv_data_rows(path: Path) -> int:
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def validate_relation_id(value: str) -> str:
    value = str(value).strip()
    if not RELATION_ID_PATTERN.fullmatch(value):
        raise ValueError(f"Unsafe relation ID: {value!r}")
    return value


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def load_generator(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("stage03_generator_locked", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parameter_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "top_per_box": args.top_per_box,
        "fallback_per_box": args.fallback_per_box,
        "max_candidates_per_role": args.max_candidates_per_role,
        "min_glip_score": args.min_glip_score,
        "min_mask_inside_box": args.min_mask_inside_box,
        "min_mask_bbox_iou": args.min_mask_bbox_iou,
        "min_box_fill": args.min_box_fill,
        "min_role_margin": args.min_role_margin,
        "empty_role_fallback_candidates": args.empty_role_fallback_candidates,
        "cross_role_candidate_iou": args.cross_role_candidate_iou,
        "cross_role_candidate_containment": args.cross_role_candidate_containment,
        "cross_role_candidate_area_ratio": args.cross_role_candidate_area_ratio,
        "cross_role_candidate_center": args.cross_role_candidate_center,
    }


def valid_relation_output(
    item_root: Path,
    relation_id: str,
    expected_fingerprint: str,
) -> tuple[bool, str]:
    for name in REQUIRED_OUTPUTS:
        if not (item_root / name).is_file():
            return False, f"missing {name}"
    try:
        summary = json.loads((item_root / "recovery_summary.json").read_text(encoding="utf-8"))
        if str(summary.get("pipeline_item_id", "")) != relation_id:
            return False, "summary item mismatch"
        if summary.get("configuration_fingerprint") != expected_fingerprint:
            return False, "configuration fingerprint mismatch"
        counts = summary.get("counts", {})
        terminal_status = (
            summary.get("relation_result_status")
            == NO_VALID_DISTINCT_PAIR_STATUS
        )
        subject_count = int(counts.get("raw_subject_candidates", 0))
        object_count = int(counts.get("raw_object_candidates", 0))
        pair_count = int(counts.get("raw_subject_x_object_pairs", 0))
        if terminal_status:
            if summary.get("duplicate_pair_fabricated") is not False:
                return False, "terminal output does not prove no fabricated pair"
            if subject_count != 0 or object_count != 0 or pair_count != 0:
                return False, "terminal output has nonzero candidate counts"
        elif min(subject_count, object_count, pair_count) <= 0:
            return False, "empty candidate output"
        if len(read_jsonl(item_root / "retained_subject_candidates.jsonl")) != subject_count:
            return False, "subject count mismatch"
        if len(read_jsonl(item_root / "retained_object_candidates.jsonl")) != object_count:
            return False, "object count mismatch"
        if csv_data_rows(item_root / "all_augmented_pair_metrics.csv") != pair_count:
            return False, "pair CSV row count mismatch"
        timing = summary.get("timing", {})
        if not timing.get("started_at_utc") or not timing.get("finished_at_utc"):
            return False, "missing generator timing"
    except Exception as exc:
        return False, f"validation error: {exc}"
    return True, "valid"


def format_seconds(value: float | None) -> str:
    if value is None:
        return "unknown"
    seconds = max(0, int(round(value)))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"


def run_live(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("COMMAND:", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--top-per-box", type=int, default=6)
    parser.add_argument("--fallback-per-box", type=int, default=3)
    parser.add_argument("--max-candidates-per-role", type=int, default=12)
    parser.add_argument("--min-glip-score", type=float, default=0.0)
    parser.add_argument("--min-mask-inside-box", type=float, default=0.35)
    parser.add_argument("--min-mask-bbox-iou", type=float, default=0.12)
    parser.add_argument("--min-box-fill", type=float, default=0.08)
    parser.add_argument("--min-role-margin", type=float, default=0.02)
    parser.add_argument("--empty-role-fallback-candidates", type=int, default=12)
    parser.add_argument("--cross-role-candidate-iou", type=float, default=0.85)
    parser.add_argument("--cross-role-candidate-containment", type=float, default=0.94)
    parser.add_argument("--cross-role-candidate-area-ratio", type=float, default=0.75)
    parser.add_argument("--cross-role-candidate-center", type=float, default=0.015)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard configuration")

    started = time.time()
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    generator_path = Path(args.generator).resolve()
    repo_root = Path(args.repo_root).resolve()
    for path in (manifest_path, generator_path, repo_root):
        if not path.exists():
            raise FileNotFoundError(path)

    all_rows = read_jsonl(manifest_path)
    shard_rows = [
        row for index, row in enumerate(all_rows)
        if index % args.num_shards == args.shard_id
    ]
    generator = load_generator(generator_path)
    parameters = parameter_payload(args)

    print("=" * 80)
    print("CANDIDATE-MASK SHARD")
    print("Manifest:", manifest_path)
    print("All relations:", len(all_rows))
    print("Shard:", f"{args.shard_id}/{args.num_shards}")
    print("Shard relations:", len(shard_rows))
    print("Output root:", output_root)
    print("Preview:", args.preview)
    print("=" * 80)

    results: list[dict[str, Any]] = []
    completed = 0
    for local_index, row in enumerate(shard_rows, start=1):
        relation_id = validate_relation_id(
            row.get("pipeline_item_id") or row.get("relation_id") or ""
        )
        item_root = (output_root / "relations" / relation_id).resolve()
        if not is_within(item_root, output_root / "relations"):
            raise RuntimeError(f"Unsafe item output path: {item_root}")
        expected_fingerprint, _ = generator.configuration_fingerprint_for_parameters(
            manifest_path, relation_id, parameters
        )
        valid, reason = valid_relation_output(item_root, relation_id, expected_fingerprint)
        action = "skip_valid" if valid and not args.force else "generate"

        command = [
            sys.executable, str(generator_path),
            "--manifest", str(manifest_path),
            "--item_id", relation_id,
            "--output_root", str(item_root),
            "--repo_root", str(repo_root),
            "--top_per_box", str(args.top_per_box),
            "--fallback_per_box", str(args.fallback_per_box),
            "--max_candidates_per_role", str(args.max_candidates_per_role),
            "--min_glip_score", str(args.min_glip_score),
            "--min_mask_inside_box", str(args.min_mask_inside_box),
            "--min_mask_bbox_iou", str(args.min_mask_bbox_iou),
            "--min_box_fill", str(args.min_box_fill),
            "--min_role_margin", str(args.min_role_margin),
            "--empty_role_fallback_candidates", str(args.empty_role_fallback_candidates),
            "--cross_role_candidate_iou", str(args.cross_role_candidate_iou),
            "--cross_role_candidate_containment", str(args.cross_role_candidate_containment),
            "--cross_role_candidate_area_ratio", str(args.cross_role_candidate_area_ratio),
            "--cross_role_candidate_center", str(args.cross_role_candidate_center),
        ]
        if args.force or (item_root.exists() and action != "skip_valid"):
            command.append("--force")

        elapsed = time.time() - started
        average = elapsed / completed if completed else None
        remaining = average * (len(shard_rows) - local_index + 1) if average else None
        print(
            f"[RTPT] candidate masks {local_index}/{len(shard_rows)} "
            f"relation={relation_id} action={action} reason={reason} "
            f"elapsed={format_seconds(elapsed)} remaining={format_seconds(remaining)}",
            flush=True,
        )

        item_started = time.time()
        if args.preview:
            print("PREVIEW:", " ".join(command), flush=True)
            status, exit_code = "preview", 0
        elif action == "skip_valid":
            print(f"SKIP VALID: {item_root}", flush=True)
            status, exit_code = "skipped_valid", 0
        else:
            env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "STAGE03_OUTPUT_ROOT": str(output_root),
            }
            exit_code = run_live(
                command,
                output_root / "logs" / f"{relation_id}.log",
                env,
            )
            status = "failed" if exit_code else "passed"
            if exit_code == 0:
                now_valid, validation_reason = valid_relation_output(
                    item_root, relation_id, expected_fingerprint
                )
                if not now_valid:
                    raise RuntimeError(
                        f"Generated relation {relation_id} failed validation: {validation_reason}"
                    )
        if exit_code != 0:
            raise RuntimeError(
                f"Candidate-mask generator failed for {relation_id} with exit code {exit_code}"
            )
        completed += 1
        results.append({
            "relation_id": relation_id,
            "status": status,
            "action": action,
            "output_root": str(item_root),
            "expected_configuration_fingerprint": expected_fingerprint,
            "wall_clock_seconds": round(time.time() - item_started, 6),
        })

    # Direct preview is strictly read-only: no output directories or summaries.
    if args.preview:
        print(
            f"[RTPT] candidate masks {completed}/{len(shard_rows)} "
            f"elapsed={format_seconds(time.time() - started)} remaining=00h 00m 00s"
        )
        print("PREVIEW_COMPLETE=true")
        return

    shard_summary = {
        "schema_version": 2,
        "stage": "03_candidate_masks_shard",
        "status": "complete",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "generator": str(generator_path),
        "generator_sha256": sha256_file(generator_path),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "parameters": parameters,
        "counts": {
            "all_relation_rows": len(all_rows),
            "shard_relation_rows": len(shard_rows),
            "processed_relation_rows": completed,
        },
        "timing": {
            "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": round(time.time() - started, 6),
        },
        "results": results,
    }
    summary_path = (
        output_root / "shard_summaries"
        / f"shard_{args.shard_id:03d}_of_{args.num_shards:03d}.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(shard_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[RTPT] candidate masks {completed}/{len(shard_rows)} "
        f"elapsed={format_seconds(time.time() - started)} remaining=00h 00m 00s"
    )
    print("Shard summary:", summary_path)


if __name__ == "__main__":
    main()
