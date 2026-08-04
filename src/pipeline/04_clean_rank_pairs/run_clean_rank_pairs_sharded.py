#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PRINT_LOCK = threading.Lock()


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
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def stream_process(command: list[str], log_path: Path, prefix: str) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    with log_path.open("w", encoding="utf-8") as log:
        for line in process.stdout:
            log.write(line)
            log.flush()
            with PRINT_LOCK:
                print(f"[{prefix}] {line}", end="", flush=True)
    return process.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--core", required=True)
    parser.add_argument("--validator", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--parallel-shards", type=int, required=True)
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--summary-json", required=True)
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
    args = parser.parse_args()

    started = time.time()
    started_utc = datetime.now(timezone.utc)
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    worker_path = Path(args.worker).resolve()
    core_path = Path(args.core).resolve()
    validator_path = Path(args.validator).resolve()
    logs_dir = Path(args.logs_dir).resolve()
    summary_path = Path(args.summary_json).resolve()
    rows = read_jsonl(manifest_path)
    if not rows:
        raise RuntimeError("Manifest is empty")

    num_shards = max(1, min(args.num_shards, len(rows)))
    parallel_shards = max(1, min(args.parallel_shards, num_shards))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    for row in rows:
        index = int(row.get("relation_index", 0))
        shards[index % num_shards].append(row)

    common = [
        "--manifest", str(manifest_path),
        "--output-root", str(output_root),
        "--core", str(core_path),
        "--validator", str(validator_path),
        "--cluster-iou", str(args.cluster_iou),
        "--cluster-containment", str(args.cluster_containment),
        "--cluster-center", str(args.cluster_center),
        "--cluster-area-ratio", str(args.cluster_area_ratio),
        "--cross-role-duplicate-iou", str(args.cross_role_duplicate_iou),
        "--cross-role-duplicate-containment", str(args.cross_role_duplicate_containment),
        "--cross-role-duplicate-area-ratio", str(args.cross_role_duplicate_area_ratio),
        "--cross-role-duplicate-center", str(args.cross_role_duplicate_center),
        "--top-pairs", str(args.top_pairs),
        "--render-pair-limit", str(args.render_pair_limit),
    ]
    if args.force:
        common.append("--force")

    result_root = output_root / "_launcher_results"
    result_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    def run_shard(shard_index: int, shard_rows: list[dict[str, Any]]) -> dict[str, Any]:
        shard_started = time.time()
        relation_results: list[dict[str, Any]] = []
        for local_index, row in enumerate(shard_rows, start=1):
            relation_id = str(row["relation_id"])
            result_json = (
                result_root / f"shard_{shard_index:03d}" / f"{relation_id}.json"
            )
            log_path = (
                logs_dir / f"shard_{shard_index:03d}" / f"{relation_id}.log"
            )
            command = [
                sys.executable,
                "-u",
                str(worker_path),
                *common,
                "--relation-id",
                relation_id,
                "--result-json",
                str(result_json),
            ]
            with PRINT_LOCK:
                elapsed = time.time() - shard_started
                average = (
                    elapsed / max(1, local_index - 1)
                    if local_index > 1
                    else 0.0
                )
                remaining = average * (len(shard_rows) - local_index + 1)
                print(
                    f"[RTPT] Stage04 shard {shard_index + 1}/{num_shards} "
                    f"item {local_index}/{len(shard_rows)} "
                    f"relation={relation_id} remaining={remaining:.2f}s",
                    flush=True,
                )
            return_code = stream_process(
                command,
                log_path,
                f"shard{shard_index:03d}:{relation_id}",
            )
            result = read_json(result_json)
            result.update({
                "relation_id": relation_id,
                "return_code": return_code,
                "log_path": str(log_path),
                "result_json": str(result_json),
            })
            relation_results.append(result)

        shard_errors = [
            result
            for result in relation_results
            if int(result.get("return_code", 1)) != 0
            or result.get("status") != "complete"
        ]
        shard_summary = {
            "schema_version": 1,
            "stage": "04_clean_rank_pairs_shard",
            "shard_index": shard_index,
            "num_shards": num_shards,
            "status": "passed" if not shard_errors else "failed",
            "wall_clock_seconds": round(time.time() - shard_started, 6),
            "counts": {
                "relations": len(relation_results),
                "generated": sum(
                    r.get("action") == "generated" for r in relation_results
                ),
                "skipped": sum(
                    r.get("action") == "skip_valid" for r in relation_results
                ),
                "failed": len(shard_errors),
            },
            "relations": relation_results,
        }
        atomic_json(
            logs_dir / f"shard_{shard_index:03d}_summary.json",
            shard_summary,
        )
        return shard_summary

    shard_summaries: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=parallel_shards
    ) as executor:
        futures = {
            executor.submit(run_shard, shard_index, shard_rows): shard_index
            for shard_index, shard_rows in enumerate(shards)
        }
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            shard_summary = future.result()
            shard_summaries.append(shard_summary)
            completed += 1
            elapsed = time.time() - started
            average = elapsed / completed
            remaining = average * (num_shards - completed)
            print(
                f"[RTPT] Stage04 launcher shard {completed}/{num_shards} "
                f"status={shard_summary['status']} remaining={remaining:.2f}s",
                flush=True,
            )

    shard_summaries.sort(key=lambda value: int(value["shard_index"]))
    relation_results = [
        relation
        for shard in shard_summaries
        for relation in shard.get("relations", [])
    ]
    failed = [
        relation
        for relation in relation_results
        if int(relation.get("return_code", 1)) != 0
        or relation.get("status") != "complete"
    ]
    summary = {
        "schema_version": 1,
        "stage": "04_clean_rank_pairs_launcher",
        "status": "passed" if not failed else "failed",
        "started_at_utc": started_utc.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "manifest": str(manifest_path),
        "output_root": str(output_root),
        "num_shards": num_shards,
        "parallel_shards": parallel_shards,
        "counts": {
            "relations": len(relation_results),
            "generated": sum(
                r.get("action") == "generated" for r in relation_results
            ),
            "skipped": sum(
                r.get("action") == "skip_valid" for r in relation_results
            ),
            "failed": len(failed),
        },
        "shards": shard_summaries,
    }
    atomic_json(summary_path, summary)
    print(f"STAGE04_LAUNCHER_STATUS={summary['status']}")
    print(f"STAGE04_LAUNCHER_GENERATED={summary['counts']['generated']}")
    print(f"STAGE04_LAUNCHER_SKIPPED={summary['counts']['skipped']}")
    print(f"STAGE04_LAUNCHER_FAILED={summary['counts']['failed']}")
    print(f"STAGE04_LAUNCHER_SUMMARY={summary_path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
