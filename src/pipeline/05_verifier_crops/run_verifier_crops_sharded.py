#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def run_worker(
    worker: pathlib.Path,
    shard_input: pathlib.Path,
    shard_output: pathlib.Path,
    renderer: pathlib.Path,
    builder: pathlib.Path,
    shard_id: str,
    shard_summary: pathlib.Path,
    console_log: pathlib.Path,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-u",
        str(worker),
        "--input-jsonl",
        str(shard_input),
        "--output-root",
        str(shard_output),
        "--renderer",
        str(renderer),
        "--builder",
        str(builder),
        "--shard-id",
        shard_id,
        "--summary-json",
        str(shard_summary),
    ]
    with console_log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
    payload = {"status": "failed", "errors": ["worker summary missing"]}
    if shard_summary.is_file():
        payload = json.loads(shard_summary.read_text(encoding="utf-8"))
    payload["worker_return_code"] = process.returncode
    payload["worker_command"] = command
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--renderer", required=True)
    parser.add_argument("--builder", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--parallel-shards", type=int, required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    manifest = pathlib.Path(args.manifest).resolve()
    work_root = pathlib.Path(args.work_root).resolve()
    renderer = pathlib.Path(args.renderer).resolve()
    builder = pathlib.Path(args.builder).resolve()
    worker = pathlib.Path(args.worker).resolve()
    summary_json = pathlib.Path(args.summary_json).resolve()

    for path in (manifest, renderer, builder, worker):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.num_shards < 1 or args.parallel_shards < 1:
        raise ValueError("Shard counts must be >= 1.")
    if work_root.exists():
        raise FileExistsError(f"Work root already exists: {work_root}")

    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Manifest is empty.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = str(row.get("_stage05_image_group_key") or row.get("image_path") or "")
        if not key:
            raise ValueError("Manifest row is missing image-group key.")
        groups[key].append(row)

    active_shards = min(args.num_shards, len(groups))
    bins: list[list[dict[str, Any]]] = [[] for _ in range(active_shards)]
    bin_sizes = [0 for _ in range(active_shards)]
    for key, group_rows in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        target = min(range(active_shards), key=lambda index: (bin_sizes[index], index))
        bins[target].extend(group_rows)
        bin_sizes[target] += len(group_rows)

    shard_specs: list[dict[str, Any]] = []
    work_root.mkdir(parents=True)
    for shard_index, shard_rows in enumerate(bins):
        shard_id = f"{shard_index:03d}"
        shard_root = work_root / "shards" / f"shard_{shard_id}"
        shard_root.mkdir(parents=True)
        shard_input = shard_root / "input.jsonl"
        shard_input.write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in shard_rows),
            encoding="utf-8",
        )
        shard_specs.append(
            {
                "shard_id": shard_id,
                "logical_rows": len(shard_rows),
                "input_jsonl": str(shard_input),
                "output_root": str(shard_root / "render_output"),
                "summary_json": str(shard_root / "shard_execution.json"),
                "console_log": str(shard_root / "worker_console.log"),
            }
        )

    start = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.parallel_shards, active_shards)) as executor:
        future_map = {}
        for spec in shard_specs:
            future = executor.submit(
                run_worker,
                worker,
                pathlib.Path(spec["input_jsonl"]),
                pathlib.Path(spec["output_root"]),
                renderer,
                builder,
                spec["shard_id"],
                pathlib.Path(spec["summary_json"]),
                pathlib.Path(spec["console_log"]),
            )
            future_map[future] = spec

        completed = 0
        for future in concurrent.futures.as_completed(future_map):
            spec = future_map[future]
            payload = future.result()
            payload["shard_id"] = spec["shard_id"]
            results.append(payload)
            completed += 1
            elapsed = max(time.monotonic() - start, 1e-9)
            rate = completed / elapsed
            eta = (active_shards - completed) / rate if rate > 0 else 0.0
            print(
                f"[RTPT] Stage05 launcher | shard {completed}/{active_shards} complete | "
                f"id={spec['shard_id']} | status={payload.get('status')} | "
                f"elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                flush=True,
            )

    results.sort(key=lambda row: str(row.get("shard_id")))
    failed = [
        row for row in results
        if row.get("status") != "passed" or int(row.get("worker_return_code", 1)) != 0
    ]
    elapsed = max(time.monotonic() - start, 1e-9)
    summary = {
        "status": "passed" if not failed else "failed",
        "logical_rows": len(rows),
        "image_groups": len(groups),
        "configured_shards": args.num_shards,
        "active_shards": active_shards,
        "parallel_shards": min(args.parallel_shards, active_shards),
        "successful_shards": active_shards - len(failed),
        "failed_shards": len(failed),
        "wall_clock_seconds": elapsed,
        "shards": shard_specs,
        "results": results,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 88)
    print(f"STAGE05_LAUNCHER_STATUS={summary['status']}")
    print(f"LOGICAL_ROWS={len(rows)}")
    print(f"IMAGE_GROUPS={len(groups)}")
    print(f"ACTIVE_SHARDS={active_shards}")
    print(f"SUCCESSFUL_SHARDS={summary['successful_shards']}")
    print(f"FAILED_SHARDS={summary['failed_shards']}")
    print(f"WALL_CLOCK_SECONDS={elapsed:.9f}")
    print(f"SUMMARY_JSON={summary_json}")
    print("=" * 88)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
