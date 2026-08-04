#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import threading
import time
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


def monitor_progress(output_root: pathlib.Path, total: int, stop: threading.Event, shard_id: str) -> None:
    previous = -1
    started = time.monotonic()
    while not stop.is_set():
        crop_root = output_root / "locked_crops"
        current = sum(1 for path in crop_root.iterdir() if path.is_dir()) if crop_root.is_dir() else 0
        if current != previous:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = current / elapsed if current else 0.0
            remaining = max(total - current, 0)
            eta = remaining / rate if rate > 0 else None
            eta_text = f"{eta:.1f}s" if eta is not None else "unknown"
            print(
                f"[RTPT] Stage05 shard {shard_id} | canonical crops detected "
                f"{current}/{total} logical rows | elapsed={elapsed:.1f}s | eta={eta_text}",
                flush=True,
            )
            previous = current
        stop.wait(0.5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--renderer", required=True)
    parser.add_argument("--builder", required=True)
    parser.add_argument("--shard-id", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    input_jsonl = pathlib.Path(args.input_jsonl).resolve()
    output_root = pathlib.Path(args.output_root).resolve()
    renderer = pathlib.Path(args.renderer).resolve()
    builder = pathlib.Path(args.builder).resolve()
    summary_json = pathlib.Path(args.summary_json).resolve()

    for path in (input_jsonl, renderer, builder):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_root.exists():
        raise FileExistsError(f"Shard output already exists: {output_root}")

    rows = read_jsonl(input_jsonl)
    if not rows:
        raise ValueError("Shard input is empty.")

    command = [
        sys.executable,
        "-u",
        str(renderer),
        "--input_jsonl",
        str(input_jsonl),
        "--output_root",
        str(output_root),
        "--builder_script",
        str(builder),
        "--contact_sheet_limit",
        "0",
    ]

    console_log = summary_json.parent / "renderer_console.log"
    stop = threading.Event()
    monitor = threading.Thread(
        target=monitor_progress,
        args=(output_root, len(rows), stop, args.shard_id),
        daemon=True,
    )

    start_ns = time.time_ns()
    monitor.start()
    with console_log.open("w", encoding="utf-8") as handle:
        process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, text=True)
    stop.set()
    monitor.join(timeout=2.0)
    finish_ns = time.time_ns()
    elapsed = max((finish_ns - start_ns) / 1_000_000_000.0, 1e-9)

    core_summary_path = output_root / "crop_generation_summary.json"
    core_summary = {}
    if core_summary_path.is_file():
        core_summary = json.loads(core_summary_path.read_text(encoding="utf-8"))

    failures_path = output_root / "crop_generation_failures.jsonl"
    failure_rows = 0
    if failures_path.is_file() and failures_path.stat().st_size:
        failure_rows = sum(1 for line in failures_path.read_text(encoding="utf-8").splitlines() if line.strip())

    status = "passed"
    errors: list[str] = []
    if process.returncode != 0:
        status = "failed"
        errors.append(f"renderer return code={process.returncode}")
    if int(core_summary.get("selected_logical_rows", -1)) != len(rows):
        status = "failed"
        errors.append(
            f"core selected_logical_rows={core_summary.get('selected_logical_rows')} expected={len(rows)}"
        )
    if failure_rows != 0:
        status = "failed"
        errors.append(f"renderer failure rows={failure_rows}")

    payload = {
        "status": status,
        "shard_id": args.shard_id,
        "logical_rows": len(rows),
        "renderer_return_code": process.returncode,
        "wall_clock_seconds": elapsed,
        "command": command,
        "output_root": str(output_root),
        "core_summary": core_summary,
        "failure_rows": failure_rows,
        "errors": errors,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 88)
    print(f"STAGE05_SHARD_STATUS={status}")
    print(f"SHARD_ID={args.shard_id}")
    print(f"LOGICAL_ROWS={len(rows)}")
    print(f"RENDERER_RETURN_CODE={process.returncode}")
    print(f"WALL_CLOCK_SECONDS={elapsed:.9f}")
    print(f"SUMMARY_JSON={summary_json}")
    print("=" * 88)
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
