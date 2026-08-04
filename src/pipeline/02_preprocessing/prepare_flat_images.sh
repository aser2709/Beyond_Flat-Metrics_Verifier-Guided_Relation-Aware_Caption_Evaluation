#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"

CONFIG="${1:-$SCRIPT_DIR/config/config_openimages_relations_450_reference.env}"

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: configuration file not found: $CONFIG" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$CONFIG"

: "${IMG_MANIFEST:?IMG_MANIFEST must be defined by the configuration}"
: "${IMG_FLAT_DIR:?IMG_FLAT_DIR must be defined by the configuration}"

DATASET_ID="${DATASET:-unknown_dataset}"
RTPT_INITIALS="${RTPT_INITIALS:-AH}"
LIMIT_IMAGES="${LIMIT_IMAGES:-0}"

if [[ -n "${PREPARE_FLAT_SUMMARY_JSON:-}" ]]; then
    SUMMARY_JSON="$PREPARE_FLAT_SUMMARY_JSON"

elif [[ -n "${LOG_DIR:-}" ]]; then
    SUMMARY_JSON="$LOG_DIR/prepare_flat_images_summary.json"

elif [[ -n "${OUT_ROOT:-}" ]]; then
    SUMMARY_JSON="$OUT_ROOT/logs/prepare_flat_images_summary.json"

else
    SUMMARY_JSON="$(dirname "$IMG_FLAT_DIR")/logs/prepare_flat_images_summary.json"
fi

LOCK_FILE="${IMG_FLAT_DIR}.lock"

mkdir -p \
    "$(dirname "$IMG_FLAT_DIR")" \
    "$(dirname "$SUMMARY_JSON")" \
    "$(dirname "$LOCK_FILE")"

python - \
    "$CONFIG" \
    "$IMG_MANIFEST" \
    "$IMG_FLAT_DIR" \
    "$SUMMARY_JSON" \
    "$LOCK_FILE" \
    "$DATASET_ID" \
    "$RTPT_INITIALS" \
    "$LIMIT_IMAGES" <<'PY'
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rtpt.rtpt import RTPT


(
    config_value,
    manifest_value,
    flat_value,
    summary_value,
    lock_value,
    dataset_id,
    rtpt_initials,
    limit_images_value,
) = sys.argv[1:]


config_path = Path(config_value).expanduser().resolve()
manifest_path = Path(manifest_value).expanduser().resolve()
flat_dir = Path(flat_value).expanduser().resolve()
summary_path = Path(summary_value).expanduser().resolve()
lock_path = Path(lock_value).expanduser().resolve()
limit_images = int(limit_images_value)

if limit_images < 0:
    raise ValueError("LIMIT_IMAGES must be non-negative")


IMAGE_PATH_KEYS = (
    "image_path",
    "image",
    "path",
    "file_path",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                value,
                handle,
                ensure_ascii=False,
                indent=2,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(
            temporary_path,
            path,
        )

    except Exception:
        temporary_path.unlink(
            missing_ok=True,
        )
        raise


def remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(
            missing_ok=True,
        )

    elif path.exists():
        shutil.rmtree(path)


def extract_image_value(
    raw_line: str,
    line_number: int,
) -> tuple[str, str]:
    line = raw_line.strip()

    if line.startswith("{"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON at manifest line "
                f"{line_number}: {exc}"
            ) from exc

        if not isinstance(row, dict):
            raise ValueError(
                f"Manifest line {line_number} "
                "must contain a JSON object"
            )

        for key in IMAGE_PATH_KEYS:
            value = row.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip(), "jsonl"

        raise ValueError(
            f"Manifest line {line_number} has no "
            "recognized image-path field. Accepted "
            f"keys: {', '.join(IMAGE_PATH_KEYS)}"
        )

    return line, "text"


def read_manifest(
    path: Path,
) -> tuple[list[Path], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Image manifest not found: {path}"
        )

    paths_by_resolved_name: OrderedDict[str, Path] = (
        OrderedDict()
    )

    counts = {
        "nonempty_rows": 0,
        "text_rows": 0,
        "jsonl_rows": 0,
        "duplicate_exact_paths": 0,
    }

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, raw_line in enumerate(
            handle,
            start=1,
        ):
            if not raw_line.strip():
                continue

            counts["nonempty_rows"] += 1

            raw_path, row_type = extract_image_value(
                raw_line,
                line_number,
            )

            counts[f"{row_type}_rows"] += 1

            expanded_path = Path(
                os.path.expandvars(
                    os.path.expanduser(raw_path)
                )
            )

            if not expanded_path.is_absolute():
                expanded_path = (
                    path.parent / expanded_path
                )

            resolved_path = expanded_path.resolve(
                strict=False,
            )

            key = str(resolved_path)

            if key in paths_by_resolved_name:
                counts["duplicate_exact_paths"] += 1
                continue

            paths_by_resolved_name[key] = resolved_path

    image_paths = list(
        paths_by_resolved_name.values()
    )

    if not image_paths:
        raise RuntimeError(
            "Image manifest contains no image paths"
        )

    return image_paths, counts


started_at = utc_now()
start_clock = time.perf_counter()

summary: dict[str, Any] = {
    "schema_version": 1,
    "status": "running",
    "stage": "prepare_flat_images",
    "dataset": dataset_id,
    "config_path": str(config_path),
    "manifest_path": str(manifest_path),
    "flat_image_dir": str(flat_dir),
    "summary_path": str(summary_path),
    "lock_file": str(lock_path),
    "started_at_utc": started_at,
    "rtpt_initials": rtpt_initials,
}

build_dir: Path | None = None
backup_dir: Path | None = None
lock_handle = None


try:
    lock_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock_handle = lock_path.open(
        "a+",
        encoding="utf-8",
    )

    try:
        fcntl.flock(
            lock_handle.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

    except BlockingIOError as exc:
        raise RuntimeError(
            "Another flat-image preparation process "
            f"holds the lock: {lock_path}"
        ) from exc

    all_image_paths, manifest_counts = read_manifest(
        manifest_path
    )

    if limit_images > 0:
        image_paths = all_image_paths[:limit_images]
    else:
        image_paths = all_image_paths

    summary["manifest_sha256"] = sha256_file(
        manifest_path
    )
    summary["manifest"] = manifest_counts
    summary["unique_images"] = len(all_image_paths)
    summary["limit_images"] = limit_images
    summary["active_unique_images"] = len(image_paths)
    summary["active_manifest"] = {
        "unique_images": len(image_paths),
        "source": (
            "ordered_manifest_prefix"
            if limit_images > 0
            else "full_manifest"
        ),
    }

    missing_images = [
        str(path)
        for path in image_paths
        if not path.is_file()
    ]

    if missing_images:
        summary["missing_images_count"] = len(
            missing_images
        )
        summary["missing_images_preview"] = (
            missing_images[:50]
        )

        raise FileNotFoundError(
            "Manifest references "
            f"{len(missing_images)} missing images"
        )

    paths_by_basename: dict[str, list[str]] = (
        defaultdict(list)
    )

    for image_path in image_paths:
        paths_by_basename[image_path.name].append(
            str(image_path)
        )

    basename_collisions = {
        basename: paths
        for basename, paths
        in paths_by_basename.items()
        if len(paths) > 1
    }

    if basename_collisions:
        summary["duplicate_basename_count"] = len(
            basename_collisions
        )
        summary["duplicate_basenames_preview"] = dict(
            list(
                sorted(
                    basename_collisions.items()
                )
            )[:50]
        )

        raise RuntimeError(
            "Different images share "
            f"{len(basename_collisions)} basename(s); "
            "a flat directory would overwrite them"
        )

    if flat_dir.is_symlink():
        raise RuntimeError(
            "IMG_FLAT_DIR must be a real directory, "
            f"not a symlink: {flat_dir}"
        )

    if flat_dir.exists() and not flat_dir.is_dir():
        raise RuntimeError(
            "IMG_FLAT_DIR exists but is not a "
            f"directory: {flat_dir}"
        )

    previous_names: set[str] = set()

    if flat_dir.is_dir():
        previous_names = {
            entry.name
            for entry in flat_dir.iterdir()
        }

    flat_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    build_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{flat_dir.name}.build.",
            dir=flat_dir.parent,
        )
    )

    rtpt = RTPT(
        name_initials=rtpt_initials,
        experiment_name=f"PREP_{dataset_id}",
        max_iterations=max(
            1,
            len(image_paths),
        ),
    )
    rtpt.start()

    for index, source_path in enumerate(
        image_paths,
        start=1,
    ):
        destination_path = (
            build_dir / source_path.name
        )

        os.symlink(
            str(source_path),
            str(destination_path),
        )

        rtpt.step(
            subtitle=(
                f"{index}/{len(image_paths)} "
                f"{source_path.name}"
            )
        )

        if (
            index == 1
            or index == len(image_paths)
            or index % 100 == 0
        ):
            elapsed = (
                time.perf_counter()
                - start_clock
            )

            rate = (
                index / elapsed
                if elapsed > 0
                else 0.0
            )

            remaining = (
                (len(image_paths) - index) / rate
                if rate > 0
                else 0.0
            )

            print(
                "[RTPT] prepare_flat_images "
                f"{index}/{len(image_paths)} "
                f"elapsed={elapsed:.2f}s "
                f"remaining={remaining:.2f}s",
                flush=True,
            )

    built_entries = sorted(
        build_dir.iterdir(),
        key=lambda path: path.name,
    )

    if len(built_entries) != len(image_paths):
        raise RuntimeError(
            "Generated flat-directory count does "
            "not match the unique manifest image count"
        )

    expected_by_basename = {
        path.name: path
        for path in image_paths
    }

    for entry in built_entries:
        if not entry.is_symlink():
            raise RuntimeError(
                f"Generated entry is not a symlink: "
                f"{entry}"
            )

        expected_target = expected_by_basename[
            entry.name
        ].resolve()

        actual_target = entry.resolve()

        if actual_target != expected_target:
            raise RuntimeError(
                f"Wrong symlink target for {entry}: "
                f"{actual_target} != {expected_target}"
            )

    backup_dir = flat_dir.parent / (
        f".{flat_dir.name}.previous."
        f"{os.getpid()}.{time.time_ns()}"
    )

    if flat_dir.exists():
        os.replace(
            flat_dir,
            backup_dir,
        )

    try:
        os.replace(
            build_dir,
            flat_dir,
        )
        build_dir = None

    except Exception:
        if (
            backup_dir.exists()
            and not flat_dir.exists()
        ):
            os.replace(
                backup_dir,
                flat_dir,
            )
            backup_dir = None

        raise

    if backup_dir.exists():
        remove_path(backup_dir)
        backup_dir = None

    final_entries = sorted(
        flat_dir.iterdir(),
        key=lambda path: path.name,
    )

    final_names = {
        entry.name
        for entry in final_entries
    }

    summary.update(
        {
            "status": "passed",
            "created_symlinks": len(final_entries),
            "previous_entry_count": len(
                previous_names
            ),
            "stale_entries_removed": len(
                previous_names - final_names
            ),
            "new_entries_added": len(
                final_names - previous_names
            ),
            "unchanged_entry_names": len(
                previous_names & final_names
            ),
        }
    )

    print(
        f"Dataset: {dataset_id}",
        flush=True,
    )
    print(
        "Manifest rows: "
        f"{manifest_counts['nonempty_rows']}",
        flush=True,
    )
    print(
        f"Unique images: {len(image_paths)}",
        flush=True,
    )
    print(
        f"Flat symlinks: {len(final_entries)}",
        flush=True,
    )
    print(
        f"Flat directory: {flat_dir}",
        flush=True,
    )
    print(
        f"Summary JSON: {summary_path}",
        flush=True,
    )

except Exception as exc:
    summary["status"] = "failed"
    summary["error_type"] = type(exc).__name__
    summary["error"] = str(exc)
    raise

finally:
    if build_dir is not None:
        remove_path(build_dir)

    if backup_dir is not None:
        if (
            backup_dir.exists()
            and not flat_dir.exists()
        ):
            os.replace(
                backup_dir,
                flat_dir,
            )

        elif backup_dir.exists():
            remove_path(backup_dir)

    summary["finished_at_utc"] = utc_now()
    summary["wall_clock_seconds"] = round(
        time.perf_counter() - start_clock,
        6,
    )

    atomic_write_json(
        summary_path,
        summary,
    )

    if lock_handle is not None:
        try:
            fcntl.flock(
                lock_handle.fileno(),
                fcntl.LOCK_UN,
            )
        finally:
            lock_handle.close()
PY
