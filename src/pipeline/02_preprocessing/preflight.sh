#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"

CONFIG="${1:-$SCRIPT_DIR/config/config_openimages_relations_450_reference.env}"
MODE="${2:---full}"

case "$MODE" in
    --full)
        PREFLIGHT_MODE="full"
        ;;
    --static-only)
        PREFLIGHT_MODE="static"
        ;;
    *)
        echo "Usage: $0 [CONFIG.env] [--full|--static-only]" >&2
        exit 2
        ;;
esac

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: configuration file not found: $CONFIG" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$CONFIG"

# Restore the locked preprocessing directory because the
# historical configuration also defines SCRIPT_DIR.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if declare -p GPUS >/dev/null 2>&1; then
    GPUS_TEXT="${GPUS[*]}"
else
    GPUS_TEXT=""
fi

LIMIT_IMAGES="${LIMIT_IMAGES:-0}"

if [[ -n "${PREFLIGHT_SUMMARY_JSON:-}" ]]; then
    SUMMARY_JSON="$PREFLIGHT_SUMMARY_JSON"
elif [[ -n "${LOG_DIR:-}" ]]; then
    SUMMARY_JSON="$LOG_DIR/preflight_summary.json"
elif [[ -n "${OUT_ROOT:-}" ]]; then
    SUMMARY_JSON="$OUT_ROOT/logs/preflight_summary.json"
else
    SUMMARY_JSON="$SCRIPT_DIR/preflight_summary.json"
fi

mkdir -p "$(dirname "$SUMMARY_JSON")"

python - \
    "$CONFIG" \
    "$SCRIPT_DIR" \
    "$SUMMARY_JSON" \
    "$PREFLIGHT_MODE" \
    "$GPUS_TEXT" \
    "$LIMIT_IMAGES" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rtpt.rtpt import RTPT


(
    config_value,
    script_dir_value,
    summary_value,
    mode,
    configured_gpus_text,
    limit_images_value,
) = sys.argv[1:]

config_path = Path(config_value).expanduser().resolve()
script_dir = Path(script_dir_value).expanduser().resolve()
summary_path = Path(summary_value).expanduser().resolve()
limit_images = int(limit_images_value)

if limit_images < 0:
    raise ValueError("LIMIT_IMAGES must be non-negative")

started_at = datetime.now(timezone.utc).isoformat()
start_clock = time.perf_counter()

summary: dict[str, Any] = {
    "schema_version": 1,
    "stage": "preflight",
    "status": "running",
    "mode": mode,
    "config_path": str(config_path),
    "script_dir": str(script_dir),
    "summary_path": str(summary_path),
    "started_at_utc": started_at,
    "checks": [],
}

state: dict[str, Any] = {}

IMAGE_KEYS = (
    "image_path",
    "image",
    "path",
    "file_path",
)

REQUIRED_ENV = (
    "DATASET",
    "OUT_ROOT",
    "IMG_MANIFEST",
    "IMG_FLAT_DIR",
    "CAPTION_MANIFEST",
    "TEXT_HSG_JSONL",
    "SAM_OUT_DIR",
    "ONEFORMER_OUT_DIR",
    "SALIENCY_OUT_DIR",
    "GLOB_IMG_FEAT_DIR",
    "DEPTH_MAP_OUT_DIR",
    "GLIP_RAW_OUT_DIR",
    "GLIP_WITH_SAM_OUT_DIR",
    "LOG_DIR",
    "HIFI_SCORE_ROOT",
    "HIFI_HPG_ROOT",
    "SAM_CHECKPOINT",
    "GLIP_REPO",
    "GLIP_CONFIG",
    "GLIP_WEIGHT",
    "SALIENCY_REPO",
    "SALIENCY_MODEL_PATH",
    "BLIP2_GLOBAL_MODEL_TYPE",
    "DEPTH_MODEL",
    "DOCKER_SAM",
    "DOCKER_ONEFORMER",
    "DOCKER_HIFI",
    "DOCKER_GLIP",
    "ONEFORMER_CONFIG",
    "ONEFORMER_WEIGHTS",
)

LOCKED_FILES = (
    "prepare_flat_images.sh",
    "run_all_preprocessing.sh",
    "run_stage.sh",
    "run_sam.sh",
    "run_oneformer.sh",
    "run_saliency.sh",
    "run_img_feats.sh",
    "run_depth.sh",
    "run_glip_raw.sh",
    "run_glip_with_sam.sh",
    "validate_preprocessing_outputs.py",
    "generators/generate_sam_raw.py",
    "generators/generate_oneformer_raw.py",
    "generators/generate_saliency_raw.py",
    "generators/generate_global_img_feats.py",
    "generators/generate_depth_maps.py",
    "generators/generate_glip_raw.py",
    "generators/generate_glip_with_sam.py",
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
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                value,
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def env_path(name: str) -> Path:
    return Path(
        os.path.expandvars(
            os.path.expanduser(os.environ[name])
        )
    ).resolve(strict=False)


def extract_image_path(
    raw_line: str,
    line_number: int,
) -> str:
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

        for key in IMAGE_KEYS:
            value = row.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        raise ValueError(
            f"Manifest line {line_number} has no "
            "recognized image path"
        )

    return line


def read_manifest(path: Path) -> list[Path]:
    unique: OrderedDict[str, Path] = OrderedDict()

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue

            raw_path = extract_image_path(
                raw_line,
                line_number,
            )

            image_path = Path(
                os.path.expandvars(
                    os.path.expanduser(raw_path)
                )
            )

            if not image_path.is_absolute():
                image_path = path.parent / image_path

            resolved = image_path.resolve(strict=False)
            unique.setdefault(str(resolved), resolved)

    if not unique:
        raise RuntimeError(
            "Manifest contains no image paths"
        )

    return list(unique.values())


def run_command(
    command: list[str],
    *,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def check_required_environment() -> dict[str, Any]:
    missing = [
        name
        for name in REQUIRED_ENV
        if not os.environ.get(name, "").strip()
    ]

    if missing:
        raise RuntimeError(
            "Missing configuration variables: "
            + ", ".join(missing)
        )

    return {
        "dataset": os.environ["DATASET"],
        "required_variables": len(REQUIRED_ENV),
    }


def check_locked_files() -> dict[str, Any]:
    missing = [
        str(script_dir / relative)
        for relative in LOCKED_FILES
        if not (script_dir / relative).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing locked preprocessing files: "
            + ", ".join(missing)
        )

    return {
        "locked_files": len(LOCKED_FILES),
    }


def check_manifest() -> dict[str, Any]:
    manifest = env_path("IMG_MANIFEST")

    if not manifest.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest}"
        )

    all_images = read_manifest(manifest)
    if limit_images > 0:
        images = all_images[:limit_images]
    else:
        images = all_images

    state["manifest"] = manifest
    state["all_images"] = all_images
    state["images"] = images

    return {
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "unique_images": len(all_images),
        "limit_images": limit_images,
        "active_unique_images": len(images),
        "active_manifest_source": (
            "ordered_manifest_prefix"
            if limit_images > 0
            else "full_manifest"
        ),
    }


def check_source_images() -> dict[str, Any]:
    images: list[Path] = state["images"]

    missing = [
        str(path)
        for path in images
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} manifest images are missing; "
            f"first: {missing[0]}"
        )

    return {
        "existing_images": len(images),
    }


def check_basenames() -> dict[str, Any]:
    collisions: dict[str, list[str]] = defaultdict(list)

    for path in state["images"]:
        collisions[path.name].append(str(path))

    collisions = {
        name: paths
        for name, paths in collisions.items()
        if len(paths) > 1
    }

    if collisions:
        first_name = sorted(collisions)[0]

        raise RuntimeError(
            "Duplicate image basename detected: "
            f"{first_name}: {collisions[first_name]}"
        )

    return {
        "unique_basenames": len(state["images"]),
    }


def check_flat_directory() -> dict[str, Any]:
    flat_dir = env_path("IMG_FLAT_DIR")

    if flat_dir.is_symlink() or not flat_dir.is_dir():
        raise RuntimeError(
            "IMG_FLAT_DIR must be an existing real "
            f"directory: {flat_dir}"
        )

    entries = {
        entry.name: entry
        for entry in flat_dir.iterdir()
    }

    state["flat_dir"] = flat_dir
    state["flat_entries"] = entries

    return {
        "flat_directory": str(flat_dir),
        "flat_entries": len(entries),
    }


def check_flat_manifest_match() -> dict[str, Any]:
    images: list[Path] = state["images"]
    entries: dict[str, Path] = state["flat_entries"]

    expected = {
        path.name: path.resolve()
        for path in images
    }

    expected_names = set(expected)
    actual_names = set(entries)

    missing = sorted(expected_names - actual_names)
    extra = sorted(actual_names - expected_names)

    if missing or extra:
        raise RuntimeError(
            "Flat directory does not match manifest: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    wrong_targets = []

    for name, expected_target in expected.items():
        entry = entries[name]

        if not entry.is_symlink():
            wrong_targets.append(
                f"{name}: not a symlink"
            )
            continue

        if entry.resolve() != expected_target:
            wrong_targets.append(
                f"{name}: {entry.resolve()} "
                f"!= {expected_target}"
            )

    if wrong_targets:
        raise RuntimeError(
            "Invalid flat-directory entries; first: "
            + wrong_targets[0]
        )

    return {
        "matched_entries": len(expected),
        "missing_entries": 0,
        "extra_entries": 0,
    }


def check_prepare_summary() -> dict[str, Any]:
    if os.environ.get(
        "PREPARE_FLAT_SUMMARY_JSON",
        "",
    ).strip():
        path = env_path(
            "PREPARE_FLAT_SUMMARY_JSON"
        )
    else:
        path = env_path("LOG_DIR") / (
            "prepare_flat_images_summary.json"
        )

    if not path.is_file():
        raise FileNotFoundError(
            "Flat-image preparation summary missing: "
            f"{path}"
        )

    value = json.loads(
        path.read_text(encoding="utf-8")
    )

    if value.get("status") != "passed":
        raise RuntimeError(
            "Flat-image preparation did not pass"
        )

    manifest: Path = state["manifest"]
    flat_dir: Path = state["flat_dir"]

    if (
        value.get("manifest_sha256")
        != sha256_file(manifest)
    ):
        raise RuntimeError(
            "Flat-image summary was generated from "
            "a different manifest version"
        )

    if (
        Path(value.get("flat_image_dir", "")).resolve()
        != flat_dir.resolve()
    ):
        raise RuntimeError(
            "Flat-image summary refers to another "
            "flat directory"
        )

    expected_active_images = len(state["images"])
    observed_active_images = value.get(
        "active_unique_images",
        value.get("unique_images"),
    )

    if observed_active_images != expected_active_images:
        raise RuntimeError(
            "Flat-image summary active count does not "
            "match the active manifest"
        )

    return {
        "prepare_summary": str(path),
        "prepare_wall_clock_seconds": value.get(
            "wall_clock_seconds"
        ),
        "active_unique_images": observed_active_images,
    }


def check_glip_caption_hsg_coverage() -> dict[str, Any]:
    coverage_started = time.perf_counter()

    generator = (
        script_dir
        / "generators"
        / "generate_glip_raw.py"
    )

    if not generator.is_file():
        raise FileNotFoundError(
            f"Locked raw-GLIP generator missing: {generator}"
        )

    caption_manifest = env_path(
        "CAPTION_MANIFEST"
    )
    text_hsg_jsonl = env_path(
        "TEXT_HSG_JSONL"
    )

    if not caption_manifest.is_file():
        raise FileNotFoundError(
            "Caption manifest missing: "
            f"{caption_manifest}"
        )

    if not text_hsg_jsonl.is_file():
        raise FileNotFoundError(
            "Text-HSG JSONL missing: "
            f"{text_hsg_jsonl}"
        )

    flat_dir: Path = state["flat_dir"]
    expected_local_images = len(
        state["flat_entries"]
    )

    with tempfile.TemporaryDirectory(
        prefix=".preflight_glip_coverage_",
        dir=summary_path.parent,
    ) as temporary_value:
        temporary_root = Path(
            temporary_value
        )

        output_dir = (
            temporary_root
            / "glip_output"
        )
        generator_summary_path = (
            temporary_root
            / "generator_summary.json"
        )

        environment = os.environ.copy()

        environment.update(
            {
                "PREPROCESS_IMAGE_DIR": str(
                    flat_dir
                ),
                "IMAGE_DIR": str(
                    flat_dir
                ),
                "GLIP_RAW_OUT_DIR": str(
                    output_dir
                ),
                "CAPTION_MANIFEST": str(
                    caption_manifest
                ),
                "TEXT_HSG_JSONL": str(
                    text_hsg_jsonl
                ),
                "GLIP_ALLOW_LEGACY_DATASET_FALLBACK": "0",
                "PREPROCESS_GENERATOR_DRY_RUN": "1",
                "PREPROCESS_FAIL_FAST": "1",
                "PREPROCESS_USE_INTERNAL_SHARDING": "0",
                "PREPROCESS_SHARD_COUNT": "1",
                "PREPROCESS_SHARD_INDEX": "0",
                "TOTAL_PARTS": "1",
                "CUR_PART": "0",
                "ONLY_IMAGE": "",
                "LIMIT_IMAGES": "0",
                "PREPROCESS_RUN_ID": (
                    "preflight_caption_hsg_coverage"
                ),
                "RUN_ID": (
                    "preflight_caption_hsg_coverage"
                ),
                "GLIP_RAW_GENERATOR_SUMMARY_JSON": str(
                    generator_summary_path
                ),
                "PYTHONUNBUFFERED": "1",
            }
        )

        generator_started = time.perf_counter()

        result = subprocess.run(
            [
                sys.executable,
                str(generator),
            ],
            cwd=str(script_dir),
            env=environment,
            text=True,
            capture_output=True,
            timeout=900,
            check=False,
        )

        generator_elapsed = round(
            time.perf_counter()
            - generator_started,
            6,
        )

        stdout_lines = [
            line
            for line in result.stdout.splitlines()
            if line.strip()
        ]

        stderr_lines = [
            line
            for line in result.stderr.splitlines()
            if line.strip()
        ]

        if result.returncode != 0:
            raise RuntimeError(
                "Raw-GLIP caption/HSG dry-run failed.\n"
                f"return_code={result.returncode}\n"
                "stdout_tail=\n"
                + "\n".join(stdout_lines[-30:])
                + "\nstderr_tail=\n"
                + "\n".join(stderr_lines[-30:])
            )

        if not generator_summary_path.is_file():
            raise FileNotFoundError(
                "Raw-GLIP dry-run did not create its "
                f"summary: {generator_summary_path}"
            )

        generator_summary = json.loads(
            generator_summary_path.read_text(
                encoding="utf-8"
            )
        )

        generated_numpy_files = sorted(
            str(path)
            for path in output_dir.rglob("*.npy")
        ) if output_dir.exists() else []

        if generated_numpy_files:
            raise RuntimeError(
                "Raw-GLIP dry-run unexpectedly generated "
                f"{len(generated_numpy_files)} NumPy files"
            )

        expected_status = "dry_run_passed"

        if (
            generator_summary.get("status")
            != expected_status
        ):
            raise RuntimeError(
                "Unexpected raw-GLIP dry-run status: "
                f"{generator_summary.get('status')!r}"
            )

        if (
            generator_summary.get("input_mode")
            != "explicit_manifest_hsg"
        ):
            raise RuntimeError(
                "Raw-GLIP did not use explicit caption/HSG "
                "inputs"
            )

        if not generator_summary.get("dry_run"):
            raise RuntimeError(
                "Raw-GLIP coverage execution was not a dry-run"
            )

        if generator_summary.get(
            "runtime_initialized"
        ):
            raise RuntimeError(
                "Raw-GLIP initialized its model runtime "
                "during dry-run"
            )

        selected_images = int(
            generator_summary.get(
                "selected_images",
                -1,
            )
        )

        local_images = int(
            generator_summary.get(
                "local_images",
                -1,
            )
        )

        selected_captions = int(
            generator_summary.get(
                "selected_captions",
                -1,
            )
        )

        caption_rows_total = int(
            generator_summary.get(
                "caption_rows_total",
                -1,
            )
        )

        ignored_caption_rows = int(
            generator_summary.get(
                "caption_rows_ignored_outside_shard",
                -1,
            )
        )

        unique_image_caption_pairs = int(
            generator_summary.get(
                "unique_image_caption_pairs",
                -1,
            )
        )

        expected_captions = int(
            generator_summary.get(
                "expected_captions",
                -1,
            )
        )

        hsg_records_total = int(
            generator_summary.get(
                "hsg_records_total",
                -1,
            )
        )

        failed_images = int(
            generator_summary.get(
                "failed_images",
                -1,
            )
        )

        generated_outputs = int(
            generator_summary.get(
                "generated_outputs",
                -1,
            )
        )

        valid_existing_outputs = int(
            generator_summary.get(
                "valid_existing_outputs",
                -1,
            )
        )

        invalid_existing_outputs = int(
            generator_summary.get(
                "invalid_existing_outputs",
                -1,
            )
        )

        missing_outputs = int(
            generator_summary.get(
                "missing_outputs",
                -1,
            )
        )

        would_generate_outputs = int(
            generator_summary.get(
                "would_generate_outputs",
                -1,
            )
        )

        image_records = generator_summary.get(
            "images",
            [],
        )

        if selected_images != expected_local_images:
            raise RuntimeError(
                "Raw-GLIP image coverage mismatch: "
                f"selected={selected_images}, "
                f"flat_images={expected_local_images}"
            )

        if local_images != expected_local_images:
            raise RuntimeError(
                "Raw-GLIP local image count mismatch: "
                f"generator={local_images}, "
                f"flat_images={expected_local_images}"
            )

        if limit_images == 0 and ignored_caption_rows != 0:
            raise RuntimeError(
                "Caption rows reference images outside the "
                "complete flat directory: "
                f"{ignored_caption_rows}"
            )

        if selected_captions < selected_images:
            raise RuntimeError(
                "Selected caption count is smaller than "
                "selected image count"
            )

        if caption_rows_total < selected_captions:
            raise RuntimeError(
                "Caption-row accounting is inconsistent"
            )

        if unique_image_caption_pairs != selected_captions:
            raise RuntimeError(
                "Selected caption count differs from unique "
                "image-caption pair count"
            )

        if expected_captions < 1:
            raise RuntimeError(
                "No unique captions were required"
            )

        if hsg_records_total < expected_captions:
            raise RuntimeError(
                "Text-HSG coverage is incomplete: "
                f"required={expected_captions}, "
                f"available={hsg_records_total}"
            )

        if failed_images != 0:
            raise RuntimeError(
                f"Dry-run reported {failed_images} failed images"
            )

        if generated_outputs != 0:
            raise RuntimeError(
                "Dry-run generated real GLIP outputs"
            )

        if valid_existing_outputs != 0:
            raise RuntimeError(
                "Temporary dry-run output directory was not empty"
            )

        if invalid_existing_outputs != 0:
            raise RuntimeError(
                "Dry-run found invalid temporary outputs"
            )

        if missing_outputs != selected_images:
            raise RuntimeError(
                "Dry-run missing-output accounting mismatch"
            )

        if would_generate_outputs != selected_images:
            raise RuntimeError(
                "Dry-run did not cover every selected image"
            )

        if len(image_records) != selected_images:
            raise RuntimeError(
                "Dry-run per-image record count mismatch"
            )

        invalid_statuses = [
            item.get("image_name")
            for item in image_records
            if item.get("status")
            != "dry_run_would_generate"
        ]

        if invalid_statuses:
            raise RuntimeError(
                "Unexpected per-image dry-run statuses; first="
                f"{invalid_statuses[:10]}"
            )

        extra_hsg_captions = (
            hsg_records_total
            - expected_captions
        )

        generator_summary_sha256 = (
            sha256_file(
                generator_summary_path
            )
        )

    return {
        "generator": str(generator),
        "generator_sha256": sha256_file(
            generator
        ),
        "caption_manifest": str(
            caption_manifest
        ),
        "caption_manifest_sha256": sha256_file(
            caption_manifest
        ),
        "text_hsg_jsonl": str(
            text_hsg_jsonl
        ),
        "text_hsg_jsonl_sha256": sha256_file(
            text_hsg_jsonl
        ),
        "input_mode": "explicit_manifest_hsg",
        "flat_images": expected_local_images,
        "selected_images": selected_images,
        "caption_rows_total": caption_rows_total,
        "selected_captions": selected_captions,
        "unique_image_caption_pairs": (
            unique_image_caption_pairs
        ),
        "required_unique_captions": expected_captions,
        "available_unique_hsg_captions": (
            hsg_records_total
        ),
        "extra_hsg_captions": extra_hsg_captions,
        "ignored_caption_rows": ignored_caption_rows,
        "failed_images": failed_images,
        "would_generate_outputs": (
            would_generate_outputs
        ),
        "generated_outputs": generated_outputs,
        "generated_numpy_files": 0,
        "runtime_initialized": False,
        "generator_summary_sha256": (
            generator_summary_sha256
        ),
        "generator_wall_clock_seconds": (
            generator_summary.get(
                "wall_clock_seconds"
            )
        ),
        "subprocess_wall_clock_seconds": (
            generator_elapsed
        ),
        "coverage_wall_clock_seconds": round(
            time.perf_counter()
            - coverage_started,
            6,
        ),
        "generator_stdout_tail": (
            stdout_lines[-8:]
        ),
        "generator_stderr_tail": (
            stderr_lines[-8:]
        ),
    }


def check_external_assets() -> dict[str, Any]:
    required_files = (
        "SAM_CHECKPOINT",
        "GLIP_CONFIG",
        "GLIP_WEIGHT",
        "SALIENCY_MODEL_PATH",
    )

    required_directories = (
        "HIFI_SCORE_ROOT",
        "HIFI_HPG_ROOT",
        "GLIP_REPO",
        "SALIENCY_REPO",
    )

    missing = []

    for name in required_files:
        path = env_path(name)

        if not path.is_file():
            missing.append(
                f"{name}={path}"
            )

    for name in required_directories:
        path = env_path(name)

        if not path.is_dir():
            missing.append(
                f"{name}={path}"
            )

    if missing:
        raise FileNotFoundError(
            "Missing external assets: "
            + "; ".join(missing)
        )

    return {
        "required_files": len(required_files),
        "required_directories": len(
            required_directories
        ),
    }


def check_output_paths() -> dict[str, Any]:
    output_names = (
        "SAM_OUT_DIR",
        "ONEFORMER_OUT_DIR",
        "SALIENCY_OUT_DIR",
        "GLOB_IMG_FEAT_DIR",
        "DEPTH_MAP_OUT_DIR",
        "GLIP_RAW_OUT_DIR",
        "GLIP_WITH_SAM_OUT_DIR",
    )

    paths = {
        name: str(env_path(name))
        for name in output_names
    }

    if len(set(paths.values())) != len(paths):
        raise RuntimeError(
            "Two preprocessing stages share the "
            "same output directory"
        )

    return {
        "output_directories": paths,
    }


def check_docker_images() -> dict[str, Any]:
    if mode == "static":
        return {
            "status": "skipped_static_mode",
        }

    if shutil.which("docker") is None:
        raise RuntimeError(
            "docker executable was not found"
        )

    info = run_command(
        ["docker", "info"],
        timeout=60,
    )

    if info.returncode != 0:
        raise RuntimeError(
            "Docker daemon is unavailable: "
            + info.stderr.strip()
        )

    images = OrderedDict()

    for variable in (
        "DOCKER_SAM",
        "DOCKER_ONEFORMER",
        "DOCKER_HIFI",
        "DOCKER_GLIP",
    ):
        image = os.environ[variable]

        result = run_command(
            ["docker", "image", "inspect", image],
            timeout=60,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Docker image missing: {image}"
            )

        images[variable] = image

    return {
        "docker_images": images,
    }


def check_gpu_runtime() -> dict[str, Any]:
    if mode == "static":
        return {
            "status": "skipped_static_mode",
        }

    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(
            "nvidia-smi executable was not found"
        )

    result = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,"
            "memory.free,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )

    if result.returncode != 0:
        raise RuntimeError(
            "nvidia-smi failed: "
            + result.stderr.strip()
        )

    available_ids = []

    for line in result.stdout.splitlines():
        if not line.strip():
            continue

        available_ids.append(
            line.split(",", 1)[0].strip()
        )

    configured = [
        value
        for value in configured_gpus_text.split()
        if value
    ]

    invalid = [
        value
        for value in configured
        if value not in available_ids
    ]

    if invalid:
        raise RuntimeError(
            "Configured GPUs do not exist: "
            + ", ".join(invalid)
        )

    configured_parts = os.environ.get(
        "TOTAL_PARTS",
        "",
    ).strip()

    if configured and configured_parts:
        if int(configured_parts) != len(configured):
            raise RuntimeError(
                "TOTAL_PARTS does not match the "
                "configured GPUS array"
            )

    return {
        "available_gpu_ids": available_ids,
        "configured_gpu_ids": configured,
        "configured_total_parts": (
            int(configured_parts)
            if configured_parts
            else None
        ),
    }


def check_oneformer_container_assets() -> dict[str, Any]:
    if mode == "static":
        return {
            "status": "skipped_static_mode",
        }

    image = os.environ["DOCKER_ONEFORMER"]
    config = os.environ["ONEFORMER_CONFIG"]
    weights = os.environ["ONEFORMER_WEIGHTS"]

    command = (
        f"test -f {config!r} && "
        f"test -f {weights!r}"
    )

    result = run_command(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "/bin/bash",
            image,
            "-lc",
            command,
        ],
        timeout=120,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "OneFormer config or weights are "
            "missing inside the Docker image: "
            + result.stderr.strip()
        )

    return {
        "config": config,
        "weights": weights,
    }


checks: list[
    tuple[str, Callable[[], dict[str, Any]]]
] = [
    (
        "required_environment",
        check_required_environment,
    ),
    (
        "locked_files",
        check_locked_files,
    ),
    (
        "manifest",
        check_manifest,
    ),
    (
        "source_images",
        check_source_images,
    ),
    (
        "basename_uniqueness",
        check_basenames,
    ),
    (
        "flat_directory",
        check_flat_directory,
    ),
    (
        "flat_manifest_match",
        check_flat_manifest_match,
    ),
    (
        "prepare_summary",
        check_prepare_summary,
    ),
    (
        "glip_caption_hsg_coverage",
        check_glip_caption_hsg_coverage,
    ),
    (
        "external_assets",
        check_external_assets,
    ),
    (
        "output_paths",
        check_output_paths,
    ),
    (
        "docker_images",
        check_docker_images,
    ),
    (
        "gpu_runtime",
        check_gpu_runtime,
    ),
    (
        "oneformer_container_assets",
        check_oneformer_container_assets,
    ),
]

rtpt = RTPT(
    name_initials=os.environ.get(
        "RTPT_INITIALS",
        "AH",
    ),
    experiment_name=(
        f"PREFLIGHT_{os.environ.get('DATASET', 'dataset')}"
    ),
    max_iterations=len(checks),
)

rtpt.start()

try:
    for index, (name, function) in enumerate(
        checks,
        start=1,
    ):
        check_start = time.perf_counter()

        try:
            details = function()

            record = {
                "name": name,
                "status": "passed",
                "wall_clock_seconds": round(
                    time.perf_counter()
                    - check_start,
                    6,
                ),
                "details": details,
            }

        except Exception as exc:
            record = {
                "name": name,
                "status": "failed",
                "wall_clock_seconds": round(
                    time.perf_counter()
                    - check_start,
                    6,
                ),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

            summary["checks"].append(record)

            rtpt.step(
                subtitle=f"{index}/{len(checks)} {name}"
            )

            raise

        summary["checks"].append(record)

        rtpt.step(
            subtitle=f"{index}/{len(checks)} {name}"
        )

        print(
            f"[PREFLIGHT] {index}/{len(checks)} "
            f"{name}: {record['status']}",
            flush=True,
        )

    summary["status"] = "passed"

except Exception as exc:
    summary["status"] = "failed"
    summary["error_type"] = type(exc).__name__
    summary["error"] = str(exc)
    raise

finally:
    summary["finished_at_utc"] = utc_now()
    summary["wall_clock_seconds"] = round(
        time.perf_counter() - start_clock,
        6,
    )

    summary["passed_checks"] = sum(
        item["status"] == "passed"
        for item in summary["checks"]
    )

    summary["failed_checks"] = sum(
        item["status"] == "failed"
        for item in summary["checks"]
    )

    atomic_write_json(
        summary_path,
        summary,
    )

print()
print("[OK] Preflight passed")
print(f"Mode: {mode}")
print(f"Dataset: {os.environ['DATASET']}")
print(f"Summary: {summary_path}")
PY
