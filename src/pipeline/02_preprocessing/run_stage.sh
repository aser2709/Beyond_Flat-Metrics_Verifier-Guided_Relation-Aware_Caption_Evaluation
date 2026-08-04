#!/usr/bin/env bash
set -euo pipefail

export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

LOCKED_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOCKED_GENERATOR_DIR="$LOCKED_SCRIPT_DIR/generators"

STAGE="${1:?Usage: run_stage.sh <sam|oneformer|saliency|img_feats|depth|glip_raw|glip_with_sam> [config.env]}"
CONFIG="${2:-$LOCKED_SCRIPT_DIR/config/config_openimages_relations_450_reference.env}"

case "$STAGE" in
    sam|oneformer|saliency|img_feats|depth|glip_raw|glip_with_sam)
        ;;
    *)
        echo "ERROR: unsupported preprocessing stage: $STAGE" >&2
        exit 2
        ;;
esac

if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: configuration file not found: $CONFIG" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$CONFIG"

: "${DATASET:?DATASET must be defined by the configuration}"
: "${OUT_ROOT:?OUT_ROOT must be defined by the configuration}"
: "${IMG_FLAT_DIR:?IMG_FLAT_DIR must be defined by the configuration}"
: "${LOG_DIR:?LOG_DIR must be defined by the configuration}"

if [[ "$STAGE" == "glip_raw" ]]; then
    : "${CAPTION_MANIFEST:?CAPTION_MANIFEST must be defined for glip_raw}"
    : "${TEXT_HSG_JSONL:?TEXT_HSG_JSONL must be defined for glip_raw}"
fi

if declare -p GPUS >/dev/null 2>&1; then
    CONFIGURED_GPUS_TEXT="${GPUS[*]}"
else
    CONFIGURED_GPUS_TEXT=""
fi

export CONFIGURED_GPUS_TEXT
export CONFIGURED_TOTAL_PARTS="${TOTAL_PARTS:-}"
export LOCKED_PREPROCESS_SCRIPT_DIR="$LOCKED_SCRIPT_DIR"
export LOCKED_PREPROCESS_GENERATOR_DIR="$LOCKED_GENERATOR_DIR"
export PREPROCESS_STAGE="$STAGE"
export PREPROCESS_CONFIG="$CONFIG"

# Explicit launcher controls. Configuration files are sourced without
# `set -a`, so export these values for the embedded Python launcher.
export PREPROCESS_GPU_IDS="${PREPROCESS_GPU_IDS:-}"
export GPU_SELECTION_MODE="${GPU_SELECTION_MODE:-}"
export TEXT_HSG_LIMIT_SOURCE_ROWS="${TEXT_HSG_LIMIT_SOURCE_ROWS:-0}"
export RELATION_LIMIT_SOURCE_ROWS="${RELATION_LIMIT_SOURCE_ROWS:-0}"

# Execution modes:
#   PREPROCESS_DRY_RUN=1
#       Legacy launcher-only preview. No Docker container is started.
#
#   PREPROCESS_LAUNCHER_DRY_RUN=1
#       Explicit launcher-only preview. No Docker container is started.
#
#   PREPROCESS_GENERATOR_DRY_RUN=1
#       Docker workers run, but generators must not initialize models
#       or generate model outputs.
export PREPROCESS_DRY_RUN="${PREPROCESS_DRY_RUN:-0}"
export PREPROCESS_LAUNCHER_DRY_RUN="${PREPROCESS_LAUNCHER_DRY_RUN:-0}"
export PREPROCESS_GENERATOR_DRY_RUN="${PREPROCESS_GENERATOR_DRY_RUN:-0}"

mkdir -p \
    "$SAM_OUT_DIR" \
    "$ONEFORMER_OUT_DIR" \
    "$SALIENCY_OUT_DIR" \
    "$GLOB_IMG_FEAT_DIR" \
    "$DEPTH_MAP_OUT_DIR" \
    "$GLIP_RAW_OUT_DIR" \
    "$GLIP_WITH_SAM_OUT_DIR" \
    "$LOG_DIR"

python - <<'PY'
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rtpt.rtpt import RTPT


STAGE = os.environ["PREPROCESS_STAGE"]
DATASET = os.environ["DATASET"]
OUT_ROOT = Path(os.environ["OUT_ROOT"]).expanduser().resolve()
IMG_FLAT_DIR = Path(os.environ["IMG_FLAT_DIR"]).expanduser().resolve()
LOG_DIR = Path(os.environ["LOG_DIR"]).expanduser().resolve()
SCRIPT_DIR = Path(os.environ["LOCKED_PREPROCESS_SCRIPT_DIR"]).resolve()
GENERATOR_DIR = Path(os.environ["LOCKED_PREPROCESS_GENERATOR_DIR"]).resolve()
CONFIG_PATH = Path(os.environ["PREPROCESS_CONFIG"]).expanduser().resolve()
REPO_ROOT = SCRIPT_DIR.parents[2]
HOST_HOME = Path(os.environ.get("HIFI_HOST_HOME", str(Path.home()))).expanduser().resolve(strict=False)
CONTAINER_HOME = Path(os.environ.get("HIFI_CONTAINER_HOME", str(HOST_HOME))).expanduser()
CONTAINER_CACHE_ROOT = Path(
    os.environ.get("HIFI_CONTAINER_CACHE_ROOT", str(CONTAINER_HOME / ".cache"))
).expanduser()
HIFI_RUNTIME_ROOT = Path(
    os.environ.get("HIFI_RUNTIME_ROOT", str(REPO_ROOT / "src" / "hifi_runtime"))
).expanduser()
MODIFIED_LAVIS_ROOT = Path(
    os.environ.get("MODIFIED_LAVIS_ROOT", str(REPO_ROOT / "third_party" / "lavis_patch"))
).expanduser()
RUNTIME_PYTHONPATH = f"{HIFI_RUNTIME_ROOT}:{MODIFIED_LAVIS_ROOT}"

def env_flag(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)

    if raw_value is None:
        return default

    return raw_value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def resolve_glip_with_sam_input_policy(
    *,
    stage: str,
    execution_mode: str,
    raw_value: str | None,
) -> dict[str, str] | None:
    """Resolve the test-only GLIP-with-SAM dry-run input policy.

    Real execution and launcher preview retain the historical generator
    default and receive no additional container export.

    A model-free generator dry-run has no raw GLIP NPY by design, so the
    default is incomplete-input tolerant for this stage only.  Direct callers
    may explicitly override the value with a validated boolean spelling.
    """

    if (
        stage != "glip_with_sam"
        or execution_mode != "generator_dry_run"
    ):
        return None

    if raw_value is None or not raw_value.strip():
        return {
            "export_value": "0",
            "require_complete_inputs": "false",
            "source": "generator_dry_run_default",
        }

    normalized = raw_value.strip().lower()
    true_values = {"1", "true", "yes", "on"}
    false_values = {"0", "false", "no", "off"}

    if normalized in true_values:
        export_value = "1"
        require_complete_inputs = "true"
    elif normalized in false_values:
        export_value = "0"
        require_complete_inputs = "false"
    else:
        raise RuntimeError(
            "PREPROCESS_REQUIRE_COMPLETE_INPUTS must be a boolean "
            f"value, got {raw_value!r}"
        )

    return {
        "export_value": export_value,
        "require_complete_inputs": require_complete_inputs,
        "source": "explicit_environment",
    }


# Preserve PREPROCESS_DRY_RUN as the historical launcher-preview flag.
LEGACY_LAUNCHER_DRY_RUN = env_flag(
    "PREPROCESS_DRY_RUN",
    False,
)

LAUNCHER_DRY_RUN = (
    env_flag(
        "PREPROCESS_LAUNCHER_DRY_RUN",
        False,
    )
    or LEGACY_LAUNCHER_DRY_RUN
)

GENERATOR_DRY_RUN = env_flag(
    "PREPROCESS_GENERATOR_DRY_RUN",
    False,
)

if LAUNCHER_DRY_RUN:
    EXECUTION_MODE = "launcher_preview"
elif GENERATOR_DRY_RUN:
    EXECUTION_MODE = "generator_dry_run"
else:
    EXECUTION_MODE = "real"

# Backward-compatible aggregate field for JSON summaries.
DRY_RUN = LAUNCHER_DRY_RUN or GENERATOR_DRY_RUN

GLIP_WITH_SAM_INPUT_POLICY = resolve_glip_with_sam_input_policy(
    stage=STAGE,
    execution_mode=EXECUTION_MODE,
    raw_value=os.environ.get("PREPROCESS_REQUIRE_COMPLETE_INPUTS"),
)

KEEP_SHARDS = os.environ.get("KEEP_PREPROCESS_SHARDS", "0") == "1"
ONLY_IMAGE = os.environ.get("ONLY_IMAGE", "").strip()
LIMIT_IMAGES = int(os.environ.get("LIMIT_IMAGES", "0"))
RTPT_INITIALS = os.environ.get("RTPT_INITIALS", "AH")

RUN_PREFIX = os.environ.get("RUN_PREFIX", f"{DATASET}_preprocess")
RUN_ID = os.environ.get("PREPROCESS_RUN_ID", "").strip()
if not RUN_ID:
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{os.getpid()}"

SUMMARY_DIR = Path(
    os.environ.get(
        "STAGE_SUMMARY_DIR",
        str(LOG_DIR / "stage_summaries"),
    )
).expanduser().resolve()
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
RUN_SUMMARY_PATH = SUMMARY_DIR / f"{STAGE}_{RUN_ID}.json"
LATEST_SUMMARY_PATH = SUMMARY_DIR / f"{STAGE}_latest.json"

WORK_ROOT = Path(
    os.environ.get(
        "PREPROCESS_WORK_ROOT",
        str(OUT_ROOT / ".preprocess_work"),
    )
).expanduser().resolve()
SHARD_ROOT = WORK_ROOT / RUN_ID / STAGE / "shards"
LOCK_PATH = OUT_ROOT / ".preprocess_locks" / f"{STAGE}.lock"
LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    memory_total_mb: int
    memory_free_mb: int
    memory_used_mb: int
    utilization_percent: int


@dataclass
class Worker:
    part: int
    gpu: int
    image_dir: Path
    image_count: int
    container_name: str
    log_path: Path
    command: list[str]
    process: subprocess.Popen[str] | None = None
    log_handle: Any = None
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    start_clock: float | None = None
    wall_clock_seconds: float | None = None
    exit_code: int | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_int(value: str, name: str, minimum: int | None = None) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def split_gpu_ids(value: str) -> list[int]:
    normalized = value.replace(",", " ").replace(";", " ")
    result: list[int] = []
    seen: set[int] = set()
    for token in normalized.split():
        gpu_id = parse_int(token, "GPU id", 0)
        if gpu_id not in seen:
            seen.add(gpu_id)
            result.append(gpu_id)
    return result


def query_gpus() -> list[GPUInfo]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "nvidia-smi was not found; set PREPROCESS_GPU_IDS explicitly only "
            "for dry-run testing, or run on a GPU host"
        ) from exc

    if completed.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {completed.stderr.strip()}")

    records: list[GPUInfo] = []
    for line_number, raw_line in enumerate(completed.stdout.splitlines(), 1):
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) != 6:
            raise RuntimeError(
                f"Unexpected nvidia-smi output at line {line_number}: {raw_line!r}"
            )
        records.append(
            GPUInfo(
                index=parse_int(parts[0], "GPU index", 0),
                name=parts[1],
                memory_total_mb=parse_int(parts[2], "GPU total memory", 0),
                memory_free_mb=parse_int(parts[3], "GPU free memory", 0),
                memory_used_mb=parse_int(parts[4], "GPU used memory", 0),
                utilization_percent=parse_int(parts[5], "GPU utilization", 0),
            )
        )

    if not records:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return records


def select_gpus() -> tuple[list[int], list[dict[str, Any]], str]:
    explicit = os.environ.get(
        "PREPROCESS_GPU_IDS",
        "",
    ).strip()

    configured = os.environ.get(
        "CONFIGURED_GPUS_TEXT",
        "",
    ).strip()

    requested_mode = os.environ.get(
        "GPU_SELECTION_MODE",
        "",
    ).strip().lower()

    # Selection precedence:
    #   1. PREPROCESS_GPU_IDS
    #   2. explicitly requested GPU_SELECTION_MODE
    #   3. configured GPUS value
    #   4. automatic discovery
    if requested_mode:
        mode = requested_mode
    elif configured:
        mode = "configured"
    else:
        mode = "auto"

    all_records: list[GPUInfo] = []
    if explicit:
        selected = split_gpu_ids(explicit)
        if not selected:
            raise RuntimeError("PREPROCESS_GPU_IDS did not contain any GPU ids")
        if not LAUNCHER_DRY_RUN:
            all_records = query_gpus()
            available = {record.index for record in all_records}
            invalid = [gpu for gpu in selected if gpu not in available]
            if invalid:
                raise RuntimeError(f"Requested GPUs do not exist: {invalid}")
        return selected, [record.__dict__ for record in all_records], "explicit"

    if mode == "configured":
        selected = split_gpu_ids(configured)
        if not selected:
            raise RuntimeError(
                "GPU_SELECTION_MODE=configured but the config defines no GPUS array"
            )
        if not LAUNCHER_DRY_RUN:
            all_records = query_gpus()
            available = {record.index for record in all_records}
            invalid = [gpu for gpu in selected if gpu not in available]
            if invalid:
                raise RuntimeError(f"Configured GPUs do not exist: {invalid}")
        return selected, [record.__dict__ for record in all_records], "configured"

    if mode != "auto":
        raise RuntimeError(
            "GPU_SELECTION_MODE must be one of: auto, configured; "
            "or set PREPROCESS_GPU_IDS"
        )

    all_records = query_gpus()
    stage_key = STAGE.upper()
    min_free = parse_int(
        os.environ.get(
            f"PREPROCESS_{stage_key}_MIN_FREE_MB",
            os.environ.get("PREPROCESS_MIN_FREE_MB", "12000"),
        ),
        "minimum free GPU memory",
        0,
    )
    max_util = parse_int(
        os.environ.get(
            f"PREPROCESS_{stage_key}_MAX_UTILIZATION",
            os.environ.get("PREPROCESS_MAX_UTILIZATION", "25"),
        ),
        "maximum GPU utilization",
        0,
    )
    excluded = set(split_gpu_ids(os.environ.get("PREPROCESS_EXCLUDE_GPUS", "")))
    max_gpus = parse_int(os.environ.get("PREPROCESS_MAX_GPUS", "0"), "PREPROCESS_MAX_GPUS", 0)

    eligible = [
        record
        for record in all_records
        if record.index not in excluded
        and record.memory_free_mb >= min_free
        and record.utilization_percent <= max_util
    ]
    eligible.sort(key=lambda record: (-record.memory_free_mb, record.index))
    if max_gpus > 0:
        eligible = eligible[:max_gpus]
    if not eligible:
        details = "; ".join(
            f"gpu={record.index},free={record.memory_free_mb}MB,util={record.utilization_percent}%"
            for record in all_records
        )
        raise RuntimeError(
            "No GPU satisfies the automatic selection thresholds "
            f"(min_free={min_free}MB, max_util={max_util}%). Observed: {details}"
        )
    return [record.index for record in eligible], [record.__dict__ for record in all_records], "auto"


def collect_images() -> list[Path]:
    if IMG_FLAT_DIR.is_symlink() or not IMG_FLAT_DIR.is_dir():
        raise RuntimeError(
            f"IMG_FLAT_DIR must be an existing real directory: {IMG_FLAT_DIR}"
        )
    images = sorted(
        [
            path
            for path in IMG_FLAT_DIR.iterdir()
            if path.is_file() or path.is_symlink()
        ],
        key=lambda path: path.name,
    )
    if ONLY_IMAGE:
        images = [path for path in images if path.name == ONLY_IMAGE]
        if not images:
            raise RuntimeError(
                f"ONLY_IMAGE={ONLY_IMAGE!r} was not found in {IMG_FLAT_DIR}"
            )
    if LIMIT_IMAGES > 0:
        images = images[:LIMIT_IMAGES]
    if not images:
        raise RuntimeError(f"No images selected from {IMG_FLAT_DIR}")
    for path in images:
        if not path.is_file():
            raise RuntimeError(f"Selected image is missing or not a file: {path}")
    return images


def create_shards(images: list[Path], shard_count: int) -> list[Path]:
    if SHARD_ROOT.exists():
        shutil.rmtree(SHARD_ROOT)
    SHARD_ROOT.mkdir(parents=True, exist_ok=False)
    shard_dirs = []
    for part in range(shard_count):
        shard_dir = SHARD_ROOT / f"part{part:03d}_of_{shard_count:03d}"
        shard_dir.mkdir(parents=True, exist_ok=False)
        shard_dirs.append(shard_dir)
    for index, image_path in enumerate(images):
        shard_dir = shard_dirs[index % shard_count]
        destination = shard_dir / image_path.name
        destination.symlink_to(image_path.resolve())
    return shard_dirs


def q(value: str | Path) -> str:
    return shlex.quote(str(value))



def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _split_volume_mount(value: str) -> tuple[str, str, str | None]:
    parts = value.split(":", 2)
    if len(parts) < 2:
        raise RuntimeError(f"Invalid Docker volume mount: {value!r}")
    mode = parts[2] if len(parts) == 3 else None
    return parts[0], parts[1], mode


def resolve_generator_dry_run_mount(
    *,
    execution_mode: str,
    script_dir: Path,
    config_path: Path,
    image_flat_dir: Path,
    out_root: Path,
    log_dir: Path,
    summary_dir: Path,
    work_root: Path,
    production_project_root: Path,
    existing_mount_values: tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    if execution_mode != "generator_dry_run":
        return None

    if existing_mount_values is None:
        existing_mount_values = (f"{HOST_HOME}:{CONTAINER_HOME}",)

    resolved_paths = {
        "script_dir": script_dir.expanduser().resolve(strict=False),
        "config_path": config_path.expanduser().resolve(strict=False),
        "image_flat_dir": image_flat_dir.expanduser().resolve(strict=False),
        "out_root": out_root.expanduser().resolve(strict=False),
        "log_dir": log_dir.expanduser().resolve(strict=False),
        "summary_dir": summary_dir.expanduser().resolve(strict=False),
        "work_root": work_root.expanduser().resolve(strict=False),
    }

    common_root = Path(
        os.path.commonpath(
            [str(path) for path in resolved_paths.values()]
        )
    ).resolve(strict=False)

    production_root = production_project_root.expanduser().resolve(
        strict=False
    )
    disallowed_roots = {
        Path("/").resolve(strict=False),
        Path("/tmp").resolve(strict=False),
        Path("/home").resolve(strict=False),
        HOST_HOME,
        production_root,
    }

    if common_root in disallowed_roots:
        raise RuntimeError(
            "Rejected generator-dry-run mount root: "
            f"{common_root}"
        )

    common_text = str(common_root)
    if ":" in common_text or "\n" in common_text or "\r" in common_text:
        raise RuntimeError(
            "Rejected unsafe generator-dry-run mount path: "
            f"{common_root}"
        )

    tmp_root = Path("/tmp").resolve(strict=False)
    if not _is_relative_to(common_root, tmp_root):
        raise RuntimeError(
            "Generator-dry-run mount must be inside /tmp: "
            f"{common_root}"
        )

    relative_parts = common_root.relative_to(tmp_root).parts
    if (
        len(relative_parts) != 3
        or not relative_parts[0].startswith("hifi_")
        or relative_parts[1] != "orchestration"
        or not relative_parts[2].startswith("relation_hifi_")
    ):
        raise RuntimeError(
            "Generator-dry-run mount is not an approved isolated "
            "pipeline run root: "
            f"{common_root}"
        )

    isolated_session_root = tmp_root / relative_parts[0]
    if common_root == isolated_session_root:
        raise RuntimeError(
            "Refusing to mount the whole isolated session root: "
            f"{common_root}"
        )

    required_markers = (
        common_root / "effective_source_overlay",
        common_root / "generator_dry_run_contract_fixtures",
    )
    missing_markers = [
        str(path) for path in required_markers if not path.is_dir()
    ]
    if missing_markers:
        raise RuntimeError(
            "Generator-dry-run mount root is missing required "
            f"pipeline markers: {missing_markers}"
        )

    outside_paths = {
        name: str(path)
        for name, path in resolved_paths.items()
        if not _is_relative_to(path, common_root)
    }
    if outside_paths:
        raise RuntimeError(
            "Generator-dry-run path escaped the approved run root: "
            f"{outside_paths}"
        )

    if (
        _is_relative_to(common_root, production_root)
        or _is_relative_to(production_root, common_root)
    ):
        raise RuntimeError(
            "Generator-dry-run mount conflicts with the production "
            f"project root: {common_root}"
        )

    mount_value = f"{common_root}:{common_root}"

    for existing_value in existing_mount_values:
        existing_host, existing_container, _ = _split_volume_mount(
            existing_value
        )
        if existing_value == mount_value:
            raise RuntimeError(
                "Duplicate generator-dry-run mount: "
                f"{mount_value}"
            )
        if (
            existing_host == str(common_root)
            or existing_container == str(common_root)
        ):
            raise RuntimeError(
                "Conflicting generator-dry-run mount: "
                f"{existing_value}"
            )

    contract_without_fingerprint: dict[str, Any] = {
        "activation_mode": "generator_dry_run",
        "host_path": str(common_root),
        "container_path": str(common_root),
        "docker_flag": "-v",
        "docker_value": mount_value,
        "access": "rw",
        "minimal_common_root": True,
        "source_and_fixture_marker_paths": [
            str(path) for path in required_markers
        ],
        "writable_reason": (
            "The minimal common isolated run root contains both the "
            "effective source/fixture paths and the temporary work, "
            "log, output, and summary paths that the model-free "
            "generator dry-run must write."
        ),
        "resolved_paths": {
            name: str(path)
            for name, path in sorted(resolved_paths.items())
        },
    }
    fingerprint_payload = json.dumps(
        contract_without_fingerprint,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return {
        **contract_without_fingerprint,
        "fingerprint_sha256": hashlib.sha256(
            fingerprint_payload
        ).hexdigest(),
    }


PRODUCTION_PROJECT_ROOT = Path(
    os.environ.get(
        "LOCKED_PRODUCTION_PROJECT_ROOT",
        os.environ.get(
            "HIFI_PIPELINE_WORKSPACE",
            str(REPO_ROOT),
        ),
    )
).expanduser().resolve(strict=False)

GENERATOR_DRY_RUN_MOUNT = resolve_generator_dry_run_mount(
    execution_mode=EXECUTION_MODE,
    script_dir=SCRIPT_DIR,
    config_path=CONFIG_PATH,
    image_flat_dir=IMG_FLAT_DIR,
    out_root=OUT_ROOT,
    log_dir=LOG_DIR,
    summary_dir=SUMMARY_DIR,
    work_root=WORK_ROOT,
    production_project_root=PRODUCTION_PROJECT_ROOT,
)


def container_command(stage: str, image_dir: Path) -> tuple[str, str, str]:
    common_exports = [
        f"export PREPROCESS_RUN_ID={q(RUN_ID)}",
        (
            "export PREPROCESS_GENERATOR_DRY_RUN="
            + ("1" if GENERATOR_DRY_RUN else "0")
        ),
        "export KMP_DUPLICATE_LIB_OK=TRUE",
        "export OMP_NUM_THREADS=1",
        "export MKL_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export ONLY_IMAGE=''",
        "export LIMIT_IMAGES=0",
        "export TOTAL_PARTS=1",
        "export CUR_PART=0",
    ]

    if stage == "sam":
        image = os.environ["DOCKER_SAM"]
        workdir = GENERATOR_DIR
        lines = common_exports + [
            f"export DATASET={q(DATASET)}",
            f"export PASCAL_IMAGES_DIR={q(image_dir)}",
            f"export SAM_OUT_DIR={q(os.environ['SAM_OUT_DIR'])}",
            f"export SAM_CHECKPOINT={q(os.environ['SAM_CHECKPOINT'])}",
            f"python {q(GENERATOR_DIR / 'generate_sam_raw.py')}",
        ]

    elif stage == "oneformer":
        image = os.environ["DOCKER_ONEFORMER"]
        workdir = Path("/workspace/OneFormer")
        lines = common_exports + [
            f"export DATASET={q(DATASET)}",
            f"export PASCAL_IMAGES_DIR={q(image_dir)}",
            f"export ONEFORMER_OUT_DIR={q(os.environ['ONEFORMER_OUT_DIR'])}",
            f"export ONEFORMER_CONFIG={q(os.environ['ONEFORMER_CONFIG'])}",
            f"export ONEFORMER_WEIGHTS={q(os.environ['ONEFORMER_WEIGHTS'])}",
            f"python {q(GENERATOR_DIR / 'generate_oneformer_raw.py')}",
        ]

    elif stage == "saliency":
        image = os.environ["DOCKER_HIFI"]
        workdir = Path(os.environ["SALIENCY_REPO"])
        lines = common_exports + [
            "export HOME=/tmp",
            f"export PYTHONPATH={q(os.environ['SALIENCY_REPO'])}:${{PYTHONPATH:-}}",
            f"python {q(GENERATOR_DIR / 'generate_saliency_raw.py')} "
            f"--input {q(image_dir)} "
            f"--output_dir {q(os.environ['SALIENCY_OUT_DIR'])} "
            f"--model_path {q(os.environ['SALIENCY_MODEL_PATH'])} "
            "--device cuda --total_parts 1 --cur_part 0",
        ]

    elif stage == "img_feats":
        image = os.environ["DOCKER_HIFI"]
        workdir = GENERATOR_DIR

        model_type = os.environ[
            "BLIP2_GLOBAL_MODEL_TYPE"
        ].strip()

        lines = common_exports + [
            f"export HOME={q(CONTAINER_HOME)}",
            f"export TORCH_HOME={q(CONTAINER_CACHE_ROOT / 'torch')}",
            f"export HF_HOME={q(CONTAINER_CACHE_ROOT / 'huggingface')}",
            f"export TRANSFORMERS_CACHE={q(CONTAINER_CACHE_ROOT / 'huggingface' / 'transformers')}",
            f"export PYTHONPATH={q(RUNTIME_PYTHONPATH)}:${{PYTHONPATH:-}}",
            f"export DATASET={q(DATASET)}",
            f"export PASCAL_IMAGES_DIR={q(image_dir)}",
            f"export GLOB_IMG_FEAT_DIR={q(os.environ['GLOB_IMG_FEAT_DIR'])}",
            f"export GLOBAL_IMG_FEAT_OUT_DIR={q(os.environ['GLOB_IMG_FEAT_DIR'])}",
            f"export BLIP2_GLOBAL_MODEL_TYPE={q(model_type)}",
        ]

        if model_type == "pretrain":
            lines += [
                "export BLIP2_REQUIRE_COMPAT_CHECKPOINT=0",
            ]
        else:
            checkpoint_text = os.environ.get(
                "BLIP2_VG_DENSE_CHECKPOINT",
                "",
            ).strip()

            if not checkpoint_text:
                raise RuntimeError(
                    "BLIP2_VG_DENSE_CHECKPOINT is required "
                    f"for BLIP2_GLOBAL_MODEL_TYPE={model_type!r}"
                )

            checkpoint_source = Path(checkpoint_text)

            compatibility_dir = Path(
                os.environ.get(
                    "BLIP2_COMPAT_DIR",
                    str(
                        Path(os.environ.get("LAVIS_OUTPUT_ROOT", str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "lavis_output")))
                        / "BLIP2"
                        / "Pretrain_vgdense"
                        / "20240211005"
                    ),
                )
            )

            compatibility_checkpoint = (
                compatibility_dir / "checkpoint_2.pth"
            )

            lines += [
                "export BLIP2_REQUIRE_COMPAT_CHECKPOINT=1",
                f"export BLIP2_COMPAT_CHECKPOINT={q(compatibility_checkpoint)}",
                f"test -f {q(checkpoint_source)}",
                f"mkdir -p {q(compatibility_dir)}",
                f"ln -sf {q(checkpoint_source)} {q(compatibility_checkpoint)}",
            ]

        lines += [
            f"python {q(GENERATOR_DIR / 'generate_global_img_feats.py')}",
        ]

    elif stage == "depth":
        image = os.environ["DOCKER_HIFI"]
        workdir = GENERATOR_DIR
        lines = common_exports + [
            f"export HOME={q(CONTAINER_HOME)}",
            f"export HF_HOME={q(CONTAINER_CACHE_ROOT / 'huggingface')}",
            f"export TRANSFORMERS_CACHE={q(CONTAINER_CACHE_ROOT / 'huggingface' / 'transformers')}",
            "export HF_HUB_OFFLINE=1",
            "export TRANSFORMERS_OFFLINE=1",
            f"export PYTHONPATH={q(RUNTIME_PYTHONPATH)}:${{PYTHONPATH:-}}",
            f"python {q(GENERATOR_DIR / 'generate_depth_maps.py')} "
            f"--dataset {q(DATASET)} "
            f"--image_dir {q(image_dir)} "
            f"--out_dir {q(os.environ['DEPTH_MAP_OUT_DIR'])} "
            f"--model {q(os.environ['DEPTH_MODEL'])} "
            "--device 0 --total_parts 1 --cur_part 0",
        ]

    elif stage == "glip_raw":
        image = os.environ["DOCKER_GLIP"]
        workdir = GENERATOR_DIR
        lines = common_exports + [
            f"export PYTHONPATH={q(RUNTIME_PYTHONPATH)}:${{PYTHONPATH:-}}",
            f"export DATASET={q(DATASET)}",
            f"export PASCAL_IMAGES_DIR={q(image_dir)}",
            f"export GLIP_RAW_OUT_DIR={q(os.environ['GLIP_RAW_OUT_DIR'])}",
            f"export CAPTION_MANIFEST={q(os.environ['CAPTION_MANIFEST'])}",
            f"export TEXT_HSG_JSONL={q(os.environ['TEXT_HSG_JSONL'])}",
            f"export TEXT_HSG_LIMIT_SOURCE_ROWS={q(os.environ.get('TEXT_HSG_LIMIT_SOURCE_ROWS', '0'))}",
            f"export RELATION_LIMIT_SOURCE_ROWS={q(os.environ.get('RELATION_LIMIT_SOURCE_ROWS', '0'))}",
            f"export GLIP_REPO={q(os.environ['GLIP_REPO'])}",
            f"export GLIP_CONFIG={q(os.environ['GLIP_CONFIG'])}",
            f"export GLIP_WEIGHT={q(os.environ['GLIP_WEIGHT'])}",
            f"export GLIP_CONFIDENCE_THRESHOLD={q(os.environ.get('GLIP_CONFIDENCE_THRESHOLD', '0.7'))}",
            f"export GLIP_POSTPROCESS_THRESHOLD={q(os.environ.get('GLIP_POSTPROCESS_THRESHOLD', '0.5'))}",
            f"python {q(GENERATOR_DIR / 'generate_glip_raw.py')}",
        ]

    elif stage == "glip_with_sam":
        image = os.environ["DOCKER_SAM"]
        workdir = GENERATOR_DIR
        lines = common_exports + [
            f"export PYTHONPATH={q(RUNTIME_PYTHONPATH)}:${{PYTHONPATH:-}}",
            f"export PASCAL_IMAGES_DIR={q(image_dir)}",
            f"export GLIP_RAW_DIR={q(os.environ['GLIP_RAW_OUT_DIR'])}",
            f"export GLIP_WITH_SAM_OUT_DIR={q(os.environ['GLIP_WITH_SAM_OUT_DIR'])}",
            f"export SAM_CHECKPOINT={q(os.environ['SAM_CHECKPOINT'])}",
            f"export GLIP_THR={q(os.environ.get('GLIP_THR', '0'))}",
        ]

        if GLIP_WITH_SAM_INPUT_POLICY is not None:
            lines.append(
                "export PREPROCESS_REQUIRE_COMPLETE_INPUTS="
                + q(
                    GLIP_WITH_SAM_INPUT_POLICY["export_value"]
                )
            )

        lines.append(
            f"python {q(GENERATOR_DIR / 'generate_glip_with_sam.py')}"
        )

    else:
        raise RuntimeError(f"Unsupported stage: {stage}")

    inner = "\n".join(["set -euo pipefail", *lines])
    return image, str(workdir), inner


def build_worker(part: int, gpu: int, image_dir: Path) -> Worker:
    image_count = sum(1 for _ in image_dir.iterdir())
    safe_run_id = "".join(character if character.isalnum() or character in "_.-" else "_" for character in RUN_ID)
    container_name = f"{RUN_PREFIX}_{STAGE}_{safe_run_id}_part{part:03d}"
    log_path = LOG_DIR / f"{STAGE}_{RUN_ID}_part{part:03d}_gpu{gpu}.log"
    docker_image, workdir, inner_command = container_command(STAGE, image_dir)
    mount_arguments = [
        "-v",
        f"{HOST_HOME}:{CONTAINER_HOME}",
    ]
    if GENERATOR_DRY_RUN_MOUNT is not None:
        mount_arguments.extend(
            [
                GENERATOR_DRY_RUN_MOUNT["docker_flag"],
                GENERATOR_DRY_RUN_MOUNT["docker_value"],
            ]
        )
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--gpus",
        f"device={gpu}",
        "--ipc=host",
        *mount_arguments,
        "-w",
        workdir,
        docker_image,
        "bash",
        "-lc",
        inner_command,
    ]
    return Worker(
        part=part,
        gpu=gpu,
        image_dir=image_dir,
        image_count=image_count,
        container_name=container_name,
        log_path=log_path,
        command=command,
    )


def worker_record(worker: Worker, include_command: bool = True) -> dict[str, Any]:
    record: dict[str, Any] = {
        "part": worker.part,
        "gpu": worker.gpu,
        "image_dir": str(worker.image_dir),
        "image_count": worker.image_count,
        "container_name": worker.container_name,
        "log_path": str(worker.log_path),
        "started_at_utc": worker.started_at_utc,
        "finished_at_utc": worker.finished_at_utc,
        "wall_clock_seconds": worker.wall_clock_seconds,
        "exit_code": worker.exit_code,
    }
    if include_command:
        command_text = shlex.join(worker.command)
        record["command"] = command_text
        if GENERATOR_DRY_RUN_MOUNT is not None:
            mounts = []
            index = 0
            while index < len(worker.command):
                token = worker.command[index]
                if token in {"-v", "--volume", "--mount"}:
                    if index + 1 >= len(worker.command):
                        raise RuntimeError(
                            "Docker mount flag has no value in worker command"
                        )
                    mounts.append(
                        {
                            "flag": token,
                            "value": worker.command[index + 1],
                        }
                    )
                    index += 2
                    continue
                index += 1
            record["mounts"] = mounts
            record["command_fingerprint_sha256"] = hashlib.sha256(
                command_text.encode("utf-8")
            ).hexdigest()
            record[
                "generator_dry_run_mount_fingerprint_sha256"
            ] = GENERATOR_DRY_RUN_MOUNT["fingerprint_sha256"]
    return record


start_clock = time.perf_counter()
summary: dict[str, Any] = {
    "schema_version": 1,
    "status": "running",
    "stage": STAGE,
    "dataset": DATASET,
    "run_id": RUN_ID,
    "execution_mode": EXECUTION_MODE,
    "dry_run": DRY_RUN,
    "launcher_dry_run": LAUNCHER_DRY_RUN,
    "generator_dry_run": GENERATOR_DRY_RUN,
    "config_path": str(CONFIG_PATH),
    "config_sha256": sha256_file(CONFIG_PATH),
    "script_path": str(SCRIPT_DIR / "run_stage.sh"),
    "image_flat_dir": str(IMG_FLAT_DIR),
    "work_root": str(WORK_ROOT),
    "shard_root": str(SHARD_ROOT),
    "lock_path": str(LOCK_PATH),
    "run_summary_path": str(RUN_SUMMARY_PATH),
    "latest_summary_path": str(LATEST_SUMMARY_PATH),
    "started_at_utc": utc_now(),
    "only_image": ONLY_IMAGE or None,
    "limit_images": LIMIT_IMAGES,
    "workers": [],
}

if GENERATOR_DRY_RUN_MOUNT is not None:
    summary["generator_dry_run_mount"] = GENERATOR_DRY_RUN_MOUNT

if GLIP_WITH_SAM_INPUT_POLICY is not None:
    summary["glip_with_sam_input_policy"] = (
        GLIP_WITH_SAM_INPUT_POLICY
    )

lock_handle = None
workers: list[Worker] = []
interrupted = False


def terminate_workers() -> None:
    for worker in workers:
        process = worker.process
        if process is not None and process.poll() is None:
            process.terminate()
    deadline = time.time() + 15
    for worker in workers:
        process = worker.process
        if process is not None and process.poll() is None:
            remaining = max(0.0, deadline - time.time())
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.kill()
    if shutil.which("docker"):
        for worker in workers:
            subprocess.run(
                ["docker", "rm", "-f", worker.container_name],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def handle_signal(signum: int, frame: Any) -> None:
    del frame
    global interrupted
    interrupted = True
    print(f"Received signal {signum}; terminating active shards", flush=True)
    terminate_workers()


signal.signal(signal.SIGINT, handle_signal)
signal.signal(signal.SIGTERM, handle_signal)

try:
    lock_handle = LOCK_PATH.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(
            f"Another {STAGE} preprocessing run holds the lock: {LOCK_PATH}"
        ) from exc

    gpu_ids, gpu_inventory, selection_mode = select_gpus()
    images = collect_images()
    shard_count = min(len(gpu_ids), len(images))
    if shard_count < 1:
        raise RuntimeError("No shards can be created")
    selected_gpus = gpu_ids[:shard_count]
    shard_dirs = create_shards(images, shard_count)
    workers = [
        build_worker(part, selected_gpus[part], shard_dirs[part])
        for part in range(shard_count)
    ]

    summary.update(
        {
            "gpu_selection_mode": selection_mode,
            "gpu_inventory": gpu_inventory,
            "selected_gpu_ids": selected_gpus,
            "configured_gpu_ids": split_gpu_ids(os.environ.get("CONFIGURED_GPUS_TEXT", "")),
            "configured_total_parts": os.environ.get("CONFIGURED_TOTAL_PARTS") or None,
            "selected_images": len(images),
            "shard_count": shard_count,
            "shard_image_counts": [worker.image_count for worker in workers],
            "workers": [worker_record(worker) for worker in workers],
        }
    )

    print(f"Stage: {STAGE}")
    print(f"Dataset: {DATASET}")
    print(f"Run ID: {RUN_ID}")
    print(f"GPU selection: {selection_mode} -> {selected_gpus}")
    print(f"Images: {len(images)}")
    print(f"Shards: {shard_count}")
    print(f"Shard root: {SHARD_ROOT}")
    print(f"Summary: {RUN_SUMMARY_PATH}")
    print(f"Execution mode: {EXECUTION_MODE}")
    print(
        "Dry-run flags: "
        f"launcher={LAUNCHER_DRY_RUN} "
        f"generator={GENERATOR_DRY_RUN}"
    )

    rtpt = RTPT(
        name_initials=RTPT_INITIALS,
        experiment_name=f"PRE_{STAGE}_{DATASET}",
        max_iterations=shard_count,
    )
    rtpt.start()

    if LAUNCHER_DRY_RUN:
        for completed, worker in enumerate(workers, 1):
            worker.started_at_utc = utc_now()
            worker.finished_at_utc = worker.started_at_utc
            worker.wall_clock_seconds = 0.0
            worker.exit_code = 0
            rtpt.step(
                subtitle=(
                    f"launcher preview shard "
                    f"{completed}/{shard_count}"
                )
            )
            print(
                f"[RTPT] {STAGE} shard {completed}/{shard_count} "
                f"gpu={worker.gpu} images={worker.image_count} "
                "launcher_preview=1",
                flush=True,
            )
        summary["status"] = "launcher_preview_passed"

    else:
        if shutil.which("docker") is None:
            raise RuntimeError("docker executable was not found")

        for worker in workers:
            worker.log_path.parent.mkdir(parents=True, exist_ok=True)
            worker.log_handle = worker.log_path.open("w", encoding="utf-8")
            worker.started_at_utc = utc_now()
            worker.start_clock = time.perf_counter()
            print(
                f"Launching part={worker.part} gpu={worker.gpu} "
                f"images={worker.image_count} container={worker.container_name}",
                flush=True,
            )
            worker.process = subprocess.Popen(
                worker.command,
                text=True,
                stdout=worker.log_handle,
                stderr=subprocess.STDOUT,
            )

        remaining = {worker.part: worker for worker in workers}
        completed_count = 0
        while remaining:
            if interrupted:
                raise KeyboardInterrupt("Stage interrupted")
            finished_parts = []
            for part, worker in remaining.items():
                assert worker.process is not None
                exit_code = worker.process.poll()
                if exit_code is None:
                    continue
                worker.exit_code = exit_code
                worker.finished_at_utc = utc_now()
                assert worker.start_clock is not None
                worker.wall_clock_seconds = round(
                    time.perf_counter() - worker.start_clock,
                    6,
                )
                if worker.log_handle is not None:
                    worker.log_handle.flush()
                    worker.log_handle.close()
                    worker.log_handle = None
                finished_parts.append(part)
                completed_count += 1
                rtpt.step(
                    subtitle=(
                        f"shard {completed_count}/{shard_count} "
                        f"gpu={worker.gpu} rc={exit_code}"
                    )
                )
                print(
                    f"[RTPT] {STAGE} shard {completed_count}/{shard_count} "
                    f"part={worker.part} gpu={worker.gpu} exit={exit_code} "
                    f"elapsed={worker.wall_clock_seconds:.2f}s",
                    flush=True,
                )
            for part in finished_parts:
                del remaining[part]
            if remaining:
                time.sleep(1.0)

        failed = [worker for worker in workers if worker.exit_code != 0]
        if failed:
            details = ", ".join(
                f"part={worker.part},gpu={worker.gpu},exit={worker.exit_code},log={worker.log_path}"
                for worker in failed
            )
            raise RuntimeError(f"{len(failed)} shard(s) failed: {details}")
        summary["status"] = (
            "generator_dry_run_passed"
            if GENERATOR_DRY_RUN
            else "passed"
        )

except BaseException as exc:
    summary["status"] = "failed"
    summary["error_type"] = type(exc).__name__
    summary["error"] = str(exc)
    terminate_workers()
    raise

finally:
    for worker in workers:
        if worker.log_handle is not None:
            worker.log_handle.close()
            worker.log_handle = None
    summary["workers"] = [worker_record(worker) for worker in workers]
    summary["finished_at_utc"] = utc_now()
    summary["wall_clock_seconds"] = round(time.perf_counter() - start_clock, 6)
    summary["successful_shards"] = sum(worker.exit_code == 0 for worker in workers)
    summary["failed_shards"] = sum(
        worker.exit_code is not None and worker.exit_code != 0 for worker in workers
    )
    atomic_write_json(RUN_SUMMARY_PATH, summary)
    atomic_write_json(LATEST_SUMMARY_PATH, summary)

    if not KEEP_SHARDS and SHARD_ROOT.exists():
        shutil.rmtree(SHARD_ROOT)
        parent = SHARD_ROOT.parent
        while parent != WORK_ROOT and parent.exists():
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    if lock_handle is not None:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        finally:
            lock_handle.close()

print(f"Stage status: {summary['status']}")
print(f"Wall clock: {summary['wall_clock_seconds']:.2f}s")
print(f"Run summary: {RUN_SUMMARY_PATH}")
print(f"Latest summary: {LATEST_SUMMARY_PATH}")
PY
