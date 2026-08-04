#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"
PROJECT_ROOT="$(cd -- "$STAGE_DIR/../../.." && pwd -P)"

CONFIG="${1:?Usage: run_text_hsg_stage.sh CONFIG.env}"

test -f "$CONFIG" || {
    echo "ERROR: configuration not found: $CONFIG" >&2
    exit 1
}

set -a
# shellcheck disable=SC1090
source "$CONFIG"
set +a

: "${DATASET:?DATASET is required}"
: "${CAPTION_MANIFEST:?CAPTION_MANIFEST is required}"
: "${TEXT_HSG_STAGE_DIR:?TEXT_HSG_STAGE_DIR is required}"
: "${TEXT_HSG_JSONL:?TEXT_HSG_JSONL is required}"

PIPELINE_MODE="${PIPELINE_MODE:-real}"
PIPELINE_FORCE="${PIPELINE_FORCE:-0}"

LOCKED_MODEL_NAME="Qwen/Qwen3-32B"
LOCKED_QWEN_NO_THINKING="1"
LOCKED_NORMALIZER_MODE="off"
LOCKED_NORMALIZER_MAX_NEW_TOKENS="1"
LOCKED_TORCH_DTYPE="bfloat16"
LOCKED_DEVICE_MAP="auto"
LOCKED_GPU_GROUPS="auto"
LOCKED_GPUS_PER_WORKER="4"
LOCKED_MAX_WORKERS="4"

REQUESTED_MODEL_NAME="${TEXT_HSG_MODEL_NAME:-$LOCKED_MODEL_NAME}"
REQUESTED_QWEN_NO_THINKING="${TEXT_HSG_QWEN_NO_THINKING:-$LOCKED_QWEN_NO_THINKING}"
REQUESTED_NORMALIZER_MODE="${TEXT_HSG_NORMALIZER_MODE:-$LOCKED_NORMALIZER_MODE}"
REQUESTED_TORCH_DTYPE="${TEXT_HSG_TORCH_DTYPE:-$LOCKED_TORCH_DTYPE}"
REQUESTED_DEVICE_MAP="${TEXT_HSG_DEVICE_MAP:-$LOCKED_DEVICE_MAP}"
REQUESTED_GPU_GROUPS="${TEXT_HSG_GPU_GROUPS:-$LOCKED_GPU_GROUPS}"
REQUESTED_GPUS_PER_WORKER="${TEXT_HSG_GPUS_PER_WORKER:-$LOCKED_GPUS_PER_WORKER}"
REQUESTED_MAX_WORKERS="${TEXT_HSG_MAX_WORKERS:-$LOCKED_MAX_WORKERS}"

if [[ "$REQUESTED_MODEL_NAME" != "$LOCKED_MODEL_NAME" ]]; then
    echo "ERROR: Stage 00 model is locked to $LOCKED_MODEL_NAME; requested $REQUESTED_MODEL_NAME" >&2
    exit 2
fi

if [[ "$REQUESTED_QWEN_NO_THINKING" != "$LOCKED_QWEN_NO_THINKING" ]]; then
    echo "ERROR: Stage 00 thinking must remain disabled." >&2
    exit 2
fi

if [[ "$REQUESTED_NORMALIZER_MODE" != "$LOCKED_NORMALIZER_MODE" ]]; then
    echo "ERROR: Stage 00 normalizer is locked off; requested $REQUESTED_NORMALIZER_MODE" >&2
    exit 2
fi

if [[ "$REQUESTED_TORCH_DTYPE" != "$LOCKED_TORCH_DTYPE" ]]; then
    echo "ERROR: Stage 00 dtype is locked to $LOCKED_TORCH_DTYPE." >&2
    exit 2
fi

if [[ "$REQUESTED_DEVICE_MAP" != "$LOCKED_DEVICE_MAP" ]]; then
    echo "ERROR: Stage 00 device map is locked to $LOCKED_DEVICE_MAP." >&2
    exit 2
fi

if [[ "$REQUESTED_GPU_GROUPS" != "$LOCKED_GPU_GROUPS" ]]; then
    echo "ERROR: Stage 00 production GPU grouping policy is locked to auto." >&2
    exit 2
fi

if [[ "$REQUESTED_GPUS_PER_WORKER" != "$LOCKED_GPUS_PER_WORKER" ]]; then
    echo "ERROR: Stage 00 requires exactly 4 GPUs per worker." >&2
    exit 2
fi

if [[ "$REQUESTED_MAX_WORKERS" != "$LOCKED_MAX_WORKERS" ]]; then
    echo "ERROR: Stage 00 maximum workers is locked to 4." >&2
    exit 2
fi

MODEL_NAME="$LOCKED_MODEL_NAME"
QWEN_NO_THINKING="$LOCKED_QWEN_NO_THINKING"
NORMALIZER_MODE="$LOCKED_NORMALIZER_MODE"
NORMALIZER_MAX_NEW_TOKENS="$LOCKED_NORMALIZER_MAX_NEW_TOKENS"
TORCH_DTYPE="$LOCKED_TORCH_DTYPE"
DEVICE_MAP="$LOCKED_DEVICE_MAP"
GPU_GROUPS="$LOCKED_GPU_GROUPS"
GPUS_PER_WORKER="$LOCKED_GPUS_PER_WORKER"
MAX_WORKERS="$LOCKED_MAX_WORKERS"

LIMIT_ROWS="${TEXT_HSG_LIMIT_SOURCE_ROWS:-0}"
NUM_SHARDS="${TEXT_HSG_NUM_SHARDS:-0}"
MAX_GPUS="${TEXT_HSG_MAX_GPUS:-0}"
INCLUDE_GPUS="${TEXT_HSG_INCLUDE_GPUS:-}"
MAX_RETRIES="${TEXT_HSG_MAX_RETRIES:-1}"
MIN_FREE_MIB="${TEXT_HSG_MIN_FREE_MIB:-20000}"
MAX_UTILIZATION="${TEXT_HSG_MAX_UTILIZATION:-10}"
LIVE_CHILD_LOGS="${PIPELINE_LIVE_CHILD_LOGS:-1}"

LOCKED_DOCKER_QWEN_TEXT="hifi-relcf:vlm-v3"
LOCKED_DOCKER_QWEN_TEXT_ID="sha256:5d365e4e2b2403f5f3ce4b96bfa8f77a77ccbda17cb9ecbc706e62ac9c6e1d23"
CONTAINER_PYTHON="/opt/conda/bin/python"
DOCKER_QWEN_TEXT="${DOCKER_QWEN_TEXT:-$LOCKED_DOCKER_QWEN_TEXT}"
DOCKER_QWEN_TEXT_ID="${DOCKER_QWEN_TEXT_ID:-$LOCKED_DOCKER_QWEN_TEXT_ID}"
QWEN_RUNTIME_OVERLAY="${QWEN_RUNTIME_OVERLAY:-$PROJECT_ROOT/scripts/runtime_overlays/qwen_text_py310}"

[[ "$DOCKER_QWEN_TEXT" == "$LOCKED_DOCKER_QWEN_TEXT" ]] || {
    echo "ERROR: Stage 00 Docker image is locked to $LOCKED_DOCKER_QWEN_TEXT; requested $DOCKER_QWEN_TEXT" >&2
    exit 2
}

[[ "$DOCKER_QWEN_TEXT_ID" == "$LOCKED_DOCKER_QWEN_TEXT_ID" ]] || {
    echo "ERROR: Stage 00 Docker image ID is locked to $LOCKED_DOCKER_QWEN_TEXT_ID." >&2
    exit 2
}

command -v docker >/dev/null 2>&1 || {
    echo "ERROR: docker is required for Stage 00." >&2
    exit 1
}

[[ -d "$QWEN_RUNTIME_OVERLAY/rtpt" ]] || {
    echo "ERROR: missing RTPT runtime overlay: $QWEN_RUNTIME_OVERLAY" >&2
    exit 1
}

ACTUAL_DOCKER_QWEN_TEXT_ID="$(
    docker image inspect "$DOCKER_QWEN_TEXT" --format '{{.Id}}'
)"

[[ "$ACTUAL_DOCKER_QWEN_TEXT_ID" == "$DOCKER_QWEN_TEXT_ID" ]] || {
    echo "ERROR: Stage 00 Docker image ID mismatch." >&2
    echo "Expected: $DOCKER_QWEN_TEXT_ID" >&2
    echo "Actual:   $ACTUAL_DOCKER_QWEN_TEXT_ID" >&2
    exit 1
}

INNER_CMD=(
    "$CONTAINER_PYTHON"
    "$STAGE_DIR/run_text_hsg_sharded.py"
    --generator "$STAGE_DIR/generate_text_hsg_qwen.py"
    --dataset-id "$DATASET"
    --manifest-jsonl "$CAPTION_MANIFEST"
    --output-dir "$TEXT_HSG_STAGE_DIR"
    --model-name "$MODEL_NAME"
    --torch-dtype "$TORCH_DTYPE"
    --device-map "$DEVICE_MAP"
    --gpu-groups "$GPU_GROUPS"
    --gpus-per-worker "$GPUS_PER_WORKER"
    --max-workers "$MAX_WORKERS"
    --min-free-mib "$MIN_FREE_MIB"
    --max-utilization "$MAX_UTILIZATION"
    --limit-source-rows "$LIMIT_ROWS"
    --num-shards "$NUM_SHARDS"
    --max-gpus "$MAX_GPUS"
    --max-retries "$MAX_RETRIES"
    --normalizer-mode "$NORMALIZER_MODE"
    --normalizer-max-new-tokens "$NORMALIZER_MAX_NEW_TOKENS"
)

if [[ -n "$INCLUDE_GPUS" ]]; then
    INNER_CMD+=(--include-gpus "$INCLUDE_GPUS")
fi

if [[ "$QWEN_NO_THINKING" == "1" ]]; then
    INNER_CMD+=(--qwen-no-thinking)
fi

case "$PIPELINE_MODE" in
    preview|real)
        if [[ "$PIPELINE_FORCE" == "1" ]]; then
            INNER_CMD+=(--force)
        else
            INNER_CMD+=(--force-invalid-shards)
        fi
        ;;
    generator_dry_run)
        # Dry-run must not delete or invalidate any existing shard.
        INNER_CMD+=(--dry-run)
        ;;
    *)
        echo "ERROR: unsupported Stage 00 PIPELINE_MODE=$PIPELINE_MODE" >&2
        echo "Allowed modes: preview, generator_dry_run, real" >&2
        exit 2
        ;;
esac

HOST_HOME="${HIFI_HOST_HOME:-$HOME}"
CONTAINER_HOME="${HIFI_CONTAINER_HOME:-$HOST_HOME}"
HOST_CACHE_ROOT="${HIFI_CACHE_ROOT:-$HOST_HOME/.cache}"
CONTAINER_CACHE_ROOT="${HIFI_CONTAINER_CACHE_ROOT:-$CONTAINER_HOME/.cache}"
DOCKER_MOUNTS=(-v "$HOST_HOME:$CONTAINER_HOME")
if [[ "$PROJECT_ROOT" != "$HOST_HOME" && "$PROJECT_ROOT" != "$HOST_HOME"/* ]]; then
    DOCKER_MOUNTS+=(-v "$PROJECT_ROOT:$PROJECT_ROOT")
fi

DOCKER_BASE=(
    docker run --rm
    --gpus all
    --ipc=host
    --workdir "$PROJECT_ROOT"
    --entrypoint /bin/bash
    "${DOCKER_MOUNTS[@]}"
    -e "HOME=$CONTAINER_HOME"
    -e "HF_HOME=$CONTAINER_CACHE_ROOT/huggingface"
    -e TRANSFORMERS_OFFLINE=1
    -e HF_HUB_OFFLINE=1
    -e "PYTHONPATH=$QWEN_RUNTIME_OVERLAY"
    "$DOCKER_QWEN_TEXT"
)

CMD=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${INNER_CMD[@]}"
)

echo "============================================================"
echo "STAGE 00 — TEXT HSG"
echo "============================================================"
echo "Dataset:       $DATASET"
echo "Manifest:      $CAPTION_MANIFEST"
echo "Output root:   $TEXT_HSG_STAGE_DIR"
echo "Stable output: $TEXT_HSG_JSONL"
echo "Mode:          $PIPELINE_MODE"
echo "No thinking:   $QWEN_NO_THINKING"
echo "Normalizer:    $NORMALIZER_MODE"
echo "Normalizer max tokens: $NORMALIZER_MAX_NEW_TOKENS"
echo "Torch dtype:    $TORCH_DTYPE"
echo "Device map:     $DEVICE_MAP"
echo "GPU groups:     $GPU_GROUPS"
echo "GPUs/worker:    $GPUS_PER_WORKER"
echo "Max workers:    $MAX_WORKERS"
echo "Live logs:     $LIVE_CHILD_LOGS"
echo "Docker image:  $DOCKER_QWEN_TEXT"
echo "Docker ID:     $ACTUAL_DOCKER_QWEN_TEXT_ID"
echo "Container Python: $CONTAINER_PYTHON"
echo "RTPT overlay:  $QWEN_RUNTIME_OVERLAY"
echo

case "$PIPELINE_MODE" in
    preview)
        printf 'COMMAND: '
        printf '%q ' "${CMD[@]}"
        printf '\n'
        exit 0
        ;;
    generator_dry_run)
        printf 'COMMAND: '
        printf '%q ' "${CMD[@]}"
        printf '\n'
        "${CMD[@]}"
        echo
        echo "STAGE 00 GENERATOR DRY RUN COMPLETE"
        echo "runtime_initialized=false"
        echo "model_initialized=false"
        echo "generated_outputs=0"
        exit 0
        ;;
    real)
        ;;
esac

TAIL_PID=""

cleanup_live_tail() {
    if [[ -n "${TAIL_PID:-}" ]]; then
        kill "$TAIL_PID" 2>/dev/null || true
        wait "$TAIL_PID" 2>/dev/null || true
    fi
}

trap cleanup_live_tail EXIT INT TERM

"${CMD[@]}" &
LAUNCHER_PID=$!

if [[ "$LIVE_CHILD_LOGS" == "1" ]]; then
    SHARD_LOG_DIR="$TEXT_HSG_STAGE_DIR/shards"

    echo "[live logs] Waiting for Stage 00 shard log..."

    while kill -0 "$LAUNCHER_PID" 2>/dev/null; do
        if compgen -G "$SHARD_LOG_DIR/hsg_shard*.log"             >/dev/null
        then
            echo "[live logs] Streaming Stage 00 generator log(s):"
            printf '  %s\n' "$SHARD_LOG_DIR"/hsg_shard*.log

            tail -n 0 -F                 "$SHARD_LOG_DIR"/hsg_shard*.log &
            TAIL_PID=$!
            break
        fi

        sleep 1
    done
fi

set +e
wait "$LAUNCHER_PID"
LAUNCHER_RC=$?
set -e

cleanup_live_tail
TAIL_PID=""

if [[ "$LAUNCHER_RC" -ne 0 ]]; then
    echo "ERROR: Stage 00 launcher failed with exit code $LAUNCHER_RC" >&2
    exit "$LAUNCHER_RC"
fi

STAGE_SUMMARY="$TEXT_HSG_STAGE_DIR/stage_summary.json"
test -f "$STAGE_SUMMARY"

SOURCE_OUTPUT="$(
python - "$STAGE_SUMMARY" "$TEXT_HSG_STAGE_DIR" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

summary_path = Path(sys.argv[1])
stage_root = Path(sys.argv[2])

summary = json.loads(summary_path.read_text(encoding="utf-8"))

status = summary.get("status")
if status not in {"complete", "passed", "validated_complete"}:
    raise SystemExit(
        f"Unexpected text-HSG stage status: {status!r}"
    )


def walk(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)
    elif isinstance(value, str):
        yield value


candidates = []

for raw_value in walk(summary.get("outputs", summary)):
    path = Path(raw_value)

    if (
        path.suffix == ".jsonl"
        and path.is_file()
        and "audit" not in path.name.lower()
        and "failure" not in path.name.lower()
    ):
        candidates.append(path.resolve())

if not candidates:
    merged_dir = stage_root / "merged"

    if merged_dir.is_dir():
        candidates = sorted(
            path.resolve()
            for path in merged_dir.glob("*.jsonl")
            if "audit" not in path.name.lower()
            and "failure" not in path.name.lower()
        )

candidates = sorted(set(candidates))

if len(candidates) != 1:
    raise SystemExit(
        "Could not uniquely identify merged text-HSG JSONL. "
        f"Candidates: {[str(path) for path in candidates]}"
    )

print(candidates[0])
PY
)"

test -f "$SOURCE_OUTPUT"

mkdir -p "$(dirname "$TEXT_HSG_JSONL")"

TMP_OUTPUT="${TEXT_HSG_JSONL}.tmp.$$"

cp --reflink=auto "$SOURCE_OUTPUT" "$TMP_OUTPUT"
mv -f "$TMP_OUTPUT" "$TEXT_HSG_JSONL"

printf '%s\n' "$SOURCE_OUTPUT" \
    > "${TEXT_HSG_JSONL}.source_path.txt"

python - "$CAPTION_MANIFEST" "$TEXT_HSG_JSONL" "$LIMIT_ROWS" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
hsg_path = Path(sys.argv[2])
limit_rows = int(sys.argv[3])

if limit_rows < 0:
    raise ValueError(
        "TEXT_HSG_LIMIT_SOURCE_ROWS must be non-negative"
    )

captions = []

with manifest_path.open("r", encoding="utf-8") as handle:
    for raw_line in handle:
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        captions.append(" ".join(str(row["caption"]).split()))
        if limit_rows > 0 and len(captions) >= limit_rows:
            break

hsg = {}

with hsg_path.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, 1):
        if not raw_line.strip():
            continue

        row = json.loads(raw_line)

        if not isinstance(row, dict) or len(row) != 1:
            raise RuntimeError(
                f"Invalid HSG record at line {line_number}"
            )

        caption, value = next(iter(row.items()))
        hsg[" ".join(caption.split())] = value

missing = [
    caption for caption in captions
    if caption not in hsg
]

if missing:
    raise RuntimeError(
        f"Generated HSG lacks {len(missing)} manifest captions: "
        f"{missing[:3]}"
    )

print("Text-HSG coverage: PASS")
print("Manifest rows:", len(captions))
print("HSG records:", len(hsg))
PY

echo
echo "STAGE 00 COMPLETE"
echo "Stable text-HSG output: $TEXT_HSG_JSONL"
