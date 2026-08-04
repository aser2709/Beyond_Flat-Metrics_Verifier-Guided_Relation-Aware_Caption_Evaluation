#!/usr/bin/env bash
set -euo pipefail

STAGE_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"
PROJECT_ROOT="$(cd -- "$STAGE_DIR/../../.." && pwd -P)"

CONFIG="${1:?Usage: run_relation_extraction_stage.sh CONFIG.env}"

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
: "${TEXT_HSG_JSONL:?TEXT_HSG_JSONL is required}"
: "${RELATION_OUTPUT_DIR:?RELATION_OUTPUT_DIR is required}"

PIPELINE_MODE="${PIPELINE_MODE:-real}"
PIPELINE_FORCE="${PIPELINE_FORCE:-0}"

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: unsupported Stage 01 PIPELINE_MODE=$PIPELINE_MODE" >&2
        echo "Allowed modes: preview, generator_dry_run, real" >&2
        exit 2
        ;;
esac

MODEL_NAME="${RELATION_MODEL_NAME:-Qwen/Qwen3-8B}"
LIMIT_ROWS="${RELATION_LIMIT_SOURCE_ROWS:-0}"
NUM_SHARDS="${RELATION_NUM_SHARDS:-0}"
GPU_GROUPS="${RELATION_GPU_GROUPS:-auto}"
MAX_WORKERS="${RELATION_MAX_WORKERS:-0}"
MAX_RETRIES="${RELATION_MAX_RETRIES:-1}"

LOCKED_DOCKER_QWEN_TEXT="hifi-relcf:vlm-v3"
LOCKED_DOCKER_QWEN_TEXT_ID="sha256:5d365e4e2b2403f5f3ce4b96bfa8f77a77ccbda17cb9ecbc706e62ac9c6e1d23"
CONTAINER_PYTHON="/opt/conda/bin/python"
DOCKER_QWEN_TEXT="${DOCKER_QWEN_TEXT:-$LOCKED_DOCKER_QWEN_TEXT}"
DOCKER_QWEN_TEXT_ID="${DOCKER_QWEN_TEXT_ID:-$LOCKED_DOCKER_QWEN_TEXT_ID}"
QWEN_RUNTIME_OVERLAY="${QWEN_RUNTIME_OVERLAY:-$PROJECT_ROOT/scripts/runtime_overlays/qwen_text_py310}"

[[ "$DOCKER_QWEN_TEXT" == "$LOCKED_DOCKER_QWEN_TEXT" ]] || {
    echo "ERROR: Stage 01 Docker image is locked to $LOCKED_DOCKER_QWEN_TEXT; requested $DOCKER_QWEN_TEXT" >&2
    exit 2
}

[[ "$DOCKER_QWEN_TEXT_ID" == "$LOCKED_DOCKER_QWEN_TEXT_ID" ]] || {
    echo "ERROR: Stage 01 Docker image ID is locked to $LOCKED_DOCKER_QWEN_TEXT_ID." >&2
    exit 2
}

command -v docker >/dev/null 2>&1 || {
    echo "ERROR: docker is required for Stage 01." >&2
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
    echo "ERROR: Stage 01 Docker image ID mismatch." >&2
    echo "Expected: $DOCKER_QWEN_TEXT_ID" >&2
    echo "Actual:   $ACTUAL_DOCKER_QWEN_TEXT_ID" >&2
    exit 1
}

CAPTION_PREFIX="${RELATION_CAPTION_ID_PREFIX:-$DATASET}"
RELATION_PREFIX="${RELATION_ID_PREFIX:-${DATASET}_rel_}"

EXTRACT_CMD=(
    "$CONTAINER_PYTHON"
    "$STAGE_DIR/run_relation_extraction_sharded.py"
    --dataset_id "$DATASET"
    --manifest_jsonl "$CAPTION_MANIFEST"
    --gpt_txt "$TEXT_HSG_JSONL"
    --output_dir "$RELATION_OUTPUT_DIR"
    --model_name "$MODEL_NAME"
    --caption_id_prefix "$CAPTION_PREFIX"
    --relation_id_prefix "$RELATION_PREFIX"
    --limit_source_rows "$LIMIT_ROWS"
    --num_shards "$NUM_SHARDS"
    --gpu_groups "$GPU_GROUPS"
    --max_workers "$MAX_WORKERS"
    --max_retries "$MAX_RETRIES"
)

MERGE_CMD=(
    "$CONTAINER_PYTHON"
    "$STAGE_DIR/merge_relation_extraction_shards.py"
    --run_dir "$RELATION_OUTPUT_DIR"
)

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    EXTRACT_CMD+=(--dry_run)
elif [[ "$PIPELINE_FORCE" == "1" ]]; then
    EXTRACT_CMD+=(--force)
    MERGE_CMD+=(--force)
elif [[ -f "$RELATION_OUTPUT_DIR/run_config.json" ]]; then
    EXTRACT_CMD+=(--resume)
    MERGE_CMD+=(--resume)
else
    MERGE_CMD+=(--resume)
fi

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

EXTRACT_DOCKER_CMD=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${EXTRACT_CMD[@]}"
)

MERGE_DOCKER_CMD=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${MERGE_CMD[@]}"
)

echo "============================================================"
echo "STAGE 01 — RELATION EXTRACTION AND MERGE"
echo "============================================================"
echo "Dataset:       $DATASET"
echo "Manifest:      $CAPTION_MANIFEST"
echo "Text HSG:      $TEXT_HSG_JSONL"
echo "Output root:   $RELATION_OUTPUT_DIR"
echo "Mode:          $PIPELINE_MODE"
echo "Docker image:  $DOCKER_QWEN_TEXT"
echo "Docker ID:     $ACTUAL_DOCKER_QWEN_TEXT_ID"
echo "Container Python: $CONTAINER_PYTHON"
echo "RTPT overlay:  $QWEN_RUNTIME_OVERLAY"
echo

case "$PIPELINE_MODE" in
    preview)
        printf 'EXTRACTION COMMAND: '
        printf '%q ' "${EXTRACT_DOCKER_CMD[@]}"
        printf '\n'

        printf 'MERGE COMMAND: '
        printf '%q ' "${MERGE_DOCKER_CMD[@]}"
        printf '\n'

        echo "STAGE01_PREVIEW_STATUS=passed"
        exit 0
        ;;
    generator_dry_run)
        test -f "$CAPTION_MANIFEST"
        test -f "$TEXT_HSG_JSONL"

        printf 'EXTRACTION DRY-RUN COMMAND: '
        printf '%q ' "${EXTRACT_DOCKER_CMD[@]}"
        printf '\n'

        "${EXTRACT_DOCKER_CMD[@]}"

        echo "runtime_initialized=false"
        echo "model_initialized=false"
        echo "inference_started=false"
        echo "generated_outputs=0"
        echo "STAGE01_GENERATOR_DRY_RUN_STATUS=passed"
        exit 0
        ;;
    real)
        ;;
esac

test -f "$TEXT_HSG_JSONL"

"${EXTRACT_DOCKER_CMD[@]}"
"${MERGE_DOCKER_CMD[@]}"

MERGED_RELATIONS="$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.jsonl"
MERGED_AUDIT="$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.raw_audit.jsonl"
MERGE_SUMMARY="$RELATION_OUTPUT_DIR/merged/${DATASET}_relation_merge.summary.json"

test -f "$MERGED_RELATIONS"
test -f "$MERGED_AUDIT"
test -f "$MERGE_SUMMARY"

python - "$MERGE_SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
summary = json.loads(path.read_text(encoding="utf-8"))

assert summary["status"] == "complete"

counts = summary["counts"]
timing = summary["timing"]

assert timing["processed_shards"] \
    == timing["expected_shards"]

assert counts["num_shards"] \
    == timing["expected_shards"]

assert counts["raw_audit_rows"] \
    == counts["active_manifest_rows"]

assert counts["missing_hsg_rows"] == 0

print("Relation merge validation: PASS")
print(json.dumps({
    "counts": counts,
    "timing": timing,
}, indent=2))
PY

echo
echo "STAGE 01 COMPLETE"
echo "Relations: $MERGED_RELATIONS"
echo "Audit:     $MERGED_AUDIT"
