#!/usr/bin/env bash
set -Eeuo pipefail
umask 022

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
cd "$PROJECT_ROOT"

LOCKED_CONTAINER_PYTHON="/opt/conda/bin/python"
HOST_PYTHON="${STAGE06_HOST_PYTHON:-python3}"
PYTHON="$LOCKED_CONTAINER_PYTHON"
LOCKED_DOCKER_QWEN_VLM="hifi-relcf:qwen3vl-v3"
LOCKED_DOCKER_QWEN_VLM_ID="sha256:117e640aae0f6bd0dc1e5b521254ca16575fc77e8b2865d25d74b53d4ba94999"
DOCKER_QWEN_VLM="${DOCKER_QWEN_VLM:-$LOCKED_DOCKER_QWEN_VLM}"
DOCKER_QWEN_VLM_ID="${DOCKER_QWEN_VLM_ID:-$LOCKED_DOCKER_QWEN_VLM_ID}"
CORE="$SCRIPT_DIR/relcf_19_qwen3vl32b_exact_relation_consistency.py"
LAUNCHER="$SCRIPT_DIR/run_qwen_verifier_sharded.py"
VALIDATOR="$SCRIPT_DIR/validate_qwen_verifier_outputs.py"
PREPARER="$SCRIPT_DIR/prepare_stage06_top10_input.py"

LOCKED_MODEL_NAME="Qwen/Qwen3-VL-32B-Instruct"
LOCKED_STRICT_RULE_VERSION="strict_yes_gt_no_with_entity_identity_gate_and_full_image_fallback_v3"

SOURCE_INPUT_JSONL=""
INPUT_JSONL=""
OUTPUT_DIR=""
GPU_GROUPS="${STAGE06_GPU_GROUPS:-auto}"
GPUS_PER_WORKER="${STAGE06_GPUS_PER_WORKER:-4}"
MAX_WORKERS="${STAGE06_MAX_WORKERS:-3}"
MAX_NEW="${STAGE06_MAX_PASS1_NEW_TOKENS:-768}"
MAX_HISTORY="${STAGE06_MAX_PASS1_HISTORY_TOKENS:-768}"
MAX_RETRIES="${STAGE06_MAX_RETRIES:-1}"
WAIT_GPUS="${STAGE06_WAIT_FOR_GPUS_SECONDS:-0}"
MODEL_NAME="${STAGE06_MODEL_NAME:-$LOCKED_MODEL_NAME}"
STRICT_RULE_VERSION="${STAGE06_STRICT_RULE_VERSION:-$LOCKED_STRICT_RULE_VERSION}"
MAX_CANDIDATES_PER_RELATION="${STAGE06_MAX_CANDIDATES_PER_RELATION:-10}"
STOP_AFTER_YES="${STAGE06_STOP_AFTER_YES:-5}"
MIN_CROP_SIDE_PX="${STAGE05_MIN_CROP_SIDE_PX:-96}"
PIPELINE_MODE="${PIPELINE_MODE:-real}"
RESUME="${PIPELINE_RESUME:-0}"
FORCE="${PIPELINE_FORCE:-0}"
CONFIG_MODE=0
CONFIG_PATH=""

usage() {
    cat <<'EOF'
Usage:
  Common CONFIG.env mode:
    run_qwen_verifier_stage.sh CONFIG.env

  Legacy CLI mode:
    run_qwen_verifier_stage.sh --input-jsonl PATH --output-dir DIR [options]

Options:
  --gpu-groups auto|GROUPS
  --gpus-per-worker N
  --max-workers N
  --max-pass1-new-tokens N
  --max-pass1-history-tokens N
  --max-retries N
  --wait-for-gpus-seconds N
  --max-candidates-per-relation 10
  --stop-after-yes 5
  --resume
  --force

Common-config variables:
  STAGE06_INPUT_JSONL
  STAGE06_OUTPUT_DIR
  STAGE06_MAX_CANDIDATES_PER_RELATION=10
  STAGE06_STOP_AFTER_YES=5
  PIPELINE_MODE=preview|generator_dry_run|real
  PIPELINE_RESUME=0|1
  PIPELINE_FORCE=0|1
EOF
}

if (($# == 1)) && [[ -f "$1" ]]; then
    CONFIG_MODE=1
    CONFIG_PATH="$(readlink -f "$1")"

    set -a
    # shellcheck disable=SC1090
    source "$CONFIG_PATH"
    set +a

    SOURCE_INPUT_JSONL="${STAGE06_INPUT_JSONL:-${STAGE05_OUTPUT_ROOT:-}/canonical_verifier_input.jsonl}"
    OUTPUT_DIR="${STAGE06_OUTPUT_DIR:-}"
    CONFIGURED_STAGE06_PYTHON="${STAGE06_PYTHON:-}"
    GPU_GROUPS="${STAGE06_GPU_GROUPS:-$GPU_GROUPS}"
    GPUS_PER_WORKER="${STAGE06_GPUS_PER_WORKER:-$GPUS_PER_WORKER}"
    MAX_WORKERS="${STAGE06_MAX_WORKERS:-$MAX_WORKERS}"
    MAX_NEW="${STAGE06_MAX_PASS1_NEW_TOKENS:-$MAX_NEW}"
    MAX_HISTORY="${STAGE06_MAX_PASS1_HISTORY_TOKENS:-$MAX_HISTORY}"
    MAX_RETRIES="${STAGE06_MAX_RETRIES:-$MAX_RETRIES}"
    WAIT_GPUS="${STAGE06_WAIT_FOR_GPUS_SECONDS:-$WAIT_GPUS}"
    MODEL_NAME="${STAGE06_MODEL_NAME:-$MODEL_NAME}"
    STRICT_RULE_VERSION="${STAGE06_STRICT_RULE_VERSION:-$STRICT_RULE_VERSION}"
    MAX_CANDIDATES_PER_RELATION="${STAGE06_MAX_CANDIDATES_PER_RELATION:-$MAX_CANDIDATES_PER_RELATION}"
    STOP_AFTER_YES="${STAGE06_STOP_AFTER_YES:-$STOP_AFTER_YES}"
    MIN_CROP_SIDE_PX="${STAGE05_MIN_CROP_SIDE_PX:-$MIN_CROP_SIDE_PX}"
    PIPELINE_MODE="${PIPELINE_MODE:-real}"
    RESUME="${PIPELINE_RESUME:-0}"
    FORCE="${PIPELINE_FORCE:-0}"
else
    PIPELINE_MODE="real"
    RESUME=0
    FORCE=0

    while (($#)); do
        case "$1" in
            --input-jsonl) SOURCE_INPUT_JSONL="${2:-}"; shift 2 ;;
            --output-dir) OUTPUT_DIR="${2:-}"; shift 2 ;;
            --gpu-groups) GPU_GROUPS="${2:-}"; shift 2 ;;
            --gpus-per-worker) GPUS_PER_WORKER="${2:-}"; shift 2 ;;
            --max-workers) MAX_WORKERS="${2:-}"; shift 2 ;;
            --max-pass1-new-tokens) MAX_NEW="${2:-}"; shift 2 ;;
            --max-pass1-history-tokens) MAX_HISTORY="${2:-}"; shift 2 ;;
            --max-retries) MAX_RETRIES="${2:-}"; shift 2 ;;
            --wait-for-gpus-seconds) WAIT_GPUS="${2:-}"; shift 2 ;;
            --max-candidates-per-relation) MAX_CANDIDATES_PER_RELATION="${2:-}"; shift 2 ;;
            --stop-after-yes) STOP_AFTER_YES="${2:-}"; shift 2 ;;
            --min-crop-side-px) MIN_CROP_SIDE_PX="${2:-}"; shift 2 ;;
            --resume) RESUME=1; shift ;;
            --force) FORCE=1; shift ;;
            -h|--help) usage; exit 0 ;;
            *)
                echo "Unknown argument: $1" >&2
                usage >&2
                exit 2
                ;;
        esac
    done
fi

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: unsupported Stage 06 PIPELINE_MODE=$PIPELINE_MODE" >&2
        exit 2
        ;;
esac

[[ "$MODEL_NAME" == "$LOCKED_MODEL_NAME" ]] || {
    echo "ERROR: Stage 06 model is locked to $LOCKED_MODEL_NAME; requested $MODEL_NAME" >&2
    exit 2
}

[[ "$STRICT_RULE_VERSION" == "$LOCKED_STRICT_RULE_VERSION" ]] || {
    echo "ERROR: Stage 06 strict rule is locked to $LOCKED_STRICT_RULE_VERSION; requested $STRICT_RULE_VERSION" >&2
    exit 2
}

[[ "$MAX_CANDIDATES_PER_RELATION" == "10" ]] || {
    echo "ERROR: Stage 06 maximum candidates per relation is locked to 10." >&2
    exit 2
}

[[ "$MIN_CROP_SIDE_PX" == "96" ]] || {
    echo "ERROR: Stage 06 minimum crop side is locked to 96 pixels." >&2
    exit 2
}

[[ "$STOP_AFTER_YES" == "5" ]] || {
    echo "ERROR: Stage 06 early-stop YES count is locked to 5." >&2
    exit 2
}

[[ "$DOCKER_QWEN_VLM" == "$LOCKED_DOCKER_QWEN_VLM" ]] || {
    echo "ERROR: Stage 06 Docker image is locked to $LOCKED_DOCKER_QWEN_VLM; requested $DOCKER_QWEN_VLM" >&2
    exit 2
}

[[ "$DOCKER_QWEN_VLM_ID" == "$LOCKED_DOCKER_QWEN_VLM_ID" ]] || {
    echo "ERROR: Stage 06 Docker image ID is locked to $LOCKED_DOCKER_QWEN_VLM_ID." >&2
    exit 2
}

command -v docker >/dev/null 2>&1 || {
    echo "ERROR: docker is required for Stage 06." >&2
    exit 1
}

command -v "$HOST_PYTHON" >/dev/null 2>&1 || {
    echo "ERROR: host summary Python is unavailable: $HOST_PYTHON" >&2
    exit 1
}

ACTUAL_DOCKER_QWEN_VLM_ID="$(
    docker image inspect "$DOCKER_QWEN_VLM" --format '{{.Id}}'
)"

[[ "$ACTUAL_DOCKER_QWEN_VLM_ID" == "$DOCKER_QWEN_VLM_ID" ]] || {
    echo "ERROR: Stage 06 Docker image ID mismatch." >&2
    echo "Expected: $DOCKER_QWEN_VLM_ID" >&2
    echo "Actual:   $ACTUAL_DOCKER_QWEN_VLM_ID" >&2
    exit 1
}

[[ -n "$SOURCE_INPUT_JSONL" && -n "$OUTPUT_DIR" ]] || {
    usage >&2
    exit 2
}

for file in "$CORE" "$LAUNCHER" "$VALIDATOR" "$PREPARER"; do
    [[ -e "$file" ]] || {
        echo "Missing Stage 06 dependency: $file" >&2
        exit 1
    }
done

SOURCE_INPUT_JSONL="$(readlink -m "$SOURCE_INPUT_JSONL")"
OUTPUT_DIR="$(readlink -m "$OUTPUT_DIR")"
INPUT_JSONL="$OUTPUT_DIR/stage06_top10_input.jsonl"
TOP10_SUMMARY="$OUTPUT_DIR/stage06_top10_input.summary.json"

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
    "$DOCKER_QWEN_VLM"
)

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

PREPARE_COMMAND=(
    "$HOST_PYTHON" -u "$PREPARER"
    --input-jsonl "$SOURCE_INPUT_JSONL"
    --output-jsonl "$INPUT_JSONL"
    --summary-json "$TOP10_SUMMARY"
    --max-candidates-per-relation "$MAX_CANDIDATES_PER_RELATION"
    --min-crop-side-px "$MIN_CROP_SIDE_PX"
)

LAUNCH_COMMAND=(
    "$PYTHON" -u "$LAUNCHER"
    --input_jsonl "$INPUT_JSONL"
    --raw_output_jsonl "$OUTPUT_DIR/raw_verifier_output.jsonl"
    --verifier_script "$CORE"
    --validator_script "$VALIDATOR"
    --gpu_groups "$GPU_GROUPS"
    --gpus_per_worker "$GPUS_PER_WORKER"
    --max_workers "$MAX_WORKERS"
    --model_name "$LOCKED_MODEL_NAME"
    --max_pass1_new_tokens "$MAX_NEW"
    --max_pass1_history_tokens "$MAX_HISTORY"
    --max_candidates_per_relation "$MAX_CANDIDATES_PER_RELATION"
    --stop_after_yes "$STOP_AFTER_YES"
    --work_dir "$OUTPUT_DIR/work"
    --max_retries "$MAX_RETRIES"
    --wait_for_gpus_seconds "$WAIT_GPUS"
)

if [[ "$RESUME" == "1" ]]; then
    LAUNCH_COMMAND+=(--resume)
fi

LAUNCH_DOCKER_COMMAND=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${LAUNCH_COMMAND[@]}"
)

VALIDATE_COMMAND=(
    "$PYTHON" -u "$VALIDATOR"
    --input_jsonl "$INPUT_JSONL"
    --raw_output_jsonl "$OUTPUT_DIR/raw_verifier_output.jsonl"
    --canonical_output_jsonl "$OUTPUT_DIR/canonical_qwen_verifier_output.jsonl"
    --selected_output_jsonl "$OUTPUT_DIR/selected_relation_candidates.jsonl"
    --launcher_summary_json "$OUTPUT_DIR/raw_verifier_output.jsonl.summary.json"
    --summary_json "$OUTPUT_DIR/validation_summary.json"
    --max_pass1_new_tokens "$MAX_NEW"
    --max_pass1_history_tokens "$MAX_HISTORY"
    --max_candidates_per_relation "$MAX_CANDIDATES_PER_RELATION"
    --stop_after_yes "$STOP_AFTER_YES"
)

VALIDATE_DOCKER_COMMAND=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${VALIDATE_COMMAND[@]}"
)


if [[ "$PIPELINE_MODE" == "preview" ]]; then
    echo "============================================================"
    echo "STAGE 06 — PREVIEW"
    echo "============================================================"
    echo "Source input:         $SOURCE_INPUT_JSONL"
    echo "Prepared top-10 input:$INPUT_JSONL"
    echo "Output:               $OUTPUT_DIR"
    echo "Model:                $LOCKED_MODEL_NAME"
    echo "Strict rule version:  $LOCKED_STRICT_RULE_VERSION"
    echo "Adaptive policy:      min-side 96 px, top-10, stop at first 5 YES"
    echo "Resume:               $RESUME"
    echo "Docker image:         $DOCKER_QWEN_VLM"
    echo "Docker ID:            $ACTUAL_DOCKER_QWEN_VLM_ID"
    echo "Container Python:     $PYTHON"
    echo "PREPARE TOP-10 COMMAND:"
    print_command "${PREPARE_COMMAND[@]}"
    echo "LAUNCH COMMAND:"
    print_command "${LAUNCH_DOCKER_COMMAND[@]}"
    echo "VALIDATE COMMAND:"
    print_command "${VALIDATE_DOCKER_COMMAND[@]}"
    echo "PREVIEW_IS_READ_ONLY=true"
    echo "STAGE06_PREVIEW_STATUS=passed"
    exit 0
fi

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    [[ -f "$SOURCE_INPUT_JSONL" ]] || {
        echo "Missing Stage 06 dry-run source JSONL: $SOURCE_INPUT_JSONL" >&2
        exit 1
    }

    DRY_RUN_PYCACHE="${TMPDIR:-/tmp}/stage06_pycache_$$"
    DRY_RUN_INNER=(
        env "PYTHONPYCACHEPREFIX=$DRY_RUN_PYCACHE"
        "$PYTHON" -m py_compile
        "$CORE"
        "$LAUNCHER"
        "$VALIDATOR"
        "$PREPARER"
    )
    DRY_RUN_DOCKER_COMMAND=(
        "${DOCKER_BASE[@]}"
        -lc 'exec "$@"'
        bash
        "${DRY_RUN_INNER[@]}"
    )
    "${DRY_RUN_DOCKER_COMMAND[@]}"

    INPUT_SHA256="$(sha256sum "$SOURCE_INPUT_JSONL" | awk '{print $1}')"
    CORE_SHA256="$(sha256sum "$CORE" | awk '{print $1}')"
    VALIDATOR_SHA256="$(sha256sum "$VALIDATOR" | awk '{print $1}')"

    echo "STAGE06_INPUT_SHA256=$INPUT_SHA256"
    echo "STAGE06_CORE_SHA256=$CORE_SHA256"
    echo "STAGE06_VALIDATOR_SHA256=$VALIDATOR_SHA256"
    echo "STAGE06_STRICT_RULE_VERSION=$LOCKED_STRICT_RULE_VERSION"
    echo "runtime_initialized=false"
    echo "model_imported=false"
    echo "model_initialized=false"
    echo "inference_started=false"
    echo "generated_outputs=0"
    echo "STAGE06_GENERATOR_DRY_RUN_STATUS=passed"
    exit 0
fi

[[ -f "$SOURCE_INPUT_JSONL" ]] || {
    echo "Missing source input JSONL: $SOURCE_INPUT_JSONL" >&2
    exit 1
}

mkdir -p "$(dirname "$OUTPUT_DIR")"

MARKER="$OUTPUT_DIR/.stage06_output_root"

if [[ "$FORCE" == "1" ]]; then
    [[ -f "$MARKER" ]] || {
        echo "Refusing --force without Stage 06 marker: $MARKER" >&2
        exit 1
    }
    rm -rf "$OUTPUT_DIR"
fi

if [[ -e "$OUTPUT_DIR" && "$RESUME" != "1" ]]; then
    if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Existing non-empty Stage 06 output requires --resume or --force: $OUTPUT_DIR" >&2
        exit 1
    fi
fi

mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/work"
printf 'locked_stage06_output_root\n' > "$MARKER"

RAW="$OUTPUT_DIR/raw_verifier_output.jsonl"
CANONICAL="$OUTPUT_DIR/canonical_qwen_verifier_output.jsonl"
SELECTED="$OUTPUT_DIR/selected_relation_candidates.jsonl"
LAUNCH_SUMMARY="$RAW.summary.json"
VALIDATION_SUMMARY="$OUTPUT_DIR/validation_summary.json"
STAGE_SUMMARY="$OUTPUT_DIR/stage06_summary.json"
LOG="$OUTPUT_DIR/logs/stage06_console.log"

started_ns="$(date +%s%N)"

printf '%s\n' \
    "============================================================" \
    "LOCKED STAGE 06 — QWEN RELATION VERIFIER" \
    "============================================================" \
    "Project cwd:  $PROJECT_ROOT" \
    "Config mode:  $CONFIG_MODE" \
    "Config:       ${CONFIG_PATH:-legacy_cli}" \
    "Source input: $SOURCE_INPUT_JSONL" \
    "Top-10 input: $INPUT_JSONL" \
    "Output root:  $OUTPUT_DIR" \
    "Model:        $LOCKED_MODEL_NAME" \
    "Strict rule:  $LOCKED_STRICT_RULE_VERSION" \
    "Policy:       min-side $MIN_CROP_SIDE_PX px; top-$MAX_CANDIDATES_PER_RELATION; stop after $STOP_AFTER_YES YES" \
    "Docker image: $DOCKER_QWEN_VLM" \
    "Docker ID:    $ACTUAL_DOCKER_QWEN_VLM_ID" \
    "Python:       $PYTHON" \
    "Pass-1:       generation=$MAX_NEW history=$MAX_HISTORY" \
    "GPU mode:     $GPU_GROUPS; $GPUS_PER_WORKER GPUs/worker" \
    "Resume:       $RESUME" | tee "$LOG"

echo "[RTPT] Stage 06 | preflight | validating stable cwd and Torch runtime" | tee -a "$LOG"

PREFLIGHT_CODE='import json, os, torch; print(json.dumps({"status":"PASS","cwd":os.getcwd(),"torch_version":torch.__version__,"cuda_available":torch.cuda.is_available(),"visible_cuda_devices":torch.cuda.device_count()}, sort_keys=True), flush=True)'
PREFLIGHT_INNER=("$PYTHON" -u -c "$PREFLIGHT_CODE")
PREFLIGHT_DOCKER_COMMAND=(
    "${DOCKER_BASE[@]}"
    -lc 'exec "$@"'
    bash
    "${PREFLIGHT_INNER[@]}"
)
"${PREFLIGHT_DOCKER_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "[RTPT] Stage 06 | stage 1/4 | preparing deterministic top-10 input" | tee -a "$LOG"
"${PREPARE_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "[RTPT] Stage 06 | stage 2/4 | verifier inference" | tee -a "$LOG"
"${LAUNCH_DOCKER_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "[RTPT] Stage 06 | stage 3/4 | canonical validation and relation selection" | tee -a "$LOG"
"${VALIDATE_DOCKER_COMMAND[@]}" 2>&1 | tee -a "$LOG"

echo "[RTPT] Stage 06 | stage 4/4 | stage summary" | tee -a "$LOG"

ended_ns="$(date +%s%N)"

export \
    SOURCE_INPUT_JSONL \
    INPUT_JSONL \
    TOP10_SUMMARY \
    OUTPUT_DIR \
    RAW \
    CANONICAL \
    SELECTED \
    LAUNCH_SUMMARY \
    VALIDATION_SUMMARY \
    STAGE_SUMMARY \
    CORE \
    LAUNCHER \
    VALIDATOR \
    PREPARER \
    started_ns \
    ended_ns \
    MAX_NEW \
    MAX_HISTORY \
    MAX_CANDIDATES_PER_RELATION \
    MIN_CROP_SIDE_PX \
    STOP_AFTER_YES \
    GPUS_PER_WORKER \
    MAX_WORKERS \
    GPU_GROUPS \
    LOCKED_MODEL_NAME \
    LOCKED_STRICT_RULE_VERSION \
    CONFIG_PATH

"$HOST_PYTHON" - <<'STAGE06_SUMMARY_PY'
import hashlib
import json
import os
import time
from pathlib import Path


def sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


launcher_summary = json.loads(
    Path(os.environ["LAUNCH_SUMMARY"]).read_text(encoding="utf-8")
)
validation_summary = json.loads(
    Path(os.environ["VALIDATION_SUMMARY"]).read_text(encoding="utf-8")
)

summary = {
    "stage": "06_qwen_verifier",
    "status": "passed",
    "source_input_jsonl": os.environ["SOURCE_INPUT_JSONL"],
    "input_jsonl": os.environ["INPUT_JSONL"],
    "top10_preparation_summary": json.loads(Path(os.environ["TOP10_SUMMARY"]).read_text(encoding="utf-8")),
    "output_dir": os.environ["OUTPUT_DIR"],
    "raw_output_jsonl": os.environ["RAW"],
    "canonical_output_jsonl": os.environ["CANONICAL"],
    "selected_relation_candidates_jsonl": os.environ["SELECTED"],
    "source_input_sha256": sha(os.environ["SOURCE_INPUT_JSONL"]),
    "input_sha256": sha(os.environ["INPUT_JSONL"]),
    "raw_output_sha256": sha(os.environ["RAW"]),
    "canonical_output_sha256": sha(os.environ["CANONICAL"]),
    "selected_relation_candidates_sha256": sha(os.environ["SELECTED"]),
    "core_sha256": sha(os.environ["CORE"]),
    "launcher_sha256": sha(os.environ["LAUNCHER"]),
    "validator_sha256": sha(os.environ["VALIDATOR"]),
    "preparer_sha256": sha(os.environ["PREPARER"]),
    "adaptive_policy_version": "top10_min_side96_first5yes_highest_pyes_v2",
    "max_candidates_per_relation": int(os.environ["MAX_CANDIDATES_PER_RELATION"]),
    "min_crop_side_px": int(os.environ["MIN_CROP_SIDE_PX"]),
    "stop_after_yes": int(os.environ["STOP_AFTER_YES"]),
    "model_name": os.environ["LOCKED_MODEL_NAME"],
    "strict_rule_version": os.environ["LOCKED_STRICT_RULE_VERSION"],
    "decision_rule": "YES iff p_yes > p_no; ties are NO",
    "max_pass1_new_tokens": int(os.environ["MAX_NEW"]),
    "max_pass1_history_tokens": int(os.environ["MAX_HISTORY"]),
    "gpus_per_worker": int(os.environ["GPUS_PER_WORKER"]),
    "max_workers": int(os.environ["MAX_WORKERS"]),
    "gpu_groups": os.environ["GPU_GROUPS"],
    "config_path": os.environ.get("CONFIG_PATH") or None,
    "wall_clock_seconds": (
        int(os.environ["ended_ns"]) - int(os.environ["started_ns"])
    )
    / 1e9,
    "run_fingerprint": launcher_summary.get("run_fingerprint"),
    "launcher_summary": launcher_summary,
    "validation_summary": validation_summary,
    "completed_at_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ",
        time.gmtime(),
    ),
}

Path(os.environ["STAGE_SUMMARY"]).write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
STAGE06_SUMMARY_PY

echo "Stage 06 passed."
echo "Raw output:       $RAW"
echo "Canonical output: $CANONICAL"
echo "Selected relations: $SELECTED"
echo "Stage summary:    $STAGE_SUMMARY"
