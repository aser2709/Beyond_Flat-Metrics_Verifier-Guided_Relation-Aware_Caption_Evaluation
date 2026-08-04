#!/usr/bin/env bash
set -Eeuo pipefail

PREPROCESS_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"

CONFIG="${1:?Usage: run_all_preprocessing.sh CONFIG.env}"

test -f "$CONFIG" || {
    echo "ERROR: configuration not found: $CONFIG" >&2
    exit 1
}

set -a
# shellcheck disable=SC1090
source "$CONFIG"
set +a

: "${DATASET:?DATASET is required}"
: "${OUT_ROOT:?OUT_ROOT is required}"
: "${IMG_MANIFEST:?IMG_MANIFEST is required}"
: "${IMG_FLAT_DIR:?IMG_FLAT_DIR is required}"
: "${LOG_DIR:?LOG_DIR is required}"

PIPELINE_MODE="${PIPELINE_MODE:-real}"
PIPELINE_FORCE="${PIPELINE_FORCE:-0}"
PIPELINE_RUN_ID="${PIPELINE_RUN_ID:-pipeline_$(date -u +%Y%m%dT%H%M%SZ)}"

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: unsupported Stage 02 PIPELINE_MODE=$PIPELINE_MODE" >&2
        echo "Allowed modes: preview, generator_dry_run, real" >&2
        exit 2
        ;;
esac

PREPROCESS_GPU_IDS="${PREPROCESS_GPU_IDS:-${PIPELINE_GPU_IDS:-0}}"

# Optional, Checkpoint-3-only evidence destination. When unset, execution is
# unchanged at the command boundary. This is used only for generator dry-run
# diagnostics and review evidence.
PREPROCESS_EVIDENCE_DIR="${PREPROCESS_EVIDENCE_DIR:-}"

if [[ -n "$PREPROCESS_EVIDENCE_DIR" ]]; then
    if [[ "$PIPELINE_MODE" != "generator_dry_run" ]]; then
        echo "ERROR: PREPROCESS_EVIDENCE_DIR is allowed only in generator_dry_run mode" >&2
        exit 2
    fi

    case "$PREPROCESS_EVIDENCE_DIR" in
        /*)
            ;;
        *)
            echo "ERROR: PREPROCESS_EVIDENCE_DIR must be an absolute path" >&2
            exit 2
            ;;
    esac
fi

STAGES=(
    sam
    oneformer
    saliency
    img_feats
    depth
    glip_raw
    glip_with_sam
)

RUNNERS=(
    run_sam.sh
    run_oneformer.sh
    run_saliency.sh
    run_img_feats.sh
    run_depth.sh
    run_glip_raw.sh
    run_glip_with_sam.sh
)

# Test-only stage isolation for bounded Checkpoint-3 diagnostics. It cannot be
# enabled for preview, real execution, or without an external evidence target.
PREPROCESS_DIAGNOSTIC_ONLY_STAGE="${PREPROCESS_DIAGNOSTIC_ONLY_STAGE:-}"

if [[ -n "$PREPROCESS_DIAGNOSTIC_ONLY_STAGE" ]]; then
    if [[         "$PIPELINE_MODE" != "generator_dry_run"         || -z "$PREPROCESS_EVIDENCE_DIR"     ]]; then
        echo "ERROR: PREPROCESS_DIAGNOSTIC_ONLY_STAGE requires generator_dry_run and PREPROCESS_EVIDENCE_DIR" >&2
        exit 2
    fi

    DIAGNOSTIC_RUNNER=""
    for INDEX in "${!STAGES[@]}"; do
        if [[ "${STAGES[$INDEX]}" == "$PREPROCESS_DIAGNOSTIC_ONLY_STAGE" ]]; then
            DIAGNOSTIC_RUNNER="${RUNNERS[$INDEX]}"
            break
        fi
    done

    if [[ -z "$DIAGNOSTIC_RUNNER" ]]; then
        echo "ERROR: unsupported PREPROCESS_DIAGNOSTIC_ONLY_STAGE=$PREPROCESS_DIAGNOSTIC_ONLY_STAGE" >&2
        exit 2
    fi

    STAGES=("$PREPROCESS_DIAGNOSTIC_ONLY_STAGE")
    RUNNERS=("$DIAGNOSTIC_RUNNER")
fi

PREFLIGHT="$PREPROCESS_DIR/preflight.sh"

test -f "$PREFLIGHT" || {
    echo "ERROR: preprocessing preflight is missing: $PREFLIGHT" >&2
    exit 2
}

if [[ "$PIPELINE_MODE" == "preview" ]]; then
    PREFLIGHT_TMP="$(mktemp -d "${TMPDIR:-/tmp}/hifi_stage02_preview.XXXXXX")"
    trap 'rm -rf -- "$PREFLIGHT_TMP"' EXIT

    PREFLIGHT_SUMMARY_JSON="$PREFLIGHT_TMP/preflight_summary.json" \
        bash "$PREFLIGHT" "$CONFIG" --static-only

    for INDEX in "${!STAGES[@]}"; do
        STAGE="${STAGES[$INDEX]}"
        RUNNER="${RUNNERS[$INDEX]}"

        echo
        echo "[RTPT] preprocessing preview $((INDEX + 1))/${#STAGES[@]}: $STAGE"

        env \
            PIPELINE_RUN_ID="$PIPELINE_RUN_ID" \
            PREPROCESS_RUN_ID="${PIPELINE_RUN_ID}_${STAGE}" \
            PREPROCESS_GPU_IDS="$PREPROCESS_GPU_IDS" \
            PREPROCESS_DRY_RUN=1 \
            PREPROCESS_LAUNCHER_DRY_RUN=1 \
            PREPROCESS_GENERATOR_DRY_RUN=0 \
            PREPROCESS_FORCE=0 \
            bash "$PREPROCESS_DIR/$RUNNER" "$CONFIG"
    done

    echo "STAGE02_PREVIEW_STATUS=passed"
    echo "PREVIEW_IS_READ_ONLY=true"
    exit 0
fi

mkdir -p "$LOG_DIR"

SUMMARY_PATH="$LOG_DIR/preprocessing_${PIPELINE_RUN_ID}.summary.json"
RESULTS_TSV="$LOG_DIR/preprocessing_${PIPELINE_RUN_ID}.stages.tsv"

: > "$RESULTS_TSV"

START_EPOCH="$(date +%s)"
CURRENT_STAGE=""
FINAL_STATUS="failed"

write_summary() {
    local exit_code="$1"

    python - \
        "$SUMMARY_PATH" \
        "$RESULTS_TSV" \
        "$PIPELINE_RUN_ID" \
        "$PIPELINE_MODE" \
        "$DATASET" \
        "$START_EPOCH" \
        "$FINAL_STATUS" \
        "$CURRENT_STAGE" \
        "$exit_code" <<'PY'
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

(
    summary_value,
    results_value,
    run_id,
    mode,
    dataset,
    start_epoch,
    status,
    current_stage,
    exit_code,
) = sys.argv[1:]

results = []

results_path = Path(results_value)

if results_path.is_file():
    for raw_line in results_path.read_text(
        encoding="utf-8"
    ).splitlines():
        if not raw_line.strip():
            continue

        stage, stage_status, elapsed = raw_line.split("\t")

        results.append({
            "stage": stage,
            "status": stage_status,
            "wall_clock_seconds": float(elapsed),
        })

summary = {
    "schema_version": 1,
    "stage": "02_preprocessing",
    "status": status,
    "run_id": run_id,
    "mode": mode,
    "dataset": dataset,
    "current_stage": current_stage or None,
    "exit_code": int(exit_code),
    "started_epoch": int(start_epoch),
    "finished_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "wall_clock_seconds": round(
        time.time() - int(start_epoch),
        6,
    ),
    "stages": results,
}

path = Path(summary_value)
path.parent.mkdir(parents=True, exist_ok=True)

tmp = path.with_name(path.name + ".tmp")
tmp.write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)
tmp.replace(path)

print("Preprocessing composite summary:", path)
PY
}

on_exit() {
    local rc=$?
    write_summary "$rc"
}

trap on_exit EXIT

preserve_stage_evidence() {
    local stage="$1"
    local runner="$2"
    local stage_rc="$3"
    local stdout_path="$4"
    local stderr_path="$5"

    [[ -n "$PREPROCESS_EVIDENCE_DIR" ]] || return 0

    local safe_dataset safe_run safe_stage destination snapshot
    safe_dataset="${DATASET//[^[:alnum:]_.-]/_}"
    safe_run="${PIPELINE_RUN_ID//[^[:alnum:]_.-]/_}"
    safe_stage="${stage//[^[:alnum:]_.-]/_}"
    destination="$PREPROCESS_EVIDENCE_DIR/$safe_dataset/$safe_run/$safe_stage"
    snapshot="$destination/log_dir_snapshot"

    local resolved_destination resolved_log_dir resolved_stage_summary_dir
    local expected_stage_run_id summary_source summary_copy_dir summary_copy
    resolved_destination="$(realpath -m "$destination")"
    resolved_log_dir="$(realpath -m "$LOG_DIR")"
    resolved_stage_summary_dir="$(realpath -m "${STAGE_SUMMARY_DIR:-$LOG_DIR/stage_summaries}")"
    expected_stage_run_id="${PIPELINE_RUN_ID}_${stage}"
    summary_source="$resolved_stage_summary_dir/${stage}_${expected_stage_run_id}.json"
    summary_copy_dir="$destination/stage_summary"
    summary_copy="$summary_copy_dir/${stage}_${expected_stage_run_id}.json"

    case "$resolved_destination/" in
        "$resolved_log_dir/"*)
            echo "ERROR: PREPROCESS_EVIDENCE_DIR must be outside LOG_DIR" >&2
            return 1
            ;;
    esac

    mkdir -p "$snapshot"
    cp -a "$LOG_DIR/." "$snapshot/"

    if [[ -f "$summary_source" ]]; then
        mkdir -p "$summary_copy_dir"
        cp -p "$summary_source" "$summary_copy"
    fi

    cp -p "$CONFIG" "$destination/config_snapshot.env"
    cp -p "$stdout_path" "$destination/runner.stdout.log"
    cp -p "$stderr_path" "$destination/runner.stderr.log"

    {
        printf 'stage=%q\n' "$stage"
        printf 'runner=%q\n' "$runner"
        printf 'return_code=%q\n' "$stage_rc"
        printf 'capture_mode=%q\n' 'wrapper_stdout_stderr_separate__docker_shard_stderr_merged_into_shard_log'
        printf 'captured_before_outer_temporary_root_cleanup=%q\n' 'true'
        printf 'production_modified=%q\n' 'false'
        printf 'model_initialization_requested=%q\n' 'false'
        printf 'inference_requested=%q\n' 'false'
    } > "$destination/capture_status.env"

    {
        for name in \
            DATASET OUT_ROOT IMG_MANIFEST IMG_FLAT_DIR LOG_DIR \
            STAGE_SUMMARY_DIR \
            PIPELINE_MODE PIPELINE_RUN_ID PIPELINE_FORCE PIPELINE_GPU_IDS \
            PREPROCESS_GPU_IDS PREPROCESS_DRY_RUN \
            PREPROCESS_LAUNCHER_DRY_RUN PREPROCESS_GENERATOR_DRY_RUN \
            PREPROCESS_FORCE PREPROCESS_FAIL_FAST PREPROCESS_WORK_ROOT \
            KEEP_PREPROCESS_SHARDS DOCKER_SAM DOCKER_ONEFORMER \
            DOCKER_HIFI DOCKER_GLIP SAM_CHECKPOINT ONEFORMER_CONFIG \
            ONEFORMER_WEIGHTS SALIENCY_REPO SALIENCY_MODEL_PATH \
            BLIP2_GLOBAL_MODEL_TYPE BLIP2_VG_DENSE_CHECKPOINT \
            DEPTH_MODEL GLIP_REPO GLIP_CONFIG GLIP_WEIGHT \
            GLIP_CONFIDENCE_THRESHOLD GLIP_POSTPROCESS_THRESHOLD GLIP_THR
        do
            if [[ -v "$name" ]]; then
                printf '%s=%q\n' "$name" "${!name}"
            fi
        done
    } > "$destination/environment_summary.env"

    {
        printf 'env'
        printf ' %q' "PIPELINE_RUN_ID=$PIPELINE_RUN_ID"
        printf ' %q' "PREPROCESS_RUN_ID=${PIPELINE_RUN_ID}_${stage}"
        printf ' %q' "PREPROCESS_GPU_IDS=$PREPROCESS_GPU_IDS"
        printf ' %q' 'PREPROCESS_DRY_RUN=0'
        printf ' %q' 'PREPROCESS_LAUNCHER_DRY_RUN=0'
        printf ' %q' 'PREPROCESS_GENERATOR_DRY_RUN=1'
        printf ' %q' 'PREPROCESS_FORCE=0'
        printf ' %q' 'PREPROCESS_FAIL_FAST=1'
        printf ' bash %q %q\n' "$PREPROCESS_DIR/$runner" "$CONFIG"
    } > "$destination/runner_command.sh"
    chmod 0600 "$destination/runner_command.sh"

    printf '%s\n' "$stage_rc" > "$destination/return_code.txt"

    python3 - \
        "$destination" \
        "$snapshot" \
        "$stage" \
        "$PIPELINE_RUN_ID" \
        "$stage_rc" \
        "$summary_source" \
        "$summary_copy" \
        "$destination/runner_command.sh" <<'PY'
from __future__ import annotations

import hashlib
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    destination_value,
    snapshot_value,
    stage,
    pipeline_run_id,
    rc_value,
    summary_source_value,
    summary_copy_value,
    host_worker_command_path_value,
) = sys.argv[1:]

destination = Path(destination_value)
snapshot = Path(snapshot_value)
summary_source = Path(summary_source_value)
summary_copy = Path(summary_copy_value)
host_worker_command_path = Path(host_worker_command_path_value)
expected_run_id = f"{pipeline_run_id}_{stage}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_docker_command(command_text: str | None) -> dict:
    tokens = shlex.split(command_text) if command_text else []
    mounts = []
    docker_image = None
    working_directory = None

    if len(tokens) < 2 or tokens[0:2] != ["docker", "run"]:
        return {
            "tokens": tokens,
            "docker_image": docker_image,
            "working_directory": working_directory,
            "mounts": mounts,
        }

    options_with_value = {
        "--add-host",
        "--device",
        "--entrypoint",
        "--env",
        "-e",
        "--gpus",
        "--hostname",
        "--ipc",
        "--label",
        "--mount",
        "--name",
        "--network",
        "--runtime",
        "--user",
        "-u",
        "--volume",
        "-v",
        "--workdir",
        "-w",
    }

    index = 2
    while index < len(tokens):
        token = tokens[index]

        if token == "--":
            index += 1
            if index < len(tokens):
                docker_image = tokens[index]
            break

        if token.startswith("--mount="):
            mounts.append({
                "flag": "--mount",
                "value": token.split("=", 1)[1],
            })
            index += 1
            continue

        if token.startswith("--volume="):
            mounts.append({
                "flag": "--volume",
                "value": token.split("=", 1)[1],
            })
            index += 1
            continue

        if token.startswith("-v") and token != "-v":
            mounts.append({
                "flag": "-v",
                "value": token[2:],
            })
            index += 1
            continue

        if token in options_with_value:
            if index + 1 >= len(tokens):
                break

            value = tokens[index + 1]

            if token in {"-v", "--volume", "--mount"}:
                mounts.append({
                    "flag": token,
                    "value": value,
                })

            if token in {"-w", "--workdir"}:
                working_directory = value

            index += 2
            continue

        if token.startswith("-"):
            index += 1
            continue

        docker_image = token
        break

    return {
        "tokens": tokens,
        "docker_image": docker_image,
        "working_directory": working_directory,
        "mounts": mounts,
    }


summary_present = summary_copy.is_file()
host_worker_command = (
    host_worker_command_path.read_text(encoding="utf-8").strip()
    if host_worker_command_path.is_file()
    else None
)

payload = {
    "schema_version": 2,
    "status": "captured",
    "stage": stage,
    "pipeline_run_id": pipeline_run_id,
    "preprocess_run_id": expected_run_id,
    "wrapper_return_code": int(rc_value),
    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
    "captured_before_outer_temporary_root_cleanup": True,
    "docker_stream_contract": {
        "wrapper_stdout": "runner.stdout.log",
        "wrapper_stderr": "runner.stderr.log",
        "nested_docker_stdout_and_stderr": (
            "merged by unchanged run_stage launcher into each shard .log"
        ),
    },
    "stage_summary_present": summary_present,
    "stage_summary_source_path": str(summary_source),
    "stage_summary_source_sha256": (
        sha256_file(summary_source)
        if summary_source.is_file()
        else None
    ),
    "stage_summary_path": (
        str(summary_copy)
        if summary_present
        else None
    ),
    "copied_stage_summary_path": (
        str(summary_copy)
        if summary_present
        else None
    ),
    "copied_stage_summary_sha256": (
        sha256_file(summary_copy)
        if summary_present
        else None
    ),
    "host_worker_command_path": str(host_worker_command_path),
    "host_worker_command": host_worker_command,
    "workers": [],
}

if summary_present:
    summary = json.loads(summary_copy.read_text(encoding="utf-8"))

    for worker in summary.get("workers", []):
        command_text = worker.get("command")
        parsed_command = parse_docker_command(command_text)

        part = worker.get("part")
        gpu = worker.get("gpu")
        exit_code = worker.get("exit_code")

        payload["workers"].append({
            "worker_identity": {
                "part": part,
                "gpu": gpu,
            },
            "shard_identity": {
                "part": part,
                "image_dir": worker.get("image_dir"),
                "image_count": worker.get("image_count"),
            },
            "part": part,
            "gpu": gpu,
            "exit_code": exit_code,
            "worker_return_code": exit_code,
            "log_path": worker.get("log_path"),
            "host_worker_command": host_worker_command,
            "full_docker_command": command_text,
            "complete_docker_command": command_text,
            "docker_image": parsed_command["docker_image"],
            "docker_working_directory": parsed_command["working_directory"],
            "mounts": parsed_command["mounts"],
            "container_name": worker.get("container_name"),
            "image_dir": worker.get("image_dir"),
            "summary_source_path": str(summary_source),
            "copied_summary_path": str(summary_copy),
        })

(destination / "docker_commands_and_mounts.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

    (
        cd "$destination"
        find . \
            -type f \
            ! -name SHA256SUMS.txt \
            -print0 \
        | sort -z \
        | xargs -0 sha256sum \
        > SHA256SUMS.txt
    )

    echo "Checkpoint-3 preprocessing evidence preserved: $destination"
}

echo "============================================================"
echo "STAGE 02 — ALL SEVEN PREPROCESSING RUNNERS"
echo "============================================================"
echo "Dataset:     $DATASET"
echo "Mode:        $PIPELINE_MODE"
echo "Run ID:      $PIPELINE_RUN_ID"
echo "GPU IDs:     $PREPROCESS_GPU_IDS"
echo "Output root: $OUT_ROOT"
echo

PREFLIGHT_MODE="--full"
if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    PREFLIGHT_MODE="--static-only"
fi

if [[ "$PIPELINE_MODE" == "real" ]]; then
    bash "$PREPROCESS_DIR/prepare_flat_images.sh" "$CONFIG"
fi

PREFLIGHT_SUMMARY_JSON="$LOG_DIR/preflight_${PIPELINE_RUN_ID}.json" \
    bash "$PREFLIGHT" "$CONFIG" "$PREFLIGHT_MODE"

for INDEX in "${!STAGES[@]}"; do
    STAGE="${STAGES[$INDEX]}"
    RUNNER="${RUNNERS[$INDEX]}"
    CURRENT_STAGE="$STAGE"

    STAGE_START="$(date +%s)"

    echo
    echo "============================================================"
    echo "[RTPT] preprocessing $((INDEX + 1))/${#STAGES[@]}: $STAGE"
    echo "============================================================"

    if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        STAGE_RC=0
        STAGE_STDOUT_CAPTURE=""
        STAGE_STDERR_CAPTURE=""

        if [[ -n "$PREPROCESS_EVIDENCE_DIR" ]]; then
            CAPTURE_WORK_DIR="$LOG_DIR/.checkpoint3_capture"
            mkdir -p "$CAPTURE_WORK_DIR"
            STAGE_STDOUT_CAPTURE="$CAPTURE_WORK_DIR/${STAGE}_${PIPELINE_RUN_ID}.stdout.log"
            STAGE_STDERR_CAPTURE="$CAPTURE_WORK_DIR/${STAGE}_${PIPELINE_RUN_ID}.stderr.log"

            set +e
            env \
                PIPELINE_RUN_ID="$PIPELINE_RUN_ID" \
                PREPROCESS_RUN_ID="${PIPELINE_RUN_ID}_${STAGE}" \
                PREPROCESS_GPU_IDS="$PREPROCESS_GPU_IDS" \
                PREPROCESS_DRY_RUN=0 \
                PREPROCESS_LAUNCHER_DRY_RUN=0 \
                PREPROCESS_GENERATOR_DRY_RUN=1 \
                PREPROCESS_FORCE=0 \
                PREPROCESS_FAIL_FAST=1 \
                bash "$PREPROCESS_DIR/$RUNNER" "$CONFIG" \
                >"$STAGE_STDOUT_CAPTURE" \
                2>"$STAGE_STDERR_CAPTURE"
            STAGE_RC=$?
            set -e

            cat "$STAGE_STDOUT_CAPTURE"
            cat "$STAGE_STDERR_CAPTURE" >&2

            if ((STAGE_RC != 0)); then
                FINAL_STATUS="failed"
                write_summary "$STAGE_RC"

                if ! preserve_stage_evidence \
                    "$STAGE" \
                    "$RUNNER" \
                    "$STAGE_RC" \
                    "$STAGE_STDOUT_CAPTURE" \
                    "$STAGE_STDERR_CAPTURE"
                then
                    echo "ERROR: failed to preserve Stage 02 nested evidence" >&2
                    exit 98
                fi

                exit "$STAGE_RC"
            fi
        else
            env \
                PIPELINE_RUN_ID="$PIPELINE_RUN_ID" \
                PREPROCESS_RUN_ID="${PIPELINE_RUN_ID}_${STAGE}" \
                PREPROCESS_GPU_IDS="$PREPROCESS_GPU_IDS" \
                PREPROCESS_DRY_RUN=0 \
                PREPROCESS_LAUNCHER_DRY_RUN=0 \
                PREPROCESS_GENERATOR_DRY_RUN=1 \
                PREPROCESS_FORCE=0 \
                PREPROCESS_FAIL_FAST=1 \
                bash "$PREPROCESS_DIR/$RUNNER" "$CONFIG"
        fi

        STAGE_STATUS="generator_dry_run_passed"

    else
        SHOULD_RUN=1

        if [[ "$PIPELINE_FORCE" != "1" ]]; then
            if python \
                "$PREPROCESS_DIR/validate_preprocessing_outputs.py" \
                --config "$CONFIG" \
                --stages "$STAGE" \
                --load_check 1 \
                >/dev/null 2>&1
            then
                SHOULD_RUN=0
            fi
        fi

        if [[ "$SHOULD_RUN" == "0" ]]; then
            echo "SKIP $STAGE: existing output is complete and loadable."
            STAGE_STATUS="skipped_valid"
        else
            env \
                PIPELINE_RUN_ID="$PIPELINE_RUN_ID" \
                PREPROCESS_RUN_ID="${PIPELINE_RUN_ID}_${STAGE}" \
                PREPROCESS_GPU_IDS="$PREPROCESS_GPU_IDS" \
                PREPROCESS_DRY_RUN=0 \
                PREPROCESS_LAUNCHER_DRY_RUN=0 \
                PREPROCESS_GENERATOR_DRY_RUN=0 \
                PREPROCESS_FORCE="$PIPELINE_FORCE" \
                PREPROCESS_FAIL_FAST=1 \
                bash "$PREPROCESS_DIR/$RUNNER" "$CONFIG"

            python \
                "$PREPROCESS_DIR/validate_preprocessing_outputs.py" \
                --config "$CONFIG" \
                --stages "$STAGE" \
                --load_check 1

            STAGE_STATUS="passed"
        fi
    fi

    STAGE_ELAPSED="$(( $(date +%s) - STAGE_START ))"

    printf '%s\t%s\t%s\n' \
        "$STAGE" \
        "$STAGE_STATUS" \
        "$STAGE_ELAPSED" \
        >> "$RESULTS_TSV"

    if [[ \
        "$PIPELINE_MODE" == "generator_dry_run" \
        && -n "$PREPROCESS_EVIDENCE_DIR" \
    ]]; then
        if ! preserve_stage_evidence \
            "$STAGE" \
            "$RUNNER" \
            0 \
            "$STAGE_STDOUT_CAPTURE" \
            "$STAGE_STDERR_CAPTURE"
        then
            echo "ERROR: failed to preserve successful Stage 02 evidence" >&2
            exit 98
        fi
    fi
done

if [[ "$PIPELINE_MODE" == "real" ]]; then
    python \
        "$PREPROCESS_DIR/validate_preprocessing_outputs.py" \
        --config "$CONFIG" \
        --stages \
        sam,oneformer,saliency,img_feats,depth,glip_raw,glip_with_sam \
        --load_check 1
fi

CURRENT_STAGE=""
FINAL_STATUS="passed"

echo
echo "ALL SEVEN PREPROCESSING RUNNERS COMPLETED"

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    echo "runtime_initialized=false"
    echo "model_initialized=false"
    echo "inference_started=false"
    echo "generated_outputs=0"
    echo "STAGE02_GENERATOR_DRY_RUN_STATUS=passed"
fi
