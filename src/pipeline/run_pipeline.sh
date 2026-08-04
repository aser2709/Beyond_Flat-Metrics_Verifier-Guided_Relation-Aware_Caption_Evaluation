#!/usr/bin/env bash
set -Eeuo pipefail
umask 022

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd -P
)"
PROJECT_ROOT="$(
    cd -- "$SCRIPT_DIR/../.."
    pwd -P
)"

VALIDATOR="$SCRIPT_DIR/validate_pipeline_config.py"
MANIFEST_STAGE="$SCRIPT_DIR/dataset_manifests/run_benchmark_manifest_stage.sh"

LOCKED_DATASET_ORDER=(
    flickr8k_exp
    pascal50s
    aro_visual_genome
)

declare -A DEFAULT_CONFIG=(
    [flickr8k_exp]="$PROJECT_ROOT/configs/datasets/flickr8k_exp.env"
    [pascal50s]="$PROJECT_ROOT/configs/datasets/pascal50s.env"
    [aro_visual_genome]="$PROJECT_ROOT/configs/datasets/aro_visual_genome.env"
)

declare -A STAGE_NAME=(
    [00]="00_text_hsg"
    [01]="01_relation_extraction"
    [02]="02_preprocessing"
    [03]="03_candidate_masks"
    [04]="04_clean_rank_pairs"
    [05]="05_verifier_crops"
    [06]="06_qwen_verifier"
)

declare -A STAGE_SCRIPT=(
    [00]="$SCRIPT_DIR/00_text_hsg/run_text_hsg_stage.sh"
    [01]="$SCRIPT_DIR/01_relation_extraction/run_relation_extraction_stage.sh"
    [02]="$SCRIPT_DIR/02_preprocessing/run_all_preprocessing.sh"
    [03]="$SCRIPT_DIR/03_candidate_masks/run_candidate_masks_stage.sh"
    [04]="$SCRIPT_DIR/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh"
    [05]="$SCRIPT_DIR/05_verifier_crops/run_verifier_crops_stage.sh"
    [06]="$SCRIPT_DIR/06_qwen_verifier/run_qwen_verifier_stage.sh"
)

ORIGINAL_PROJECT_ROOT="$PROJECT_ROOT"
ORIGINAL_SCRIPT_DIR="$SCRIPT_DIR"
EFFECTIVE_SOURCE_OVERLAY=""
SOURCE_FALLBACK_ROOT=""

bind_source_scripts() {
    local source_root="$1"

    SCRIPT_DIR="$source_root/src/pipeline"
    VALIDATOR="$SCRIPT_DIR/validate_pipeline_config.py"
    MANIFEST_STAGE="$SCRIPT_DIR/dataset_manifests/run_benchmark_manifest_stage.sh"

    STAGE_SCRIPT[00]="$SCRIPT_DIR/00_text_hsg/run_text_hsg_stage.sh"
    STAGE_SCRIPT[01]="$SCRIPT_DIR/01_relation_extraction/run_relation_extraction_stage.sh"
    STAGE_SCRIPT[02]="$SCRIPT_DIR/02_preprocessing/run_all_preprocessing.sh"
    STAGE_SCRIPT[03]="$SCRIPT_DIR/03_candidate_masks/run_candidate_masks_stage.sh"
    STAGE_SCRIPT[04]="$SCRIPT_DIR/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh"
    STAGE_SCRIPT[05]="$SCRIPT_DIR/05_verifier_crops/run_verifier_crops_stage.sh"
    STAGE_SCRIPT[06]="$SCRIPT_DIR/06_qwen_verifier/run_qwen_verifier_stage.sh"
}

usage() {
    cat <<'EOF'
Usage:
  run_pipeline.sh \
    --datasets flickr8k_exp,pascal50s,aro_visual_genome \
    [--from-stage 00] [--to-stage 06] \
    --mode preview|generator_dry_run|real \
    [--resume] [--config-root DIR]

Locked full-dataset order:
  flickr8k_exp -> pascal50s -> aro_visual_genome

Notes:
  * The runner never skips a stage merely because a directory exists.
  * Existing non-empty stage roots require --resume in real mode.
  * --config-root is intended for isolated Checkpoint tests. Its layout is:
      DIR/<dataset>/config/production_stage00_06.env
EOF
}

DATASETS_VALUE=""
FROM_STAGE="00"
TO_STAGE="06"
PIPELINE_MODE=""
PIPELINE_RESUME=0
CONFIG_ROOT=""

while (($#)); do
    case "$1" in
        --datasets)
            DATASETS_VALUE="${2:-}"
            shift 2
            ;;
        --from-stage)
            FROM_STAGE="${2:-}"
            shift 2
            ;;
        --to-stage)
            TO_STAGE="${2:-}"
            shift 2
            ;;
        --mode)
            PIPELINE_MODE="${2:-}"
            shift 2
            ;;
        --resume)
            PIPELINE_RESUME=1
            shift
            ;;
        --config-root)
            CONFIG_ROOT="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ -n "$DATASETS_VALUE" ]] || {
    echo "ERROR: --datasets is required." >&2
    usage >&2
    exit 2
}

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: --mode must be preview, generator_dry_run, or real." >&2
        exit 2
        ;;
esac

normalize_stage() {
    local value="$1"

    if [[ "$value" =~ ^[0-6]$ ]]; then
        printf '0%s\n' "$value"
        return
    fi

    if [[ "$value" =~ ^0[0-6]$ ]]; then
        printf '%s\n' "$value"
        return
    fi

    echo "ERROR: invalid stage number: $value" >&2
    exit 2
}

FROM_STAGE="$(normalize_stage "$FROM_STAGE")"
TO_STAGE="$(normalize_stage "$TO_STAGE")"

if ((10#$FROM_STAGE > 10#$TO_STAGE)); then
    echo "ERROR: --from-stage must not exceed --to-stage." >&2
    exit 2
fi

IFS=',' read -r -a REQUESTED_RAW <<< "$DATASETS_VALUE"

declare -A REQUESTED_SET=()
for raw in "${REQUESTED_RAW[@]}"; do
    dataset="${raw//[[:space:]]/}"

    [[ -n "$dataset" ]] || continue

    case "$dataset" in
        all)
            for locked in "${LOCKED_DATASET_ORDER[@]}"; do
                REQUESTED_SET["$locked"]=1
            done
            ;;
        flickr8k_exp|pascal50s|aro_visual_genome)
            REQUESTED_SET["$dataset"]=1
            ;;
        *)
            echo "ERROR: unsupported dataset: $dataset" >&2
            exit 2
            ;;
    esac
done

DATASETS=()
for dataset in "${LOCKED_DATASET_ORDER[@]}"; do
    if [[ -n "${REQUESTED_SET[$dataset]:-}" ]]; then
        DATASETS+=("$dataset")
    fi
done

((${#DATASETS[@]} > 0)) || {
    echo "ERROR: no datasets selected." >&2
    exit 2
}

for stage in 00 01 02 03 04 05 06; do
    [[ -f "${STAGE_SCRIPT[$stage]}" ]] || {
        echo "ERROR: stage script missing: ${STAGE_SCRIPT[$stage]}" >&2
        exit 2
    }
done

[[ -f "$VALIDATOR" ]] || {
    echo "ERROR: configuration validator missing: $VALIDATOR" >&2
    exit 2
}

[[ -f "$MANIFEST_STAGE" ]] || {
    echo "ERROR: benchmark-manifest stage missing: $MANIFEST_STAGE" >&2
    exit 2
}

CONFIGS=()
for dataset in "${DATASETS[@]}"; do
    if [[ -n "$CONFIG_ROOT" ]]; then
        config="$CONFIG_ROOT/$dataset/config/production_stage00_06.env"
    else
        config="${DEFAULT_CONFIG[$dataset]}"
    fi

    [[ -f "$config" ]] || {
        echo "ERROR: configuration missing for $dataset: $config" >&2
        exit 2
    }

    CONFIGS+=("$config")
done

PARENT_RUN_ID="${PIPELINE_PARENT_RUN_ID:-relation_hifi_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
ORCHESTRATION_BASE="${PIPELINE_ORCHESTRATION_BASE:-$PROJECT_ROOT/archive_metadata/pipeline_runs}"
PARENT_RUN_ROOT="$ORCHESTRATION_BASE/$PARENT_RUN_ID"
PARENT_LOG_DIR="$PARENT_RUN_ROOT/logs"
PARENT_SUMMARY_DIR="$PARENT_RUN_ROOT/summaries"
PARENT_VALIDATION_DIR="$PARENT_RUN_ROOT/configuration_validation"
PARENT_FIXTURE_ROOT="$PARENT_RUN_ROOT/generator_dry_run_contract_fixtures"
PARENT_FIXTURE_INVENTORY="$PARENT_SUMMARY_DIR/generator_dry_run_fixture_inventory.json"
PARENT_FIXTURE_CLEANUP="$PARENT_RUN_ROOT/cleanup_generator_dry_run_fixtures.sh"

mkdir -p \
    "$PARENT_LOG_DIR" \
    "$PARENT_SUMMARY_DIR" \
    "$PARENT_VALIDATION_DIR"

PARENT_EVENTS="$PARENT_SUMMARY_DIR/dataset_events.tsv"
PARENT_SUMMARY="$PARENT_SUMMARY_DIR/parent_summary.json"
: > "$PARENT_EVENTS"

prepare_effective_source_overlay() {
    local -a required_helpers=(
        scripts/01_relation_extraction/run_relation_extraction_sharded.py
        scripts/01_relation_extraction/merge_relation_extraction_shards.py
        scripts/02_preprocessing/preflight.sh
        scripts/02_preprocessing/run_sam.sh
        scripts/03_candidate_masks/prepare_relation_candidate_manifest.py
        scripts/04_clean_rank_pairs/prepare_clean_rank_manifest.py
        scripts/05_verifier_crops/prepare_verifier_crop_manifest.py
    )
    local -a missing_helpers=()
    local relative

    for relative in "${required_helpers[@]}"; do
        if [[ ! -f "$ORIGINAL_PROJECT_ROOT/$relative" ]]; then
            missing_helpers+=("$relative")
        fi
    done

    if ((${#missing_helpers[@]} == 0)); then
        return 0
    fi

    case "$PIPELINE_MODE" in
        preview|generator_dry_run)
            ;;
        *)
            echo "ERROR: incomplete source tree cannot be used in real mode." >&2
            printf 'Missing source helper: %s\n' "${missing_helpers[@]}" >&2
            exit 2
            ;;
    esac

    SOURCE_FALLBACK_ROOT="${PIPELINE_SOURCE_FALLBACK_ROOT:-}"

    if [[ -z "$SOURCE_FALLBACK_ROOT" ]]; then
        case "$ORIGINAL_PROJECT_ROOT" in
            */archive_metadata/*/proposed_tree)
                SOURCE_FALLBACK_ROOT="${ORIGINAL_PROJECT_ROOT%%/archive_metadata/*}"
                ;;
        esac
    fi

    [[ -n "$SOURCE_FALLBACK_ROOT" ]] || {
        echo "ERROR: partial proposed tree detected but no source fallback root could be resolved." >&2
        exit 2
    }

    SOURCE_FALLBACK_ROOT="$(realpath "$SOURCE_FALLBACK_ROOT")"

    [[ "$SOURCE_FALLBACK_ROOT" != "$ORIGINAL_PROJECT_ROOT" ]] || {
        echo "ERROR: source fallback root resolves to the incomplete proposed tree." >&2
        exit 2
    }

    for relative in "${required_helpers[@]}"; do
        [[ -f "$SOURCE_FALLBACK_ROOT/$relative" ]] || {
            echo "ERROR: source fallback helper is missing: $SOURCE_FALLBACK_ROOT/$relative" >&2
            exit 2
        }
    done

    EFFECTIVE_SOURCE_OVERLAY="$PARENT_RUN_ROOT/effective_source_overlay"
    [[ ! -e "$EFFECTIVE_SOURCE_OVERLAY" ]] || {
        echo "ERROR: effective source overlay already exists: $EFFECTIVE_SOURCE_OVERLAY" >&2
        exit 2
    }

    mkdir -p "$EFFECTIVE_SOURCE_OVERLAY"
    cp -a "$SOURCE_FALLBACK_ROOT/scripts" "$EFFECTIVE_SOURCE_OVERLAY/scripts"
    cp -a "$ORIGINAL_PROJECT_ROOT/scripts/." "$EFFECTIVE_SOURCE_OVERLAY/scripts/"

    bind_source_scripts "$EFFECTIVE_SOURCE_OVERLAY"
    export PIPELINE_EFFECTIVE_SOURCE_ROOT="$EFFECTIVE_SOURCE_OVERLAY"
    export PIPELINE_SOURCE_FALLBACK_ROOT="$SOURCE_FALLBACK_ROOT"

    python3 -         "$EFFECTIVE_SOURCE_OVERLAY"         "$SOURCE_FALLBACK_ROOT"         "$ORIGINAL_PROJECT_ROOT"         "$PARENT_SUMMARY_DIR/effective_source_overlay_inventory.json"         "${missing_helpers[@]}" <<'HIFI_SOURCE_OVERLAY_INVENTORY_PY'
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

overlay = Path(sys.argv[1]).resolve()
fallback = Path(sys.argv[2]).resolve()
proposed = Path(sys.argv[3]).resolve()
output = Path(sys.argv[4]).resolve()
missing_helpers = sys.argv[5:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


files = []
for path in sorted((overlay / "scripts").rglob("*")):
    if path.is_file():
        files.append(
            {
                "path": str(path),
                "relative_path": str(path.relative_to(overlay)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
        )

payload = {
    "schema_version": 1,
    "status": "effective_source_overlay_ready",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "overlay_root": str(overlay),
    "fallback_source_root": str(fallback),
    "proposed_overlay_root": str(proposed),
    "missing_helpers_in_partial_tree": missing_helpers,
    "ephemeral": True,
    "model_generated": False,
    "resume_compatible": False,
    "production_modified": False,
    "files": files,
}

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

print(f"[RTPT] Effective source overlay: {overlay}")
print(f"[RTPT] Effective source files: {len(files)}")
HIFI_SOURCE_OVERLAY_INVENTORY_PY
}

START_EPOCH="$(date +%s)"
CURRENT_DATASET=""
CURRENT_STAGE=""
FINAL_STATUS="failed"
FAILURE_REASON=""

sha256_file() {
    sha256sum "$1" | awk '{print $1}'
}

join_by() {
    local separator="$1"
    shift
    local first=1

    for value in "$@"; do
        if ((first)); then
            printf '%s' "$value"
            first=0
        else
            printf '%s%s' "$separator" "$value"
        fi
    done
}

write_parent_summary() {
    local exit_code="$1"

    python3 - \
        "$PARENT_SUMMARY" \
        "$PARENT_EVENTS" \
        "$PARENT_RUN_ID" \
        "$PIPELINE_MODE" \
        "$FROM_STAGE" \
        "$TO_STAGE" \
        "$START_EPOCH" \
        "$FINAL_STATUS" \
        "$CURRENT_DATASET" \
        "$CURRENT_STAGE" \
        "$FAILURE_REASON" \
        "$exit_code" \
        "$(join_by , "${DATASETS[@]}")" \
        "$0" \
        "${CONFIGS[@]}" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

(
    output_value,
    events_value,
    run_id,
    mode,
    from_stage,
    to_stage,
    start_epoch,
    status,
    current_dataset,
    current_stage,
    failure_reason,
    exit_code,
    datasets_value,
    runner_value,
    *config_values,
) = sys.argv[1:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


events = []
events_path = Path(events_value)

if events_path.is_file():
    for raw_line in events_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        dataset, event, event_status, elapsed, detail = raw_line.split("\t", 4)
        events.append(
            {
                "dataset": dataset,
                "event": event,
                "status": event_status,
                "wall_clock_seconds": float(elapsed),
                "detail": detail,
            }
        )

runner_path = Path(runner_value).resolve()

payload = {
    "schema_version": 2,
    "pipeline": "locked_relation_hifi_pipeline_v1",
    "implemented_stage_range": ["00", "06"],
    "stage07_or_later_invoked": False,
    "status": status,
    "run_id": run_id,
    "mode": mode,
    "from_stage": from_stage,
    "to_stage": to_stage,
    "datasets": datasets_value.split(",") if datasets_value else [],
    "locked_dataset_order": [
        "flickr8k_exp",
        "pascal50s",
        "aro_visual_genome",
    ],
    "current_dataset": current_dataset or None,
    "current_stage": current_stage or None,
    "failure_reason": failure_reason or None,
    "exit_code": int(exit_code),
    "runner": str(runner_path),
    "runner_sha256": sha256_file(runner_path),
    "configs": [
        {
            "path": str(Path(value).resolve()),
            "sha256": sha256_file(Path(value).resolve()),
        }
        for value in config_values
    ],
    "events": events,
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "wall_clock_seconds": round(time.time() - int(start_epoch), 6),
}

output = Path(output_value)
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_name(output.name + ".tmp")
temporary.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
temporary.replace(output)
PY
}

on_exit() {
    local rc=$?
    trap - EXIT

    if ((rc == 0)); then
        FINAL_STATUS="passed"
    elif [[ -z "$FAILURE_REASON" ]]; then
        FAILURE_REASON="runner exited with code $rc"
    fi

    write_parent_summary "$rc"

    echo
    echo "Parent summary: $PARENT_SUMMARY"

    exit "$rc"
}

trap on_exit EXIT

VALIDATOR_ARGS=()
for config in "${CONFIGS[@]}"; do
    VALIDATOR_ARGS+=(--config "$config")
done

SOURCE_VALIDATION="$PARENT_VALIDATION_DIR/source_validation.json"

SOURCE_VALIDATOR_COMMAND=(
    python3 "$VALIDATOR"
    "${VALIDATOR_ARGS[@]}"
    --phase source
    --mode "$PIPELINE_MODE"
    --report-json "$SOURCE_VALIDATION"
)

if [[ "$PIPELINE_RESUME" == "1" ]]; then
    SOURCE_VALIDATOR_COMMAND+=(--resume)
fi

"${SOURCE_VALIDATOR_COMMAND[@]}"

printf '%s\t%s\t%s\t%s\t%s\n' \
    "_all" \
    "configuration_source_validation" \
    "passed" \
    "0" \
    "$SOURCE_VALIDATION" \
    >> "$PARENT_EVENTS"

prepare_effective_source_overlay

for stage in 00 01 02 03 04 05 06; do
    [[ -f "${STAGE_SCRIPT[$stage]}" ]] || {
        echo "ERROR: effective stage script missing: ${STAGE_SCRIPT[$stage]}" >&2
        exit 2
    }
done

[[ -f "$VALIDATOR" ]] || {
    echo "ERROR: effective configuration validator missing: $VALIDATOR" >&2
    exit 2
}

[[ -f "$MANIFEST_STAGE" ]] || {
    echo "ERROR: effective benchmark-manifest stage missing: $MANIFEST_STAGE" >&2
    exit 2
}

run_stage() {
    local dataset="$1"
    local config="$2"
    local stage="$3"
    local dataset_run_root="$4"
    local stage_index="$5"
    local stage_total="$6"
    local dataset_index="$7"
    local dataset_total="$8"

    local name="${STAGE_NAME[$stage]}"
    local script="${STAGE_SCRIPT[$stage]}"
    local stage_run_id="${PIPELINE_DATASET_RUN_ID}_${stage}_${name}"
    local stage_log="$dataset_run_root/logs/${stage_run_id}.log"
    local stage_result="$dataset_run_root/summaries/${stage_run_id}.json"
    local started_epoch
    started_epoch="$(date +%s)"

    CURRENT_STAGE="$stage"

    local completed_before="$((stage_index - 1))"
    local elapsed_dataset="$(( $(date +%s) - DATASET_START_EPOCH ))"
    local eta="unknown"

    if ((completed_before > 0)); then
        eta="$(( (elapsed_dataset / completed_before) * (stage_total - completed_before) ))s"
    fi

    echo
    echo "============================================================"
    echo "[RTPT] Dataset $dataset_index/$dataset_total: $dataset"
    echo "[RTPT] Stage $stage_index/$stage_total: $stage $name"
    echo "[RTPT] Dataset elapsed: ${elapsed_dataset}s | estimated remaining: $eta"
    echo "============================================================"
    echo "Run ID: $stage_run_id"
    echo "Script: $script"
    echo "Config: $config"
    echo "Log:    $stage_log"

    export PIPELINE_STAGE_RUN_ID="$stage_run_id"
    export PIPELINE_RUN_ID="$stage_run_id"
    export STAGE05_RUN_ID="$stage_run_id"

    local expected_stage_summary=""
    case "$stage" in
        00)
            expected_stage_summary="$TEXT_HSG_STAGE_DIR/stage_summary.json"
            ;;
        01)
            expected_stage_summary="$RELATION_OUTPUT_DIR/merged/${DATASET}_relation_merge.summary.json"
            ;;
        02)
            expected_stage_summary="$LOG_DIR/preprocessing_${stage_run_id}.summary.json"
            ;;
        03)
            expected_stage_summary="$CANDIDATE_MASK_OUTPUT_DIR/stage03_summary.json"
            ;;
        04)
            expected_stage_summary="$CLEAN_RANK_OUTPUT_DIR/stage04_summary.json"
            ;;
        05)
            expected_stage_summary="$STAGE05_RUN_LOG_DIR/stage05_stage_summary.json"
            ;;
        06)
            expected_stage_summary="$STAGE06_OUTPUT_DIR/stage06_summary.json"
            ;;
    esac

    if [[ "${PIPELINE_TEST_FAIL_AT:-}" == "$dataset:$stage" ]]; then
        echo "INJECTED_TEST_FAILURE dataset=$dataset stage=$stage" >&2
        printf '%s\n' "injected test failure for $dataset:$stage" > "$stage_result"
        printf '%s\t%s\t%s\t%s\t%s\n' \
            "$dataset" "$stage" "injected_failure" "0" "$stage_result" \
            >> "$PARENT_EVENTS"
        return 97
    fi

    set +e
    bash "$script" "$config" 2>&1 | tee "$stage_log"
    local rc="${PIPESTATUS[0]}"
    set -e

    local elapsed="$(( $(date +%s) - started_epoch ))"
    local stage_status="passed"

    if [[ "$PIPELINE_MODE" == "preview" ]]; then
        stage_status="preview_passed"
    elif [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        stage_status="generator_dry_run_passed"
    fi

    if ((rc != 0)); then
        stage_status="failed"
    fi

    python3 - \
        "$stage_result" \
        "$dataset" \
        "$stage" \
        "$name" \
        "$stage_run_id" \
        "$PIPELINE_MODE" \
        "$stage_status" \
        "$rc" \
        "$elapsed" \
        "$script" \
        "$config" \
        "$stage_log" \
        "$expected_stage_summary" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    output_value,
    dataset,
    stage,
    name,
    run_id,
    mode,
    status,
    return_code,
    elapsed,
    script_value,
    config_value,
    log_value,
    expected_summary_value,
) = sys.argv[1:]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_fields(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, (dict, list)):
                result.update(count_fields(item, child))
            elif isinstance(item, (int, float)) and any(
                token in str(key).lower()
                for token in (
                    "count",
                    "rows",
                    "items",
                    "images",
                    "relations",
                    "generated",
                    "skipped",
                    "failed",
                )
            ):
                result[child] = item
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.update(count_fields(item, f"{prefix}[{index}]"))
    return result


script_path = Path(script_value).resolve()
config_path = Path(config_value).resolve()
log_path = Path(log_value).resolve()

stage_summary_candidates = []
if expected_summary_value:
    expected_summary = Path(expected_summary_value).resolve(strict=False)
    if expected_summary.is_file():
        stage_summary_candidates.append(expected_summary)

summary_records = []
for candidate in sorted(set(stage_summary_candidates)):
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except Exception:
        continue
    summary_records.append(
        {
            "path": str(candidate),
            "sha256": sha256_file(candidate),
            "counts": count_fields(value),
        }
    )

payload = {
    "schema_version": 1,
    "dataset": dataset,
    "stage": stage,
    "stage_name": name,
    "run_id": run_id,
    "mode": mode,
    "status": status,
    "return_code": int(return_code),
    "wall_clock_seconds": float(elapsed),
    "script": str(script_path),
    "script_sha256": sha256_file(script_path),
    "config": str(config_path),
    "config_sha256": sha256_file(config_path),
    "command": ["bash", str(script_path), str(config_path)],
    "log": str(log_path),
    "log_sha256": sha256_file(log_path) if log_path.is_file() else None,
    "detected_stage_summaries": summary_records,
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}

output = Path(output_value)
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_name(output.name + ".tmp")
temporary.write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
temporary.replace(output)
PY

    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$dataset" \
        "$stage" \
        "$stage_status" \
        "$elapsed" \
        "$stage_result" \
        >> "$PARENT_EVENTS"

    if ((rc != 0)); then
        FAILURE_REASON="dataset=$dataset stage=$stage return_code=$rc log=$stage_log"
        printf '%s\n' "$FAILURE_REASON" > "$PARENT_RUN_ROOT/failure_reason.txt"
        return "$rc"
    fi

    echo "[RTPT] Completed $dataset stage $stage in ${elapsed}s"
}

prepare_generator_dry_run_fixtures() {
    local dataset="$1"
    local source_config="$2"
    local dataset_run_root="$3"
    local fixture_root="$PARENT_FIXTURE_ROOT/$dataset"
    local fixture_config="$fixture_root/config/production_stage00_06.env"

    python3 - \
        "$dataset" \
        "$source_config" \
        "$fixture_root" \
        "$fixture_config" \
        "$PARENT_FIXTURE_INVENTORY" \
        "$PARENT_FIXTURE_CLEANUP" \
        "$EFFECTIVE_SOURCE_OVERLAY" <<'HIFI_DRY_RUN_FIXTURE_PY'
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    dataset,
    source_config_value,
    fixture_root_value,
    fixture_config_value,
    inventory_value,
    cleanup_value,
    effective_source_overlay_value,
) = sys.argv[1:]

source_config = Path(source_config_value).resolve()
fixture_root = Path(fixture_root_value).resolve()
fixture_config = Path(fixture_config_value).resolve()
inventory_path = Path(inventory_value).resolve()
cleanup_path = Path(cleanup_value).resolve()
effective_source_overlay = (
    Path(effective_source_overlay_value).resolve()
    if effective_source_overlay_value
    else None
)

fixture_root.mkdir(parents=True, exist_ok=False)
fixtures = fixture_root / "fixtures"
fixtures.mkdir(parents=True)

image_path = fixtures / "synthetic_contract_fixture.png"
image_path.write_bytes(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwC"
        "AAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
)

caption = "Synthetic contract fixture object."
caption_manifest = fixtures / "caption_manifest.jsonl"
caption_manifest.write_text(
    json.dumps(
        {
            "dataset": dataset,
            "source_key": f"{dataset}:synthetic-contract-fixture",
            "caption_id": f"{dataset}_synthetic_caption_000000",
            "caption": caption,
            "candidate": caption,
            "image_id": "synthetic_contract_fixture",
            "image_path": str(image_path),
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

image_manifest = fixtures / "image_manifest.jsonl"
image_manifest.write_text(
    json.dumps(
        {
            "dataset": dataset,
            "image_id": "synthetic_contract_fixture",
            "image_path": str(image_path),
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

text_hsg = fixtures / "text_hsg.jsonl"
text_hsg.write_text(
    json.dumps(
        {
            caption: {
                "object_0": ["object_0"],
            }
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

relation_root = fixture_root / "01_relation_extraction" / "merged"
relation_root.mkdir(parents=True)
relations = relation_root / f"{dataset}_relations.jsonl"
relations.write_text(
    json.dumps(
        {
            "dataset": dataset,
            "relation_id": f"{dataset}_synthetic_relation_000000",
            "pipeline_item_id": f"{dataset}_synthetic_item_000000",
            "caption": caption,
            "image_path": str(image_path),
            "subject": "object",
            "relation": "near",
            "object": "object",
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

stage03_manifest = fixtures / "stage03_relation_candidate_manifest.jsonl"
stage03_manifest.write_text(
    json.dumps(
        {
            "dataset": dataset,
            "relation_id": f"{dataset}_synthetic_relation_000000",
            "pipeline_item_id": f"{dataset}_synthetic_item_000000",
            "candidate_uid": f"{dataset}_synthetic_candidate_000000",
            "pair_key": f"{dataset}_synthetic_pair_000000",
            "image_path": str(image_path),
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

stage04_root = fixtures / "stage04_contract_root"
stage04_root.mkdir()
(stage04_root / "SYNTHETIC_CONTRACT_FIXTURE.json").write_text(
    json.dumps(
        {
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

stage06_input = fixtures / "canonical_verifier_input.jsonl"
stage06_input.write_text(
    json.dumps(
        {
            "dataset": dataset,
            "relation_id": f"{dataset}_synthetic_relation_000000",
            "pipeline_item_id": f"{dataset}_synthetic_item_000000",
            "candidate_uid": f"{dataset}_synthetic_candidate_000000",
            "pair_key": f"{dataset}_synthetic_pair_000000",
            "caption": caption,
            "image_path": str(image_path),
            "subject": "object",
            "relation": "near",
            "object": "object",
            "synthetic_contract_fixture": True,
            "model_generated": False,
            "resume_compatible": False,
        },
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

flat_dir = fixtures / "images_flat"
flat_dir.mkdir()
(flat_dir / image_path.name).symlink_to(image_path)

prepare_summary = fixtures / "prepare_flat_images_summary.json"
manifest_sha = hashlib.sha256(image_manifest.read_bytes()).hexdigest()
prepare_summary.write_text(
    json.dumps(
        {
            "status": "passed",
            "manifest_sha256": manifest_sha,
            "flat_image_dir": str(flat_dir),
            "unique_images": 1,
            "wall_clock_seconds": 0.0,
            "synthetic_contract_fixture": True,
            "resume_compatible": False,
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)

fixture_config.parent.mkdir(parents=True)
fixture_config.write_text(
    source_config.read_text(encoding="utf-8")
    + "\n# Ephemeral generator-dry-run overrides.\n"
    + f'PIPELINE_DATASET_ROOT="{fixture_root / "dataset_root"}"\n'
    + f'BENCHMARK_MANIFEST_ROOT="{fixture_root / "benchmark_manifest"}"\n'
    + f'CAPTION_MANIFEST="{caption_manifest}"\n'
    + f'IMG_MANIFEST="{image_manifest}"\n'
    + f'BENCHMARK_MANIFEST_SUMMARY="{fixture_root / "benchmark_manifest" / "summary.json"}"\n'
    + f'BENCHMARK_MANIFEST_VALIDATION="{fixture_root / "benchmark_manifest" / "validation.json"}"\n'
    + f'ARO_CROP_ROOT="{fixture_root / "benchmark_manifest" / "aro_relation_crops"}"\n'
    + f'PIPELINE_LOG_DIR="{fixture_root / "logs" / "pipeline"}"\n'
    + f'PIPELINE_SUMMARY_DIR="{fixture_root / "summaries" / "pipeline"}"\n'
    + f'PIPELINE_WORK_ROOT="{fixture_root / "work" / "pipeline"}"\n'
    + f'PIPELINE_SHARD_ROOT="{fixture_root / "shards" / "pipeline"}"\n'
    + f'PIPELINE_RESUME_ROOT="{fixture_root / "resume" / "pipeline"}"\n'
    + f'TEXT_HSG_STAGE_DIR="{fixture_root / "00_text_hsg"}"\n'
    + f'TEXT_HSG_JSONL="{text_hsg}"\n'
    + f'RELATION_OUTPUT_DIR="{fixture_root / "01_relation_extraction"}"\n'
    + f'RELATIONS_JSONL="{relations}"\n'
    + f'OUT_ROOT="{fixture_root / "02_preprocessing"}"\n'
    + f'IMG_FLAT_DIR="{flat_dir}"\n'
    + f'LOG_DIR="{fixture_root / "logs" / "02_preprocessing"}"\n'
    + f'PREPARE_FLAT_SUMMARY_JSON="{prepare_summary}"\n'
    + f'STAGE_SUMMARY_DIR="{fixture_root / "summaries" / "02_preprocessing"}"\n'
    + f'PREPROCESS_WORK_ROOT="{fixture_root / "work" / "02_preprocessing"}"\n'
    + f'SAM_OUT_DIR="{fixture_root / "02_preprocessing" / "SAM"}"\n'
    + f'ONEFORMER_OUT_DIR="{fixture_root / "02_preprocessing" / "OneFormer"}"\n'
    + f'SALIENCY_OUT_DIR="{fixture_root / "02_preprocessing" / "Saliency"}"\n'
    + f'GLOB_IMG_FEAT_DIR="{fixture_root / "02_preprocessing" / "img_feats"}"\n'
    + f'DEPTH_MAP_OUT_DIR="{fixture_root / "02_preprocessing" / "depth_maps"}"\n'
    + f'GLIP_RAW_OUT_DIR="{fixture_root / "02_preprocessing" / "GLIP"}"\n'
    + f'GLIP_WITH_SAM_OUT_DIR="{fixture_root / "02_preprocessing" / "GLIP_with_SAM"}"\n'
    + f'CANDIDATE_MASK_OUTPUT_DIR="{fixture_root / "03_candidate_masks"}"\n'
    + f'CLEAN_RANK_OUTPUT_DIR="{fixture_root / "04_clean_rank_pairs"}"\n'
    + f'STAGE05_STAGE04_ROOT="{stage04_root}"\n'
    + f'STAGE05_STAGE03_MANIFEST="{stage03_manifest}"\n'
    + f'STAGE05_OUTPUT_ROOT="{fixture_root / "05_verifier_crops"}"\n'
    + f'STAGE05_RUN_LOG_DIR="{fixture_root / "logs" / "05_verifier_crops"}"\n'
    + f'STAGE06_INPUT_JSONL="{stage06_input}"\n'
    + f'STAGE06_OUTPUT_DIR="{fixture_root / "06_qwen_verifier"}"\n'
    + 'PIPELINE_LIVE_CHILD_LOGS="0"\n'
    + 'PIPELINE_RESUME="0"\n'
    + 'RELATION_NUM_SHARDS="1"\n'
    + 'RELATION_GPU_GROUPS="0"\n'
    + 'RELATION_MAX_WORKERS="1"\n'
    + 'DRY_RUN_FIXTURE_SYNTHETIC="1"\n'
    + 'DRY_RUN_FIXTURE_RESUME_COMPATIBLE="0"\n',
    encoding="utf-8",
)

for directory in (
    fixture_root / "dataset_root",
    fixture_root / "logs" / "pipeline",
    fixture_root / "summaries" / "pipeline",
    fixture_root / "work" / "pipeline",
    fixture_root / "shards" / "pipeline",
    fixture_root / "resume" / "pipeline",
    fixture_root / "logs" / "02_preprocessing",
    fixture_root / "logs" / "05_verifier_crops",
):
    directory.mkdir(parents=True, exist_ok=True)

files = []
for path in sorted(fixture_root.rglob("*")):
    if path.is_file() and not path.is_symlink():
        files.append(
            {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
        )

if inventory_path.is_file():
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
else:
    inventory = {
        "schema_version": 2,
        "fixture_contract": "synthetic_dependency_contract_v2",
        "synthetic": True,
        "synthetic_contract_fixtures": True,
        "model_generated": False,
        "resume_compatible": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": [],
        "files": [],
        "effective_source_overlay": (
            str(effective_source_overlay)
            if effective_source_overlay is not None
            else None
        ),
    }

inventory["files"].extend(files)
inventory["datasets"].append(
    {
        "dataset": dataset,
        "fixture_root": str(fixture_root),
        "fixture_config": str(fixture_config),
        "stage_specific_overrides": {
            "TEXT_HSG_NUM_SHARDS": 16,
            "RELATION_NUM_SHARDS": 1,
            "RELATION_GPU_GROUPS": "0",
            "RELATION_MAX_WORKERS": 1,
        },
        "files": files,
    }
)
inventory_path.parent.mkdir(parents=True, exist_ok=True)
inventory_path.write_text(
    json.dumps(inventory, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

cleanup_lines = [
    "#!/usr/bin/env bash",
    "set -Eeuo pipefail",
    f"FIXTURE_TARGET={str(fixture_root.parent)!r}",
    "case \"$FIXTURE_TARGET\" in",
    f"  {str(fixture_root.parent)!r}) ;;",
    "  *) echo 'Refusing unexpected fixture cleanup target' >&2; exit 2 ;;",
    "esac",
    "rm -rf -- \"$FIXTURE_TARGET\"",
]

if effective_source_overlay is not None:
    cleanup_lines.extend(
        [
            f"SOURCE_OVERLAY={str(effective_source_overlay)!r}",
            "case \"$SOURCE_OVERLAY\" in",
            f"  {str(effective_source_overlay)!r}) ;;",
            "  *) echo 'Refusing unexpected source-overlay cleanup target' >&2; exit 2 ;;",
            "esac",
            "rm -rf -- \"$SOURCE_OVERLAY\"",
        ]
    )

cleanup_lines.append(
    "echo 'Generator dry-run fixtures and effective source overlay removed.'"
)
cleanup_path.write_text(
    "\n".join(cleanup_lines) + "\n",
    encoding="utf-8",
)
cleanup_path.chmod(0o700)

print(fixture_config)
HIFI_DRY_RUN_FIXTURE_PY
}

refresh_generator_dry_run_inventories() {
    python3 - \
        "$PARENT_FIXTURE_ROOT" \
        "$PARENT_FIXTURE_INVENTORY" \
        "$EFFECTIVE_SOURCE_OVERLAY" \
        "$PARENT_SUMMARY_DIR/effective_source_overlay_inventory.json" <<'HIFI_REFRESH_DRY_RUN_INVENTORY_PY'
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

fixture_root = Path(sys.argv[1]).resolve()
fixture_inventory_path = Path(sys.argv[2]).resolve()
overlay_root = Path(sys.argv[3]).resolve()
overlay_inventory_path = Path(sys.argv[4]).resolve()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory_tree(root: Path) -> tuple[list[dict], list[dict]]:
    files: list[dict] = []
    symlinks: list[dict] = []
    if not root.is_dir():
        return files, symlinks
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            symlinks.append(
                {
                    "path": str(path),
                    "target": str(path.readlink()),
                }
            )
        elif path.is_file():
            files.append(
                {
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return files, symlinks


fixture_inventory = json.loads(
    fixture_inventory_path.read_text(encoding="utf-8")
)
fixture_files, fixture_symlinks = inventory_tree(fixture_root)
fixture_inventory["files"] = fixture_files
fixture_inventory["symlinks"] = fixture_symlinks
fixture_inventory["finalized_after_stage_visits"] = True
fixture_inventory["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()

for dataset_row in fixture_inventory.get("datasets", []):
    dataset_root = Path(dataset_row["fixture_root"]).resolve()
    dataset_files, dataset_symlinks = inventory_tree(dataset_root)
    dataset_row["files"] = dataset_files
    dataset_row["symlinks"] = dataset_symlinks

fixture_inventory_path.write_text(
    json.dumps(fixture_inventory, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

overlay_inventory = json.loads(
    overlay_inventory_path.read_text(encoding="utf-8")
)
overlay_files, overlay_symlinks = inventory_tree(overlay_root)
overlay_inventory["files"] = overlay_files
overlay_inventory["symlinks"] = overlay_symlinks
overlay_inventory["finalized_after_stage_visits"] = True
overlay_inventory["finalized_at_utc"] = datetime.now(timezone.utc).isoformat()
overlay_inventory_path.write_text(
    json.dumps(overlay_inventory, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

print(
    "[RTPT] Finalized generator-dry-run inventories: "
    f"fixtures={len(fixture_files)} files/{len(fixture_symlinks)} symlinks, "
    f"source_overlay={len(overlay_files)} files/{len(overlay_symlinks)} symlinks"
)
HIFI_REFRESH_DRY_RUN_INVENTORY_PY
}

run_dataset() (
    set -Eeuo pipefail

    local dataset="$1"
    local config="$2"
    local dataset_index="$3"
    local dataset_total="$4"

    set -a
    # shellcheck disable=SC1090
    source "$config"
    set +a

    [[ "$DATASET" == "$dataset" ]] || {
        echo "ERROR: config DATASET=$DATASET does not match requested $dataset" >&2
        exit 2
    }

    export PIPELINE_MODE
    export PIPELINE_RESUME
    export PIPELINE_FORCE=0
    export PIPELINE_PARENT_RUN_ID="$PARENT_RUN_ID"
    export PIPELINE_DATASET_RUN_ID="${PARENT_RUN_ID}_${dataset}"
    export PIPELINE_GPU_IDS="${PIPELINE_GPU_IDS:-0}"

    local dataset_run_root="$PARENT_RUN_ROOT/datasets/$dataset"
    mkdir -p \
        "$dataset_run_root/logs" \
        "$dataset_run_root/summaries" \
        "$dataset_run_root/configuration_validation"

    DATASET_START_EPOCH="$(date +%s)"
    export DATASET_START_EPOCH

    echo
    echo "################################################################"
    echo "[RTPT] Dataset $dataset_index/$dataset_total: $dataset"
    echo "[RTPT] Dataset run ID: $PIPELINE_DATASET_RUN_ID"
    echo "################################################################"

    local manifest_log="$dataset_run_root/logs/${PIPELINE_DATASET_RUN_ID}_benchmark_manifest.log"
    local manifest_start
    manifest_start="$(date +%s)"

    set +e
    bash "$MANIFEST_STAGE" "$config" 2>&1 | tee "$manifest_log"
    local manifest_rc="${PIPESTATUS[0]}"
    set -e

    local manifest_elapsed="$(( $(date +%s) - manifest_start ))"
    local manifest_status="passed"

    if [[ "$PIPELINE_MODE" == "preview" ]]; then
        manifest_status="preview_passed"
    elif [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        manifest_status="generator_dry_run_passed"
    fi

    if ((manifest_rc != 0)); then
        manifest_status="failed"
    fi

    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$dataset" \
        "benchmark_manifest" \
        "$manifest_status" \
        "$manifest_elapsed" \
        "$manifest_log" \
        >> "$PARENT_EVENTS"

    if ((manifest_rc != 0)); then
        FAILURE_REASON="dataset=$dataset benchmark_manifest return_code=$manifest_rc log=$manifest_log"
        printf '%s\n' "$FAILURE_REASON" > "$PARENT_RUN_ROOT/failure_reason.txt"
        echo "ERROR: benchmark manifest stage failed for $dataset" >&2
        exit "$manifest_rc"
    fi

    local active_config="$config"

    if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        active_config="$(
            prepare_generator_dry_run_fixtures \
                "$dataset" \
                "$config" \
                "$dataset_run_root"
        )"

        printf '%s\t%s\t%s\t%s\t%s\n' \
            "$dataset" \
            "contract_fixtures" \
            "synthetic_nonresume" \
            "0" \
            "$active_config" \
            >> "$PARENT_EVENTS"

        echo "[RTPT] Synthetic downstream contract fixtures: $active_config"
    fi

    if [[ "$PIPELINE_MODE" == "real" ]]; then
        local complete_report
        complete_report="$dataset_run_root/configuration_validation/complete.json"

        COMPLETE_VALIDATOR_COMMAND=(
            python3 "$VALIDATOR"
            --config "$config"
            --phase complete
            --mode "$PIPELINE_MODE"
            --report-json "$complete_report"
        )

        if [[ "$PIPELINE_RESUME" == "1" ]]; then
            COMPLETE_VALIDATOR_COMMAND+=(--resume)
        fi

        "${COMPLETE_VALIDATOR_COMMAND[@]}"
    fi

    local selected_stages=()
    local stage

    for stage in 00 01 02 03 04 05 06; do
        if (( 10#$stage >= 10#$FROM_STAGE && 10#$stage <= 10#$TO_STAGE )); then
            selected_stages+=("$stage")
        fi
    done

    local stage_total="${#selected_stages[@]}"
    local stage_index=0

    for stage in "${selected_stages[@]}"; do
        stage_index="$((stage_index + 1))"

        run_stage \
            "$dataset" \
            "$active_config" \
            "$stage" \
            "$dataset_run_root" \
            "$stage_index" \
            "$stage_total" \
            "$dataset_index" \
            "$dataset_total"
    done

    local dataset_elapsed="$(( $(date +%s) - DATASET_START_EPOCH ))"

    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$dataset" \
        "dataset_complete" \
        "passed" \
        "$dataset_elapsed" \
        "$dataset_run_root" \
        >> "$PARENT_EVENTS"

    echo "[RTPT] Dataset $dataset completed in ${dataset_elapsed}s"
)

echo "============================================================"
echo "LOCKED RELATION-AWARE HIFI PIPELINE — STAGES 00–06"
echo "============================================================"
echo "Parent run ID: $PARENT_RUN_ID"
echo "Datasets:      $(join_by , "${DATASETS[@]}")"
echo "Stage range:   $FROM_STAGE..$TO_STAGE"
echo "Mode:          $PIPELINE_MODE"
echo "Resume:        $PIPELINE_RESUME"
echo "Run root:      $PARENT_RUN_ROOT"
echo "Stage 07+:     DISABLED"
echo "============================================================"

dataset_total="${#DATASETS[@]}"
dataset_index=0

for dataset in "${DATASETS[@]}"; do
    dataset_index="$((dataset_index + 1))"
    CURRENT_DATASET="$dataset"
    CURRENT_STAGE=""

    config="${CONFIGS[$((dataset_index - 1))]}"

    set +e
    run_dataset \
        "$dataset" \
        "$config" \
        "$dataset_index" \
        "$dataset_total"
    rc=$?
    set -e

    if ((rc != 0)); then
        if [[ -f "$PARENT_RUN_ROOT/failure_reason.txt" ]]; then
            FAILURE_REASON="$(cat "$PARENT_RUN_ROOT/failure_reason.txt")"
        else
            FAILURE_REASON="dataset=$dataset failed with return code $rc"
        fi
        exit "$rc"
    fi
done

CURRENT_DATASET=""
CURRENT_STAGE=""
FINAL_STATUS="passed"

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    refresh_generator_dry_run_inventories
    echo "Generator dry-run fixture inventory: $PARENT_FIXTURE_INVENTORY"
    echo "Explicit fixture cleanup command: bash $PARENT_FIXTURE_CLEANUP"
fi

echo
echo "============================================================"
echo "ALL REQUESTED DATASETS AND STAGES COMPLETED"
echo "============================================================"
echo "Parent summary: $PARENT_SUMMARY"
