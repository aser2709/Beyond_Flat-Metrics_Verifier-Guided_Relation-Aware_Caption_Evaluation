#!/usr/bin/env bash

set -Eeuo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 CONFIG_ENV" >&2
    exit 2
fi

CONFIG_ENV="$1"
if [[ ! -f "${CONFIG_ENV}" ]]; then
    echo "Configuration file does not exist: ${CONFIG_ENV}" >&2
    exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG_ENV}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREPARE="${SCRIPT_DIR}/prepare_clean_rank_manifest.py"
WORKER="${SCRIPT_DIR}/run_clean_rank_pair_item.py"
LAUNCHER="${SCRIPT_DIR}/run_clean_rank_pairs_sharded.py"
VALIDATOR="${SCRIPT_DIR}/validate_clean_rank_pair_outputs.py"
CORE="${SCRIPT_DIR}/relcf_113_clean_real_mask_recovery_pairs.py"

: "${CANDIDATE_MASK_OUTPUT_DIR:?CANDIDATE_MASK_OUTPUT_DIR is required}"
: "${CLEAN_RANK_OUTPUT_DIR:?CLEAN_RANK_OUTPUT_DIR is required}"

DATASET="${DATASET:-dataset}"
CLEAN_RANK_NUM_SHARDS="${CLEAN_RANK_NUM_SHARDS:-1}"
CLEAN_RANK_PARALLEL_SHARDS="${CLEAN_RANK_PARALLEL_SHARDS:-1}"
CLEAN_RANK_FORCE="${CLEAN_RANK_FORCE:-0}"
PIPELINE_MODE="${PIPELINE_MODE:-real}"

LOCKED_TOP_K=20
REQUESTED_TOP_K="${CLEAN_RANK_TOP_PAIRS:-$LOCKED_TOP_K}"

if [[ "$REQUESTED_TOP_K" != "$LOCKED_TOP_K" ]]; then
    echo         "Stage04 Top-K is locked to $LOCKED_TOP_K; "         "requested $REQUESTED_TOP_K" >&2
    exit 2
fi

CLEAN_RANK_TOP_PAIRS="$LOCKED_TOP_K"
CLEAN_RANK_RENDER_PAIR_LIMIT="${CLEAN_RANK_RENDER_PAIR_LIMIT:-20}"
CLEAN_RANK_CLUSTER_IOU="${CLEAN_RANK_CLUSTER_IOU:-0.72}"
CLEAN_RANK_CLUSTER_CONTAINMENT="${CLEAN_RANK_CLUSTER_CONTAINMENT:-0.88}"
CLEAN_RANK_CLUSTER_CENTER="${CLEAN_RANK_CLUSTER_CENTER:-0.025}"
CLEAN_RANK_CLUSTER_AREA_RATIO="${CLEAN_RANK_CLUSTER_AREA_RATIO:-0.62}"
CLEAN_RANK_CROSS_ROLE_DUPLICATE_IOU="${CLEAN_RANK_CROSS_ROLE_DUPLICATE_IOU:-0.85}"
CLEAN_RANK_CROSS_ROLE_DUPLICATE_CONTAINMENT="${CLEAN_RANK_CROSS_ROLE_DUPLICATE_CONTAINMENT:-0.94}"
CLEAN_RANK_CROSS_ROLE_DUPLICATE_AREA_RATIO="${CLEAN_RANK_CROSS_ROLE_DUPLICATE_AREA_RATIO:-0.75}"
CLEAN_RANK_CROSS_ROLE_DUPLICATE_CENTER="${CLEAN_RANK_CROSS_ROLE_DUPLICATE_CENTER:-0.015}"

STAGE03_ROOT="$(realpath -m "${CANDIDATE_MASK_OUTPUT_DIR}")"
OUTPUT_ROOT="$(realpath -m "${CLEAN_RANK_OUTPUT_DIR}")"

if [[ "${OUTPUT_ROOT}" == "${STAGE03_ROOT}" || "${OUTPUT_ROOT}" == "${STAGE03_ROOT}"/* ]]; then
    echo "Stage04 output must not be inside Stage03 input: ${OUTPUT_ROOT}" >&2
    exit 2
fi

for REQUIRED in "${PREPARE}" "${WORKER}" "${LAUNCHER}" "${VALIDATOR}" "${CORE}"; do
    if [[ ! -f "${REQUIRED}" ]]; then
        echo "Missing Stage04 implementation file: ${REQUIRED}" >&2
        exit 2
    fi
done

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo             "Unsupported Stage04 PIPELINE_MODE=$PIPELINE_MODE"             >&2
        echo             "Allowed modes: preview, generator_dry_run, real"             >&2
        exit 2
        ;;
esac

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

if [[ "$PIPELINE_MODE" == "preview" ||
      "$PIPELINE_MODE" == "generator_dry_run" ]]
then
    PREVIEW_MANIFEST="$OUTPUT_ROOT/manifest/clean_rank_manifest.jsonl"
    PREVIEW_MANIFEST_SUMMARY="$OUTPUT_ROOT/manifest/clean_rank_manifest_summary.json"
    PREVIEW_LAUNCHER_SUMMARY="$OUTPUT_ROOT/clean_rank_launcher_summary.json"
    PREVIEW_VALIDATION_SUMMARY="$OUTPUT_ROOT/clean_rank_validation.json"

    PREVIEW_PREPARE=(
        python -u "$PREPARE"
        --stage03-output-root "$STAGE03_ROOT"
        --output-jsonl "$PREVIEW_MANIFEST"
        --summary-json "$PREVIEW_MANIFEST_SUMMARY"
    )

    PREVIEW_LAUNCH=(
        python -u "$LAUNCHER"
        --manifest "$PREVIEW_MANIFEST"
        --output-root "$OUTPUT_ROOT"
        --worker "$WORKER"
        --core "$CORE"
        --validator "$VALIDATOR"
        --num-shards "$CLEAN_RANK_NUM_SHARDS"
        --parallel-shards "$CLEAN_RANK_PARALLEL_SHARDS"
        --logs-dir "$OUTPUT_ROOT/logs"
        --summary-json "$PREVIEW_LAUNCHER_SUMMARY"
        --cluster-iou "$CLEAN_RANK_CLUSTER_IOU"
        --cluster-containment "$CLEAN_RANK_CLUSTER_CONTAINMENT"
        --cluster-center "$CLEAN_RANK_CLUSTER_CENTER"
        --cluster-area-ratio "$CLEAN_RANK_CLUSTER_AREA_RATIO"
        --cross-role-duplicate-iou "$CLEAN_RANK_CROSS_ROLE_DUPLICATE_IOU"
        --cross-role-duplicate-containment "$CLEAN_RANK_CROSS_ROLE_DUPLICATE_CONTAINMENT"
        --cross-role-duplicate-area-ratio "$CLEAN_RANK_CROSS_ROLE_DUPLICATE_AREA_RATIO"
        --cross-role-duplicate-center "$CLEAN_RANK_CROSS_ROLE_DUPLICATE_CENTER"
        --top-pairs "$LOCKED_TOP_K"
        --render-pair-limit "$CLEAN_RANK_RENDER_PAIR_LIMIT"
    )

    PREVIEW_VALIDATE=(
        python -u "$VALIDATOR"
        --manifest "$PREVIEW_MANIFEST"
        --output-root "$OUTPUT_ROOT"
        --core "$CORE"
        --summary-json "$PREVIEW_VALIDATION_SUMMARY"
    )

    echo "STAGE04_MODE=$PIPELINE_MODE"
    echo "STAGE04_LOCKED_TOP_K=$LOCKED_TOP_K"

    echo "PREPARE COMMAND:"
    print_command "${PREVIEW_PREPARE[@]}"

    echo "LAUNCH COMMAND:"
    print_command "${PREVIEW_LAUNCH[@]}"

    echo "VALIDATE COMMAND:"
    print_command "${PREVIEW_VALIDATE[@]}"

    if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        DRY_RUN_PYCACHE="${TMPDIR:-/tmp}/stage04_pycache_$$"

        PYTHONPYCACHEPREFIX="$DRY_RUN_PYCACHE"             python -m py_compile                 "$CORE"                 "$VALIDATOR"                 "$WORKER"                 "$LAUNCHER"                 "$PREPARE"

        rm -rf -- "$DRY_RUN_PYCACHE"

        echo "runtime_initialized=false"
        echo "model_initialized=false"
        echo "inference_started=false"
        echo "generated_outputs=0"
        echo "STAGE04_GENERATOR_DRY_RUN_STATUS=passed"
    else
        echo "STAGE04_PREVIEW_STATUS=passed"
    fi

    exit 0
fi

START_TIME_NS="$(python - <<'PY_STAGE04_START'
import time
print(time.time_ns())
PY_STAGE04_START
)"
START_UTC="$(python - <<'PY_STAGE04_START_UTC'
from datetime import datetime, timezone
print(datetime.now(timezone.utc).isoformat())
PY_STAGE04_START_UTC
)"
mkdir -p "${OUTPUT_ROOT}/manifest" "${OUTPUT_ROOT}/logs"

MANIFEST="${OUTPUT_ROOT}/manifest/clean_rank_manifest.jsonl"
MANIFEST_SUMMARY="${OUTPUT_ROOT}/manifest/clean_rank_manifest_summary.json"
LAUNCHER_SUMMARY="${OUTPUT_ROOT}/clean_rank_launcher_summary.json"
VALIDATION_SUMMARY="${OUTPUT_ROOT}/clean_rank_validation.json"
STAGE_SUMMARY="${OUTPUT_ROOT}/stage04_summary.json"

printf '%s\n' "[RTPT] Stage04 wrapper | stage 1/4 | preparing manifest"
python -u "${PREPARE}" \
    --stage03-output-root "${STAGE03_ROOT}" \
    --output-jsonl "${MANIFEST}" \
    --summary-json "${MANIFEST_SUMMARY}"
PREPARE_RC=$?
if [[ ${PREPARE_RC} -ne 0 ]]; then
    echo "STAGE04_WRAPPER_STATUS=manifest_failed"
    exit ${PREPARE_RC}
fi

RELATION_COUNT="$(python - "${MANIFEST_SUMMARY}" <<'PY_COUNT'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
print(int(json.loads(p.read_text(encoding="utf-8"))["counts"]["relation_rows"]))
PY_COUNT
)"
if [[ "${RELATION_COUNT}" -le 0 ]]; then
    echo "Manifest relation count is invalid: ${RELATION_COUNT}" >&2
    exit 2
fi

if [[ "${CLEAN_RANK_NUM_SHARDS}" -gt "${RELATION_COUNT}" ]]; then
    CLEAN_RANK_NUM_SHARDS="${RELATION_COUNT}"
fi
if [[ "${CLEAN_RANK_PARALLEL_SHARDS}" -gt "${CLEAN_RANK_NUM_SHARDS}" ]]; then
    CLEAN_RANK_PARALLEL_SHARDS="${CLEAN_RANK_NUM_SHARDS}"
fi
if [[ "${CLEAN_RANK_NUM_SHARDS}" -lt 1 || "${CLEAN_RANK_PARALLEL_SHARDS}" -lt 1 ]]; then
    echo "Shard counts must be positive" >&2
    exit 2
fi

printf '%s\n' "[RTPT] Stage04 wrapper | stage 2/4 | launching ${CLEAN_RANK_NUM_SHARDS} shard(s)"
LAUNCH_COMMAND=(
    python -u "${LAUNCHER}"
    --manifest "${MANIFEST}"
    --output-root "${OUTPUT_ROOT}"
    --worker "${WORKER}"
    --core "${CORE}"
    --validator "${VALIDATOR}"
    --num-shards "${CLEAN_RANK_NUM_SHARDS}"
    --parallel-shards "${CLEAN_RANK_PARALLEL_SHARDS}"
    --logs-dir "${OUTPUT_ROOT}/logs"
    --summary-json "${LAUNCHER_SUMMARY}"
    --cluster-iou "${CLEAN_RANK_CLUSTER_IOU}"
    --cluster-containment "${CLEAN_RANK_CLUSTER_CONTAINMENT}"
    --cluster-center "${CLEAN_RANK_CLUSTER_CENTER}"
    --cluster-area-ratio "${CLEAN_RANK_CLUSTER_AREA_RATIO}"
    --cross-role-duplicate-iou "${CLEAN_RANK_CROSS_ROLE_DUPLICATE_IOU}"
    --cross-role-duplicate-containment "${CLEAN_RANK_CROSS_ROLE_DUPLICATE_CONTAINMENT}"
    --cross-role-duplicate-area-ratio "${CLEAN_RANK_CROSS_ROLE_DUPLICATE_AREA_RATIO}"
    --cross-role-duplicate-center "${CLEAN_RANK_CROSS_ROLE_DUPLICATE_CENTER}"
    --top-pairs "${CLEAN_RANK_TOP_PAIRS}"
    --render-pair-limit "${CLEAN_RANK_RENDER_PAIR_LIMIT}"
)
if [[ "${CLEAN_RANK_FORCE}" == "1" ]]; then
    LAUNCH_COMMAND+=(--force)
fi
"${LAUNCH_COMMAND[@]}"
LAUNCHER_RC=$?

printf '%s\n' "[RTPT] Stage04 wrapper | stage 3/4 | validating outputs"
python -u "${VALIDATOR}" \
    --manifest "${MANIFEST}" \
    --output-root "${OUTPUT_ROOT}" \
    --core "${CORE}" \
    --summary-json "${VALIDATION_SUMMARY}"
VALIDATION_RC=$?

printf '%s\n' "[RTPT] Stage04 wrapper | stage 4/4 | writing stage summary"
FINISH_TIME_NS="$(python - <<'PY_STAGE04_FINISH'
import time
print(time.time_ns())
PY_STAGE04_FINISH
)"
FINISH_UTC="$(python - <<'PY_STAGE04_FINISH_UTC'
from datetime import datetime, timezone
print(datetime.now(timezone.utc).isoformat())
PY_STAGE04_FINISH_UTC
)"
WALL_CLOCK="$(python - "${START_TIME_NS}" "${FINISH_TIME_NS}" <<'PY_STAGE04_ELAPSED'
import sys

started_ns = int(sys.argv[1])
finished_ns = int(sys.argv[2])
elapsed_seconds = max((finished_ns - started_ns) / 1_000_000_000.0, 1e-9)
print(f"{elapsed_seconds:.9f}")
PY_STAGE04_ELAPSED
)"

python - \
    "${STAGE_SUMMARY}" \
    "${DATASET}" \
    "${START_UTC}" \
    "${FINISH_UTC}" \
    "${WALL_CLOCK}" \
    "${MANIFEST}" \
    "${MANIFEST_SUMMARY}" \
    "${LAUNCHER_SUMMARY}" \
    "${VALIDATION_SUMMARY}" \
    "${PREPARE_RC}" \
    "${LAUNCHER_RC}" \
    "${VALIDATION_RC}" \
    "${CORE}" \
    "${WORKER}" \
    "${LAUNCHER}" \
    "${VALIDATOR}" \
    "${PREPARE}" <<'PY_SUMMARY'
import hashlib, json, pathlib, sys
(
    output_path, dataset, started, finished, wall_clock,
    manifest, manifest_summary, launcher_summary, validation_summary,
    prepare_rc, launcher_rc, validation_rc,
    core, worker, launcher, validator, prepare,
) = sys.argv[1:]

def read_json(path):
    p = pathlib.Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

launcher_payload = read_json(launcher_summary)
validation_payload = read_json(validation_summary)
status = "complete" if int(prepare_rc) == 0 and int(launcher_rc) == 0 and int(validation_rc) == 0 and validation_payload.get("status") == "passed" else "failed"
payload = {
    "schema_version": 1,
    "stage": "04_clean_rank_pairs",
    "status": status,
    "dataset": dataset,
    "started_at_utc": started,
    "finished_at_utc": finished,
    "wall_clock_seconds": float(wall_clock),
    "manifest": manifest,
    "manifest_summary": manifest_summary,
    "launcher_summary": launcher_summary,
    "validation_summary": validation_summary,
    "return_codes": {
        "prepare_manifest": int(prepare_rc),
        "launcher": int(launcher_rc),
        "validator": int(validation_rc),
    },
    "counts": validation_payload.get("counts", launcher_payload.get("counts", {})),
    "implementation": {
        "core": {"path": core, "sha256": sha(core)},
        "worker": {"path": worker, "sha256": sha(worker)},
        "launcher": {"path": launcher, "sha256": sha(launcher)},
        "validator": {"path": validator, "sha256": sha(validator)},
        "manifest_builder": {"path": prepare, "sha256": sha(prepare)},
    },
}
p = pathlib.Path(output_path)
t = p.with_name(p.name + ".tmp")
t.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
t.replace(p)
print(f"STAGE04_SUMMARY_STATUS={status}")
print(f"STAGE04_SUMMARY={p}")
PY_SUMMARY

if [[ ${LAUNCHER_RC} -ne 0 || ${VALIDATION_RC} -ne 0 ]]; then
    echo "STAGE04_WRAPPER_STATUS=failed"
    exit 1
fi

echo "STAGE04_WRAPPER_STATUS=complete"
echo "STAGE04_RELATION_COUNT=${RELATION_COUNT}"
echo "STAGE04_OUTPUT_ROOT=${OUTPUT_ROOT}"
exit 0
