#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-}"
if [[ -z "${CONFIG}" || ! -f "${CONFIG}" ]]; then
    echo "Usage: $0 STAGE05_CONFIG.env" >&2
    exit 2
fi

# shellcheck disable=SC1090
source "${CONFIG}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RENDERER="${SCRIPT_DIR}/relcf_117_prepare_direct_mask_locked_crops.py"
BUILDER="${SCRIPT_DIR}/relcf_51_build_standard_benchmark_outline_crops_v3.py"
PREPARE="${SCRIPT_DIR}/prepare_verifier_crop_manifest.py"
WORKER="${SCRIPT_DIR}/run_verifier_crop_shard.py"
LAUNCHER="${SCRIPT_DIR}/run_verifier_crops_sharded.py"
MERGER="${SCRIPT_DIR}/merge_verifier_crop_shards.py"
VALIDATOR="${SCRIPT_DIR}/validate_verifier_crop_outputs.py"

: "${STAGE05_STAGE04_ROOT:?missing STAGE05_STAGE04_ROOT}"
: "${STAGE05_STAGE03_MANIFEST:?missing STAGE05_STAGE03_MANIFEST}"
: "${STAGE05_OUTPUT_ROOT:?missing STAGE05_OUTPUT_ROOT}"
: "${STAGE05_RUN_LOG_DIR:?missing STAGE05_RUN_LOG_DIR}"

STAGE05_NUM_SHARDS="${STAGE05_NUM_SHARDS:-4}"
STAGE05_PARALLEL_SHARDS="${STAGE05_PARALLEL_SHARDS:-4}"
STAGE05_FORCE="${STAGE05_FORCE:-0}"
STAGE05_MAX_RENDERED_CANDIDATES_PER_RELATION="${STAGE05_MAX_RENDERED_CANDIDATES_PER_RELATION:-10}"
STAGE05_MIN_CROP_SIDE_PX="${STAGE05_MIN_CROP_SIDE_PX:-96}"
PIPELINE_MODE="${PIPELINE_MODE:-real}"

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: unsupported Stage 05 PIPELINE_MODE=$PIPELINE_MODE" >&2
        echo "Allowed modes: preview, generator_dry_run, real" >&2
        exit 2
        ;;
esac

if [[ "${STAGE05_FORCE}" != "0" ]]; then
    echo "SAFETY_STOP=stage05_force_is_not_supported"
    exit 3
fi

for REQUIRED in \
    "$RENDERER" \
    "$BUILDER" \
    "$PREPARE" \
    "$WORKER" \
    "$LAUNCHER" \
    "$MERGER" \
    "$VALIDATOR"
do
    if [[ ! -f "$REQUIRED" ]]; then
        echo "ERROR: missing Stage 05 implementation file: $REQUIRED" >&2
        exit 2
    fi
done

print_cmd() {
    printf '%q ' "$@"
    printf '\n'
}

if [[ "$PIPELINE_MODE" == "preview" ||
      "$PIPELINE_MODE" == "generator_dry_run" ]]
then
    PREVIEW_RUN_ID="${STAGE05_RUN_ID:-stage05_preview}"
    PREVIEW_MANIFEST="${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl"
    PREVIEW_WORK_ROOT="${STAGE05_OUTPUT_ROOT}.build.${PREVIEW_RUN_ID}/work"
    PREVIEW_MERGED_ROOT="${STAGE05_OUTPUT_ROOT}.build.${PREVIEW_RUN_ID}/merged"

    echo "STAGE05_MODE=$PIPELINE_MODE"

    print_cmd \
        python -u "$PREPARE" \
        --stage04-root "$STAGE05_STAGE04_ROOT" \
        --stage03-manifest "$STAGE05_STAGE03_MANIFEST" \
        --renderer "$RENDERER" \
        --builder "$BUILDER" \
        --output-jsonl "${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl" \
        --summary-json "${STAGE05_RUN_LOG_DIR}/stage05_manifest_summary.json" \
        --configured-shards "$STAGE05_NUM_SHARDS" \
        --max-rendered-candidates-per-relation "$STAGE05_MAX_RENDERED_CANDIDATES_PER_RELATION" \
        --min-crop-side-px "$STAGE05_MIN_CROP_SIDE_PX"

    print_cmd \
        python -u "$LAUNCHER" \
        --manifest "${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl" \
        --work-root "$PREVIEW_WORK_ROOT" \
        --renderer "$RENDERER" \
        --builder "$BUILDER" \
        --worker "$WORKER" \
        --num-shards "$STAGE05_NUM_SHARDS" \
        --parallel-shards "$STAGE05_PARALLEL_SHARDS"

    print_cmd \
        python -u "$MERGER" \
        --manifest "${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl" \
        --work-root "$PREVIEW_WORK_ROOT" \
        --merged-root "$PREVIEW_MERGED_ROOT"

    print_cmd \
        python -u "$VALIDATOR" \
        --output-root "$STAGE05_OUTPUT_ROOT" \
        --manifest "${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl" \
        --expected-fingerprint "<from-manifest-summary>" \
        --report-json "${STAGE05_RUN_LOG_DIR}/stage05_preview_validation.json"

    if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
        test -d "$STAGE05_STAGE04_ROOT"
        test -f "$STAGE05_STAGE03_MANIFEST"

        DRY_RUN_PYCACHE="${TMPDIR:-/tmp}/stage05_pycache_$$"

        PYTHONPYCACHEPREFIX="$DRY_RUN_PYCACHE" \
            python -m py_compile \
                "$RENDERER" \
                "$BUILDER" \
                "$PREPARE" \
                "$WORKER" \
                "$LAUNCHER" \
                "$MERGER" \
                "$VALIDATOR"

        rm -rf -- "$DRY_RUN_PYCACHE"

        echo "runtime_initialized=false"
        echo "model_initialized=false"
        echo "inference_started=false"
        echo "generated_outputs=0"
        echo "STAGE05_GENERATOR_DRY_RUN_STATUS=passed"
    else
        echo "PREVIEW_IS_READ_ONLY=true"
        echo "STAGE05_PREVIEW_STATUS=passed"
    fi

    exit 0
fi

mkdir -p "${STAGE05_RUN_LOG_DIR}"
RUN_ID="${STAGE05_RUN_ID:-stage05_$(date -u +%Y%m%dT%H%M%SZ)}"
MANIFEST="${STAGE05_RUN_LOG_DIR}/stage05_manifest.jsonl"
MANIFEST_SUMMARY="${STAGE05_RUN_LOG_DIR}/stage05_manifest_summary.json"
LAUNCHER_SUMMARY="${STAGE05_RUN_LOG_DIR}/stage05_launcher_summary.json"
MERGE_SUMMARY="${STAGE05_RUN_LOG_DIR}/stage05_merge_summary.json"
TEMP_VALIDATION="${STAGE05_RUN_LOG_DIR}/stage05_temp_validation.json"
FINAL_VALIDATION="${STAGE05_RUN_LOG_DIR}/stage05_final_validation.json"
STAGE_SUMMARY="${STAGE05_RUN_LOG_DIR}/stage05_stage_summary.json"

START_NS="$(python - <<'PY'
import time
print(time.time_ns())
PY
)"

echo "================================================================================"
echo "STAGE 05 VERIFIER CROP GENERATION"
echo "================================================================================"
echo "Run ID:          ${RUN_ID}"
echo "Stage04 root:    ${STAGE05_STAGE04_ROOT}"
echo "Stage03 manifest:${STAGE05_STAGE03_MANIFEST}"
echo "Output root:     ${STAGE05_OUTPUT_ROOT}"
echo "Run log dir:     ${STAGE05_RUN_LOG_DIR}"
echo "Configured shards: ${STAGE05_NUM_SHARDS}"
echo "Parallel shards:   ${STAGE05_PARALLEL_SHARDS}"

echo "[RTPT] Stage05 | stage 1/8 | preparing manifest"
python -u "${PREPARE}" \
    --stage04-root "${STAGE05_STAGE04_ROOT}" \
    --stage03-manifest "${STAGE05_STAGE03_MANIFEST}" \
    --renderer "${RENDERER}" \
    --builder "${BUILDER}" \
    --output-jsonl "${MANIFEST}" \
    --summary-json "${MANIFEST_SUMMARY}" \
    --configured-shards "${STAGE05_NUM_SHARDS}" \
    --max-rendered-candidates-per-relation "${STAGE05_MAX_RENDERED_CANDIDATES_PER_RELATION}" \
    --min-crop-side-px "${STAGE05_MIN_CROP_SIDE_PX}"

FINGERPRINT="$(python - "${MANIFEST_SUMMARY}" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["config_fingerprint"])
PY
)"
LOGICAL_ROWS="$(python - "${MANIFEST_SUMMARY}" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["logical_row_count"])
PY
)"

if [[ -e "${STAGE05_OUTPUT_ROOT}" ]]; then
    echo "[RTPT] Stage05 | stage 2/8 | checking fingerprint-based resume"
    COMPLETION="${STAGE05_OUTPUT_ROOT}/stage05_completion.json"
    if [[ ! -f "${COMPLETION}" ]]; then
        echo "SAFETY_STOP=existing_output_has_no_completion_state"
        exit 4
    fi
    EXISTING_FINGERPRINT="$(python - "${COMPLETION}" <<'PY'
import json, pathlib, sys
print(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")).get("config_fingerprint", ""))
PY
)"
    if [[ "${EXISTING_FINGERPRINT}" != "${FINGERPRINT}" ]]; then
        echo "SAFETY_STOP=existing_output_fingerprint_mismatch"
        exit 5
    fi

    python -u "${VALIDATOR}" \
        --output-root "${STAGE05_OUTPUT_ROOT}" \
        --manifest "${MANIFEST}" \
        --expected-fingerprint "${FINGERPRINT}" \
        --report-json "${FINAL_VALIDATION}"

    FINISH_NS="$(python - <<'PY'
import time
print(time.time_ns())
PY
)"
    python - "${STAGE_SUMMARY}" "${RUN_ID}" "${FINGERPRINT}" "${LOGICAL_ROWS}" "${START_NS}" "${FINISH_NS}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
start_ns, finish_ns = int(sys.argv[5]), int(sys.argv[6])
payload = {
    "status": "passed",
    "mode": "resume",
    "run_id": sys.argv[2],
    "config_fingerprint": sys.argv[3],
    "logical_rows": int(sys.argv[4]),
    "generated": 0,
    "skipped": int(sys.argv[4]),
    "failed": 0,
    "core_rerun_performed": False,
    "wall_clock_seconds": max((finish_ns - start_ns) / 1_000_000_000.0, 1e-9),
}
path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("STAGE05_STAGE_STATUS=passed")
print("STAGE05_MODE=resume")
print("STAGE05_GENERATED=0")
print(f"STAGE05_SKIPPED={payload['skipped']}")
print("STAGE05_FAILED=0")
print("CORE_RERUN_PERFORMED=false")
print(f"WALL_CLOCK_SECONDS={payload['wall_clock_seconds']:.9f}")
PY
    exit 0
fi

echo "[RTPT] Stage05 | stage 2/8 | preparing isolated build root"
BUILD_ROOT="${STAGE05_OUTPUT_ROOT}.build.${RUN_ID}"
WORK_ROOT="${BUILD_ROOT}/work"
MERGED_ROOT="${BUILD_ROOT}/merged"
if [[ -e "${BUILD_ROOT}" ]]; then
    echo "SAFETY_STOP=build_root_already_exists"
    exit 6
fi
mkdir -p "${BUILD_ROOT}"

echo "[RTPT] Stage05 | stage 3/8 | running image-preserving shards"
python -u "${LAUNCHER}" \
    --manifest "${MANIFEST}" \
    --work-root "${WORK_ROOT}" \
    --renderer "${RENDERER}" \
    --builder "${BUILDER}" \
    --worker "${WORKER}" \
    --num-shards "${STAGE05_NUM_SHARDS}" \
    --parallel-shards "${STAGE05_PARALLEL_SHARDS}" \
    --summary-json "${LAUNCHER_SUMMARY}"

echo "[RTPT] Stage05 | stage 4/8 | merging shard outputs"
python -u "${MERGER}" \
    --manifest "${MANIFEST}" \
    --work-root "${WORK_ROOT}" \
    --merged-root "${MERGED_ROOT}" \
    --summary-json "${MERGE_SUMMARY}"

mkdir -p "${MERGED_ROOT}/_stage05_metadata"
cp -p "${MANIFEST}" "${MERGED_ROOT}/_stage05_metadata/stage05_manifest.jsonl"
cp -p "${MANIFEST_SUMMARY}" "${MERGED_ROOT}/_stage05_metadata/stage05_manifest_summary.json"
cp -p "${LAUNCHER_SUMMARY}" "${MERGED_ROOT}/_stage05_metadata/stage05_launcher_summary.json"
cp -p "${MERGE_SUMMARY}" "${MERGED_ROOT}/_stage05_metadata/stage05_merge_summary.json"

echo "[RTPT] Stage05 | stage 5/8 | validating merged temporary output"
python -u "${VALIDATOR}" \
    --output-root "${MERGED_ROOT}" \
    --manifest "${MANIFEST}" \
    --expected-fingerprint "${FINGERPRINT}" \
    --report-json "${TEMP_VALIDATION}"
cp -p "${TEMP_VALIDATION}" "${MERGED_ROOT}/_stage05_metadata/stage05_temp_validation.json"

echo "[RTPT] Stage05 | stage 6/8 | rewriting absolute paths and promoting"
python - "${MERGED_ROOT}" "${STAGE05_OUTPUT_ROOT}" <<'PY'
import pathlib, sys
old = str(pathlib.Path(sys.argv[1]).resolve())
new = str(pathlib.Path(sys.argv[2]).resolve())
root = pathlib.Path(sys.argv[1]).resolve()
for path in sorted(root.rglob("*")):
    if path.is_file() and path.suffix.lower() in {".json", ".jsonl", ".csv", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        if old in text:
            path.write_text(text.replace(old, new), encoding="utf-8")
PY
mv -- "${MERGED_ROOT}" "${STAGE05_OUTPUT_ROOT}"

echo "[RTPT] Stage05 | stage 7/8 | validating promoted output"
if ! python -u "${VALIDATOR}" \
    --output-root "${STAGE05_OUTPUT_ROOT}" \
    --manifest "${MANIFEST}" \
    --expected-fingerprint "${FINGERPRINT}" \
    --report-json "${FINAL_VALIDATION}"
then
    FAILED_OUTPUT="${BUILD_ROOT}/failed_promoted_output"
    mv -- "${STAGE05_OUTPUT_ROOT}" "${FAILED_OUTPUT}"
    echo "STAGE05_FAILED_OUTPUT_MOVED_TO=${FAILED_OUTPUT}"
    exit 7
fi
cp -p "${FINAL_VALIDATION}" "${STAGE05_OUTPUT_ROOT}/_stage05_metadata/stage05_final_validation.json"

echo "[RTPT] Stage05 | stage 8/8 | completion state and cleanup"
FINISH_NS="$(python - <<'PY'
import time
print(time.time_ns())
PY
)"
python - "${STAGE05_OUTPUT_ROOT}" "${STAGE_SUMMARY}" "${RUN_ID}" "${FINGERPRINT}" "${LOGICAL_ROWS}" "${START_NS}" "${FINISH_NS}" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
summary_path = pathlib.Path(sys.argv[2]).resolve()
start_ns, finish_ns = int(sys.argv[6]), int(sys.argv[7])
files = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "stage05_completion.json")
inventory = []
for path in files:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    inventory.append((path.relative_to(root).as_posix(), path.stat().st_size, digest))
inventory_sha = hashlib.sha256(
    json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
elapsed = max((finish_ns - start_ns) / 1_000_000_000.0, 1e-9)
completion = {
    "status": "complete",
    "run_id": sys.argv[3],
    "config_fingerprint": sys.argv[4],
    "logical_rows": int(sys.argv[5]),
    "output_file_count_excluding_completion": len(files),
    "output_inventory_sha256_excluding_completion": inventory_sha,
    "wall_clock_seconds": elapsed,
}
(root / "stage05_completion.json").write_text(
    json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
stage_summary = {
    "status": "passed",
    "mode": "generation",
    "run_id": sys.argv[3],
    "config_fingerprint": sys.argv[4],
    "logical_rows": int(sys.argv[5]),
    "generated": int(sys.argv[5]),
    "skipped": 0,
    "failed": 0,
    "core_rerun_performed": True,
    "wall_clock_seconds": elapsed,
    "output_root": str(root),
    "output_file_count_excluding_completion": len(files),
    "output_inventory_sha256_excluding_completion": inventory_sha,
}
summary_path.write_text(json.dumps(stage_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("STAGE05_STAGE_STATUS=passed")
print("STAGE05_MODE=generation")
print(f"STAGE05_GENERATED={stage_summary['generated']}")
print("STAGE05_SKIPPED=0")
print("STAGE05_FAILED=0")
print("CORE_RERUN_PERFORMED=true")
print(f"WALL_CLOCK_SECONDS={elapsed:.9f}")
print(f"OUTPUT_FILE_COUNT={len(files) + 1}")
print(f"OUTPUT_INVENTORY_SHA256={inventory_sha}")
PY

rm -rf -- "${WORK_ROOT}"
rmdir "${BUILD_ROOT}" 2>/dev/null || true

echo "STAGE05_OUTPUT_ROOT=${STAGE05_OUTPUT_ROOT}"
echo "STAGE05_RUN_LOG_DIR=${STAGE05_RUN_LOG_DIR}"
