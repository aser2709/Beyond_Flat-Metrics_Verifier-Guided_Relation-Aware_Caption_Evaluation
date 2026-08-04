#!/usr/bin/env bash
set -Eeuo pipefail

STAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:?Usage: run_candidate_masks_stage.sh CONFIG.env}"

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
: "${RELATION_OUTPUT_DIR:?RELATION_OUTPUT_DIR is required}"
: "${CANDIDATE_MASK_OUTPUT_DIR:?CANDIDATE_MASK_OUTPUT_DIR is required}"
: "${HIFI_SCORE_SOURCE_ROOT:?HIFI_SCORE_SOURCE_ROOT is required}"

PIPELINE_MODE="${PIPELINE_MODE:-real}"
PIPELINE_FORCE="${PIPELINE_FORCE:-0}"

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real)
        ;;
    *)
        echo "ERROR: unsupported Stage 03 PIPELINE_MODE=$PIPELINE_MODE" >&2
        echo "Allowed modes: preview, generator_dry_run, real" >&2
        exit 2
        ;;
esac
NUM_SHARDS="${CANDIDATE_MASK_NUM_SHARDS:-1}"
PARALLEL_SHARDS="${CANDIDATE_MASK_PARALLEL_SHARDS:-1}"

TOP_PER_BOX="${CANDIDATE_MASK_TOP_PER_BOX:-6}"
FALLBACK_PER_BOX="${CANDIDATE_MASK_FALLBACK_PER_BOX:-3}"
MAX_PER_ROLE="${CANDIDATE_MASK_MAX_PER_ROLE:-12}"
MIN_GLIP_SCORE="${CANDIDATE_MASK_MIN_GLIP_SCORE:-0.0}"
MIN_INSIDE="${CANDIDATE_MASK_MIN_INSIDE_BOX:-0.35}"
MIN_BBOX_IOU="${CANDIDATE_MASK_MIN_BBOX_IOU:-0.12}"
MIN_BOX_FILL="${CANDIDATE_MASK_MIN_BOX_FILL:-0.08}"
MIN_ROLE_MARGIN="${CANDIDATE_MASK_MIN_ROLE_MARGIN:-0.02}"
EMPTY_FALLBACK="${CANDIDATE_MASK_EMPTY_ROLE_FALLBACK:-12}"
CROSS_IOU="${CANDIDATE_MASK_CROSS_ROLE_IOU:-0.85}"
CROSS_CONTAINMENT="${CANDIDATE_MASK_CROSS_ROLE_CONTAINMENT:-0.94}"
CROSS_AREA_RATIO="${CANDIDATE_MASK_CROSS_ROLE_AREA_RATIO:-0.75}"
CROSS_CENTER="${CANDIDATE_MASK_CROSS_ROLE_CENTER:-0.015}"

[[ "$NUM_SHARDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "ERROR: CANDIDATE_MASK_NUM_SHARDS must be a positive integer" >&2
  exit 2
}
[[ "$PARALLEL_SHARDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "ERROR: CANDIDATE_MASK_PARALLEL_SHARDS must be a positive integer" >&2
  exit 2
}
if (( PARALLEL_SHARDS > NUM_SHARDS )); then
  PARALLEL_SHARDS="$NUM_SHARDS"
fi

RELATIONS_JSONL="$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.jsonl"
MANIFEST_DIR="$CANDIDATE_MASK_OUTPUT_DIR/manifest"
CANDIDATE_MANIFEST="$MANIFEST_DIR/relation_candidate_manifest.jsonl"
MANIFEST_SUMMARY="$MANIFEST_DIR/relation_candidate_manifest.summary.json"
VALIDATION_SUMMARY="$CANDIDATE_MASK_OUTPUT_DIR/candidate_mask_validation.json"
STAGE_SUMMARY="$CANDIDATE_MASK_OUTPUT_DIR/stage03_summary.json"

PREPARE_CMD=(
  python "$STAGE_DIR/prepare_relation_candidate_manifest.py"
  --relations "$RELATIONS_JSONL"
  --preprocess-root "$OUT_ROOT"
  --output-jsonl "$CANDIDATE_MANIFEST"
  --summary-json "$MANIFEST_SUMMARY"
)

COMMON_RUN_ARGS=(
  --manifest "$CANDIDATE_MANIFEST"
  --output-root "$CANDIDATE_MASK_OUTPUT_DIR"
  --generator "$STAGE_DIR/generate_relation_candidate_masks.py"
  --repo-root "$HIFI_SCORE_SOURCE_ROOT"
  --num-shards "$NUM_SHARDS"
  --top-per-box "$TOP_PER_BOX"
  --fallback-per-box "$FALLBACK_PER_BOX"
  --max-candidates-per-role "$MAX_PER_ROLE"
  --min-glip-score "$MIN_GLIP_SCORE"
  --min-mask-inside-box "$MIN_INSIDE"
  --min-mask-bbox-iou "$MIN_BBOX_IOU"
  --min-box-fill "$MIN_BOX_FILL"
  --min-role-margin "$MIN_ROLE_MARGIN"
  --empty-role-fallback-candidates "$EMPTY_FALLBACK"
  --cross-role-candidate-iou "$CROSS_IOU"
  --cross-role-candidate-containment "$CROSS_CONTAINMENT"
  --cross-role-candidate-area-ratio "$CROSS_AREA_RATIO"
  --cross-role-candidate-center "$CROSS_CENTER"
)

VALIDATE_CMD=(
  python "$STAGE_DIR/validate_candidate_mask_outputs.py"
  --manifest "$CANDIDATE_MANIFEST"
  --output-root "$CANDIDATE_MASK_OUTPUT_DIR"
  --summary-json "$VALIDATION_SUMMARY"
  --generator "$STAGE_DIR/generate_relation_candidate_masks.py"
)

if [[ "$PIPELINE_FORCE" == "1" ]]; then
  COMMON_RUN_ARGS+=(--force)
fi

print_cmd() {
  printf '%q ' "$@"
  printf '\n'
}

printf '%s\n' \
  "============================================================" \
  "STAGE 03 — RELATION CANDIDATE MASKS" \
  "============================================================" \
  "Dataset:          $DATASET" \
  "Relations:        $RELATIONS_JSONL" \
  "Output root:      $CANDIDATE_MASK_OUTPUT_DIR" \
  "Source repo:      $HIFI_SCORE_SOURCE_ROOT" \
  "Shards:           $NUM_SHARDS" \
  "Parallel shards:  $PARALLEL_SHARDS" \
  "Mode:             $PIPELINE_MODE" \
  ""

if [[ "$PIPELINE_MODE" == "preview" ]]; then
  echo "PREPARE COMMAND:"
  print_cmd "${PREPARE_CMD[@]}"
  for (( shard_id=0; shard_id<NUM_SHARDS; shard_id++ )); do
    echo "SHARD ${shard_id} COMMAND:"
    print_cmd \
      python "$STAGE_DIR/run_candidate_masks_sharded.py" \
      "${COMMON_RUN_ARGS[@]}" \
      --shard-id "$shard_id" \
      --preview
  done
  echo "VALIDATE COMMAND:"
  print_cmd "${VALIDATE_CMD[@]}"
  echo "PREVIEW_IS_READ_ONLY=true"
  echo "STAGE03_PREVIEW_STATUS=passed"
  exit 0
fi

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
  test -f "$RELATIONS_JSONL"

  python - "$RELATIONS_JSONL" <<'HIFI_STAGE03_VALIDATE_PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = 0

with path.open("r", encoding="utf-8") as handle:
    for line_number, raw_line in enumerate(handle, start=1):
        line = raw_line.strip()

        if not line:
            continue

        value = json.loads(line)

        if not isinstance(value, dict):
            raise TypeError(
                f"Expected JSON object at line {line_number}"
            )

        rows += 1

print(f"STAGE03_RELATION_ROWS_VALIDATED={rows}")
HIFI_STAGE03_VALIDATE_PY

  DRY_RUN_PYCACHE="${TMPDIR:-/tmp}/stage03_pycache_$$"

  PYTHONPYCACHEPREFIX="$DRY_RUN_PYCACHE" \
    python -m py_compile \
      "$STAGE_DIR/prepare_relation_candidate_manifest.py" \
      "$STAGE_DIR/run_candidate_masks_sharded.py" \
      "$STAGE_DIR/generate_relation_candidate_masks.py" \
      "$STAGE_DIR/validate_candidate_mask_outputs.py"

  rm -rf -- "$DRY_RUN_PYCACHE"

  echo "runtime_initialized=false"
  echo "model_initialized=false"
  echo "inference_started=false"
  echo "generated_outputs=0"
  echo "STAGE03_GENERATOR_DRY_RUN_STATUS=passed"
  exit 0
fi

test -f "$RELATIONS_JSONL"
STARTED_EPOCH="$(date +%s)"
STARTED_UTC="$(date -u +%FT%TZ)"

"${PREPARE_CMD[@]}"
mkdir -p "$CANDIDATE_MASK_OUTPUT_DIR/shard_logs"

declare -A PIDS=()
declare -A SHARD_BY_PID=()
FAILED=0
COMPLETED=0
NEXT_SHARD=0

launch_shard() {
  local shard_id="$1"
  local log="$CANDIDATE_MASK_OUTPUT_DIR/shard_logs/shard_$(printf '%03d' "$shard_id")_of_$(printf '%03d' "$NUM_SHARDS").log"
  (
    python "$STAGE_DIR/run_candidate_masks_sharded.py" \
      "${COMMON_RUN_ARGS[@]}" \
      --shard-id "$shard_id"
  ) > >(tee "$log") 2>&1 &
  local pid=$!
  PIDS["$pid"]="$pid"
  SHARD_BY_PID["$pid"]="$shard_id"
  echo "[RTPT] Stage03 shards | launched shard=$shard_id pid=$pid"
}

while (( NEXT_SHARD < NUM_SHARDS || ${#PIDS[@]} > 0 )); do
  while (( NEXT_SHARD < NUM_SHARDS && ${#PIDS[@]} < PARALLEL_SHARDS )); do
    launch_shard "$NEXT_SHARD"
    NEXT_SHARD=$((NEXT_SHARD + 1))
  done

  FINISHED_PID=""
  for pid in "${!PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      FINISHED_PID="$pid"
      break
    fi
  done

  if [[ -z "$FINISHED_PID" ]]; then
    sleep 1
    continue
  fi

  shard_id="${SHARD_BY_PID[$FINISHED_PID]}"
  if wait "$FINISHED_PID"; then
    rc=0
  else
    rc=$?
    FAILED=1
  fi
  unset 'PIDS['"$FINISHED_PID"']'
  unset 'SHARD_BY_PID['"$FINISHED_PID"']'
  COMPLETED=$((COMPLETED + 1))
  ELAPSED=$(( $(date +%s) - STARTED_EPOCH ))
  AVG=$(( ELAPSED / COMPLETED ))
  REMAINING=$(( AVG * (NUM_SHARDS - COMPLETED) ))
  echo "[RTPT] Stage03 shards | completed=${COMPLETED}/${NUM_SHARDS} shard=${shard_id} rc=${rc} elapsed=${ELAPSED}s remaining=${REMAINING}s"
done

if (( FAILED != 0 )); then
  echo "ERROR: one or more Stage 03 shards failed" >&2
  exit 3
fi

"${VALIDATE_CMD[@]}"

python - "$STAGE_SUMMARY" "$STARTED_UTC" "$STARTED_EPOCH" "$NUM_SHARDS" "$PARALLEL_SHARDS" "$CANDIDATE_MANIFEST" "$VALIDATION_SUMMARY" <<'PY'
import json
import pathlib
import sys
import time
from datetime import datetime, timezone

output = pathlib.Path(sys.argv[1])
started_utc = sys.argv[2]
started_epoch = int(sys.argv[3])
num_shards = int(sys.argv[4])
parallel_shards = int(sys.argv[5])
manifest = pathlib.Path(sys.argv[6]).resolve()
validation = pathlib.Path(sys.argv[7]).resolve()
payload = {
    "schema_version": 2,
    "stage": "03_candidate_masks",
    "status": "complete",
    "started_at_utc": started_utc,
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "wall_clock_seconds": round(time.time() - started_epoch, 6),
    "num_shards": num_shards,
    "parallel_shards": parallel_shards,
    "manifest": str(manifest),
    "validation_summary": str(validation),
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo
echo "STAGE03_STATUS=complete"
echo "Candidate manifest: $CANDIDATE_MANIFEST"
echo "Validation summary: $VALIDATION_SUMMARY"
echo "Stage summary: $STAGE_SUMMARY"
