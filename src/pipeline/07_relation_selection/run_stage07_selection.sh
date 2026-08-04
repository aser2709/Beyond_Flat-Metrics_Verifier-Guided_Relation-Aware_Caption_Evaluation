#!/usr/bin/env bash
set -Eeuo pipefail
umask 022

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"

usage() {
  cat <<'EOF'
Usage: run_stage07_selection.sh \
  --stage05-jsonl PATH \
  --stage06-jsonl PATH \
  --output-root PATH \
  [--resume]
EOF
}

STAGE05=""
STAGE06=""
OUTPUT_ROOT=""
RESUME=0

while (($#)); do
  case "$1" in
    --stage05-jsonl) STAGE05=$2; shift 2 ;;
    --stage06-jsonl) STAGE06=$2; shift 2 ;;
    --output-root) OUTPUT_ROOT=$2; shift 2 ;;
    --resume) RESUME=1; shift ;;
    -h|--help) usage; return 0 2>/dev/null || exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; return 2 2>/dev/null || exit 2 ;;
  esac
done

if [[ -z "$STAGE05" || -z "$STAGE06" || -z "$OUTPUT_ROOT" ]]; then
  usage >&2
  return 2 2>/dev/null || exit 2
fi

cd "$PROJECT_ROOT"
mkdir -p "$OUTPUT_ROOT/logs"
if [[ ! -e "$OUTPUT_ROOT/.stage07_output_root" ]]; then
  printf 'stage07_relation_selection_v1\n' > "$OUTPUT_ROOT/.stage07_output_root"
fi

ARGS=(
  --stage05-jsonl "$STAGE05"
  --stage06-jsonl "$STAGE06"
  --output-jsonl "$OUTPUT_ROOT/selected_relation_pairs.jsonl"
  --summary-json "$OUTPUT_ROOT/stage07_summary.json"
  --work-dir "$OUTPUT_ROOT/work"
  --missing-policy error
)
(( RESUME )) && ARGS+=(--resume)

started=$(date +%s)
{
  echo "[RTPT] Stage 07 wrapper | starting | stage05=$STAGE05 | stage06=$STAGE06"
  "$PYTHON_BIN" -u "$SCRIPT_DIR/aggregate_and_select_relation_pairs.py" "${ARGS[@]}"
  "$PYTHON_BIN" -u "$SCRIPT_DIR/validate_relation_pair_selection.py" \
    --input-jsonl "$OUTPUT_ROOT/selected_relation_pairs.jsonl" \
    --summary-json "$OUTPUT_ROOT/stage07_summary.json" \
    --validation-json "$OUTPUT_ROOT/validation_summary.json"
  ended=$(date +%s)
  echo "[RTPT] Stage 07 wrapper | completed | wall_clock_seconds=$((ended-started))"
} 2>&1 | tee -a "$OUTPUT_ROOT/logs/stage07_console.log"
