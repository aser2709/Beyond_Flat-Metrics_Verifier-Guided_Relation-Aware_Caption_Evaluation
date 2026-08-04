#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
HIFI_DATA_ROOT="${HIFI_DATA_ROOT:-$REPO_ROOT/datasets}"
HIFI_OUTPUT_ROOT="${HIFI_OUTPUT_ROOT:-$REPO_ROOT/outputs}"
LOCK_ROOT="${LOCK_ROOT:-${HIFI_PIPELINE_WORKSPACE:-$REPO_ROOT}}"

GENERATOR="${GENERATOR:-$SCRIPT_DIR/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py}"

MANIFEST_JSONL="${MANIFEST_JSONL:-$HIFI_DATA_ROOT/flickr8k_exp/manifests/flickr8k_exp_manifest_from_clean_merged.jsonl}"

GPT_TXT="${GPT_TXT:-$HIFI_OUTPUT_ROOT/flickr8k_exp/text_hsg/flickr8k_hsg_by_gpt_v2.txt}"

OUTPUT_DIR="${OUTPUT_DIR:-$HIFI_OUTPUT_ROOT/flickr8k_exp/relation_extraction}"

GPU_LIST="${GPU_LIST:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"

NUM_SHARDS=16
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-8B}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.3}"

CAPTION_ID_PREFIX="${CAPTION_ID_PREFIX:-flickr8k_exp}"
RELATION_ID_PREFIX="${RELATION_ID_PREFIX:-flickr_llm_rel_}"

LIMIT_SOURCE_ROWS="${LIMIT_SOURCE_ROWS:-0}"
MAX_RELATIONS_PER_CAPTION="${MAX_RELATIONS_PER_CAPTION:-0}"

DRY_RUN="${DRY_RUN:-0}"
FORCE="${FORCE:-0}"

usage() {
    cat <<USAGE
Usage:

  GPU_LIST=0,1,2,3 bash $0

Optional environment variables:

  OUTPUT_DIR=/path/to/output
  PYTHON_BIN=python
  DRY_RUN=1
  FORCE=1

Behavior:

  DRY_RUN=1
      Print commands without running the model.

  FORCE=0
      Skip a shard only when its JSONL, raw audit, and summary all exist
      and are non-empty.

  FORCE=1
      Remove the existing files for that shard and run it again.

GPU scheduling:

  One worker is started per GPU.

  Example with four GPUs:
      GPU 0 handles shards 0,4,8,12
      GPU 1 handles shards 1,5,9,13
      GPU 2 handles shards 2,6,10,14
      GPU 3 handles shards 3,7,11,15
USAGE
}

if [[ "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

for required_file in "$GENERATOR" "$MANIFEST_JSONL" "$GPT_TXT"; do
    if [[ ! -f "$required_file" ]]; then
        echo "ERROR: required file does not exist:"
        echo "$required_file"
        exit 1
    fi
done

if [[ -z "$GPU_LIST" ]]; then
    echo "ERROR: GPU_LIST is required."
    echo
    echo "Example:"
    echo "GPU_LIST=0,1,2,3 bash $0"
    exit 2
fi

IFS=',' read -r -a GPUS <<< "$GPU_LIST"

if [[ "${#GPUS[@]}" -lt 1 ]]; then
    echo "ERROR: no GPUs were parsed from GPU_LIST=$GPU_LIST"
    exit 3
fi

for gpu in "${GPUS[@]}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid GPU ID: $gpu"
        exit 4
    fi
done

mkdir -p "$OUTPUT_DIR"

run_shard() {
    local shard_id="$1"
    local gpu_id="$2"

    local output_jsonl
    local raw_audit_jsonl
    local summary_json
    local log_file

    output_jsonl="$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.jsonl"
    raw_audit_jsonl="$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.raw_audit.jsonl"
    summary_json="$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.summary.json"
    log_file="$OUTPUT_DIR/flickr_shard${shard_id}.log"

    if [[ "$FORCE" != "1" ]] \
       && [[ -s "$output_jsonl" ]] \
       && [[ -s "$raw_audit_jsonl" ]] \
       && [[ -s "$summary_json" ]]; then
        echo "SKIP shard=$shard_id gpu=$gpu_id: complete outputs already exist"
        return 0
    fi

    if [[ "$FORCE" == "1" ]]; then
        rm -f \
            "$output_jsonl" \
            "$raw_audit_jsonl" \
            "$summary_json" \
            "$log_file"
    fi

    cmd=(
        "$PYTHON_BIN"
        "$GENERATOR"
        --manifest_jsonl "$MANIFEST_JSONL"
        --gpt_txt "$GPT_TXT"
        --output_jsonl "$output_jsonl"
        --raw_audit_jsonl "$raw_audit_jsonl"
        --summary_json "$summary_json"
        --caption_id_prefix "$CAPTION_ID_PREFIX"
        --relation_id_prefix "$RELATION_ID_PREFIX"
        --model_name "$MODEL_NAME"
        --torch_dtype "$TORCH_DTYPE"
        --device_map "$DEVICE_MAP"
        --attn_implementation "$ATTN_IMPLEMENTATION"
        --qwen_no_thinking
        --max_new_tokens "$MAX_NEW_TOKENS"
        --temperature "$TEMPERATURE"
        --limit_source_rows "$LIMIT_SOURCE_ROWS"
        --num_shards "$NUM_SHARDS"
        --shard_id "$shard_id"
        --max_relations_per_caption "$MAX_RELATIONS_PER_CAPTION"
        --min_confidence "$MIN_CONFIDENCE"
    )

    echo
    echo "START shard=$shard_id gpu=$gpu_id"

    if [[ "$DRY_RUN" == "1" ]]; then
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$gpu_id"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        return 0
    fi

    CUDA_VISIBLE_DEVICES="$gpu_id" \
        "${cmd[@]}" \
        > "$log_file" 2>&1

    for produced_file in \
        "$output_jsonl" \
        "$raw_audit_jsonl" \
        "$summary_json"
    do
        if [[ ! -s "$produced_file" ]]; then
            echo "ERROR: shard $shard_id did not produce:"
            echo "$produced_file"
            return 10
        fi
    done

    echo "DONE shard=$shard_id gpu=$gpu_id"
}

worker() {
    local worker_index="$1"
    local gpu_id="$2"
    local shard_id

    for ((shard_id=worker_index; shard_id<NUM_SHARDS; shard_id+=${#GPUS[@]})); do
        run_shard "$shard_id" "$gpu_id"
    done
}

echo "============================================================"
echo "FLICKR RELATION EXTRACTION — 16 SHARDS"
echo "============================================================"
echo "Generator:  $GENERATOR"
echo "Manifest:   $MANIFEST_JSONL"
echo "HSG:        $GPT_TXT"
echo "Output:     $OUTPUT_DIR"
echo "GPUs:       $GPU_LIST"
echo "Workers:    ${#GPUS[@]}"
echo "Dry run:    $DRY_RUN"
echo "Force:      $FORCE"
echo "============================================================"

pids=()

for worker_index in "${!GPUS[@]}"; do
    worker "$worker_index" "${GPUS[$worker_index]}" &
    pids+=("$!")
done

failed=0

for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done

if [[ "$failed" -ne 0 ]]; then
    echo "ERROR: at least one worker failed."
    exit 20
fi

if [[ "$DRY_RUN" == "1" ]]; then
    echo
    echo "DRY RUN PASSED"
    exit 0
fi

missing=0

for shard_id in $(seq 0 15); do
    for produced_file in \
        "$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.jsonl" \
        "$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.raw_audit.jsonl" \
        "$OUTPUT_DIR/flickr8k_exp_relations_shard${shard_id}.summary.json"
    do
        if [[ ! -s "$produced_file" ]]; then
            echo "MISSING OR EMPTY: $produced_file"
            missing=1
        fi
    done
done

if [[ "$missing" -ne 0 ]]; then
    echo "ERROR: final completeness validation failed."
    exit 21
fi

echo
echo "ALL 16 SHARDS PASSED"
