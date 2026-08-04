#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:?Usage: $0 CONFIG.env}"

[[ -f "$CONFIG" ]] || {
    echo "ERROR: configuration file not found: $CONFIG" >&2
    exit 2
}

# shellcheck disable=SC1090
source "$CONFIG"

: "${DATASET:?DATASET is required}"
: "${BENCHMARK_SOURCE_JSON:?BENCHMARK_SOURCE_JSON is required}"
: "${BENCHMARK_IMAGE_ROOTS:?BENCHMARK_IMAGE_ROOTS is required}"
: "${CAPTION_MANIFEST:?CAPTION_MANIFEST is required}"
: "${IMG_MANIFEST:?IMG_MANIFEST is required}"
: "${BENCHMARK_MANIFEST_SUMMARY:?BENCHMARK_MANIFEST_SUMMARY is required}"
: "${BENCHMARK_MANIFEST_VALIDATION:?BENCHMARK_MANIFEST_VALIDATION is required}"

PIPELINE_MODE="${PIPELINE_MODE:-real}"
PIPELINE_FORCE="${PIPELINE_FORCE:-0}"
BENCHMARK_EXPECTED_SOURCE_ROWS="${BENCHMARK_EXPECTED_SOURCE_ROWS:-0}"
BENCHMARK_EXPECTED_CAPTION_ROWS="${BENCHMARK_EXPECTED_CAPTION_ROWS:-0}"
BENCHMARK_EXPECTED_IMAGE_ROWS="${BENCHMARK_EXPECTED_IMAGE_ROWS:-0}"
BENCHMARK_DEEP_ARO_CROP_CHECK="${BENCHMARK_DEEP_ARO_CROP_CHECK:-0}"
ARO_CROP_ROOT="${ARO_CROP_ROOT:-}"
FLICKR_EVALUATION_INVENTORY_JSON="${FLICKR_EVALUATION_INVENTORY_JSON:-}"
FLICKR_EVALUATION_INVENTORY_SHA256="${FLICKR_EVALUATION_INVENTORY_SHA256:-}"

case "$PIPELINE_MODE" in
    preview|generator_dry_run|real) ;;
    *)
        echo "ERROR: unsupported benchmark-manifest PIPELINE_MODE=$PIPELINE_MODE" >&2
        exit 2
        ;;
esac

BUILDER="$SCRIPT_DIR/build_benchmark_manifest.py"
VALIDATOR="$SCRIPT_DIR/validate_benchmark_manifest.py"

for required in "$BUILDER" "$VALIDATOR" "$BENCHMARK_SOURCE_JSON"; do
    [[ -f "$required" ]] || {
        echo "ERROR: required file missing: $required" >&2
        exit 2
    }
done

IFS=':,;' read -r -a IMAGE_ROOT_ARRAY <<< "$BENCHMARK_IMAGE_ROOTS"
IMAGE_ROOT_ARGS=()
for root in "${IMAGE_ROOT_ARRAY[@]}"; do
    [[ -n "$root" ]] && IMAGE_ROOT_ARGS+=(--image-root "$root")
done

BUILD_CMD=(
    python3 -u "$BUILDER"
    --dataset "$DATASET"
    --source-json "$BENCHMARK_SOURCE_JSON"
    --caption-manifest "$CAPTION_MANIFEST"
    --image-manifest "$IMG_MANIFEST"
    --summary-json "$BENCHMARK_MANIFEST_SUMMARY"
    --expected-source-rows "$BENCHMARK_EXPECTED_SOURCE_ROWS"
    --expected-caption-rows "$BENCHMARK_EXPECTED_CAPTION_ROWS"
    --expected-image-rows "$BENCHMARK_EXPECTED_IMAGE_ROWS"
    "${IMAGE_ROOT_ARGS[@]}"
)

VALIDATE_CMD=(
    python3 -u "$VALIDATOR"
    --dataset "$DATASET"
    --source-json "$BENCHMARK_SOURCE_JSON"
    --caption-manifest "$CAPTION_MANIFEST"
    --image-manifest "$IMG_MANIFEST"
    --summary-json "$BENCHMARK_MANIFEST_SUMMARY"
    --report-json "$BENCHMARK_MANIFEST_VALIDATION"
    --expected-source-rows "$BENCHMARK_EXPECTED_SOURCE_ROWS"
    --expected-caption-rows "$BENCHMARK_EXPECTED_CAPTION_ROWS"
    --expected-image-rows "$BENCHMARK_EXPECTED_IMAGE_ROWS"
)

if [[ "$DATASET" == "flickr8k_exp" ]]; then
    : "${FLICKR_EVALUATION_INVENTORY_JSON:?FLICKR_EVALUATION_INVENTORY_JSON is required}"
    : "${FLICKR_EVALUATION_INVENTORY_SHA256:?FLICKR_EVALUATION_INVENTORY_SHA256 is required}"
    [[ -f "$FLICKR_EVALUATION_INVENTORY_JSON" ]] || {
        echo "ERROR: Flickr evaluation inventory missing: $FLICKR_EVALUATION_INVENTORY_JSON" >&2
        exit 2
    }
    BUILD_CMD+=(
        --flickr-evaluation-inventory "$FLICKR_EVALUATION_INVENTORY_JSON"
        --flickr-evaluation-inventory-sha256 "$FLICKR_EVALUATION_INVENTORY_SHA256"
    )
    VALIDATE_CMD+=(
        --flickr-evaluation-inventory "$FLICKR_EVALUATION_INVENTORY_JSON"
        --flickr-evaluation-inventory-sha256 "$FLICKR_EVALUATION_INVENTORY_SHA256"
    )
fi

if [[ "$DATASET" == "aro_visual_genome" ]]; then
    : "${ARO_CROP_ROOT:?ARO_CROP_ROOT is required for aro_visual_genome}"
    BUILD_CMD+=(--aro-crop-root "$ARO_CROP_ROOT")
    if [[ "$BENCHMARK_DEEP_ARO_CROP_CHECK" == "1" ]]; then
        VALIDATE_CMD+=(--deep-aro-crop-check)
    fi
fi

print_cmd() {
    printf '%q ' "$@"
    printf '\n'
}

if [[ "$PIPELINE_MODE" == "preview" ]]; then
    echo "BUILD COMMAND:"
    print_cmd "${BUILD_CMD[@]}"
    echo "VALIDATE COMMAND:"
    print_cmd "${VALIDATE_CMD[@]}"
    echo "PREVIEW_IS_READ_ONLY=true"
    echo "BENCHMARK_MANIFEST_PREVIEW_STATUS=passed"
    exit 0
fi

if [[ "$PIPELINE_MODE" == "generator_dry_run" ]]; then
    "${BUILD_CMD[@]}" --dry-run
    echo "REAL_SOURCE_MODEL_FREE_DRY_RUN=true"
    echo "runtime_initialized=false"
    echo "model_imported=false"
    echo "model_initialized=false"
    echo "inference_started=false"
    echo "generated_outputs=0"
    echo "BENCHMARK_MANIFEST_GENERATOR_DRY_RUN_STATUS=passed"
    exit 0
fi

if [[ "$PIPELINE_FORCE" != "1" &&
      -f "$CAPTION_MANIFEST" &&
      -f "$IMG_MANIFEST" &&
      -f "$BENCHMARK_MANIFEST_SUMMARY" ]]
then
    if python3 - \
        "$BENCHMARK_MANIFEST_SUMMARY" \
        "$BENCHMARK_SOURCE_JSON" \
        "$DATASET" \
        "$CAPTION_MANIFEST" \
        "$IMG_MANIFEST" \
        "$ARO_CROP_ROOT" \
        "$BUILDER" \
        "$VALIDATOR" \
        "$BENCHMARK_EXPECTED_SOURCE_ROWS" \
        "$BENCHMARK_EXPECTED_CAPTION_ROWS" \
        "$BENCHMARK_EXPECTED_IMAGE_ROWS" \
        "$FLICKR_EVALUATION_INVENTORY_JSON" \
        "$FLICKR_EVALUATION_INVENTORY_SHA256" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

(
    summary_raw,
    source_raw,
    dataset,
    caption_raw,
    image_raw,
    crop_root_raw,
    builder_raw,
    validator_raw,
    expected_source,
    expected_caption,
    expected_image,
    inventory_raw,
    inventory_sha,
) = sys.argv[1:]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

summary_path = Path(summary_raw).resolve()
source_path = Path(source_raw).resolve()
caption_path = Path(caption_raw).resolve()
image_path = Path(image_raw).resolve()
builder_path = Path(builder_raw).resolve()
validator_path = Path(validator_raw).resolve()
summary = json.loads(summary_path.read_text(encoding="utf-8"))

checks = {
    "dataset": summary.get("dataset") == dataset,
    "source_path": Path(summary.get("source_json", "")).resolve() == source_path,
    "source_sha256": summary.get("source_sha256") == sha(source_path),
    "builder_sha256": summary.get("builder_sha256") == sha(builder_path),
    "caption_path": Path(summary.get("caption_manifest", "")).resolve() == caption_path,
    "image_path": Path(summary.get("image_manifest", "")).resolve() == image_path,
    "source_rows": int(summary.get("source_records", -1)) == int(expected_source),
    "caption_rows": int(summary.get("caption_rows", -1)) == int(expected_caption),
    "image_rows": int(summary.get("image_rows", -1)) == int(expected_image),
}

if dataset == "flickr8k_exp":
    inventory = Path(inventory_raw).resolve()
    checks["inventory_path"] = (
        Path(summary.get("original_result_inventory_path", "")).resolve() == inventory
    )
    checks["inventory_sha256"] = (
        summary.get("original_result_inventory_sha256") == inventory_sha.lower() == sha(inventory)
    )

if dataset == "aro_visual_genome":
    checks["crop_root"] = (
        Path(summary.get("crop_root", "")).resolve() == Path(crop_root_raw).resolve()
    )
    checks["crop_contract"] = (
        summary.get("crop_contract") == "official_pil_crop_unclamped_xyxy_v1"
    )

failed = [name for name, passed in checks.items() if not passed]
if failed:
    print("BENCHMARK_MANIFEST_RESUME_SIGNATURE_MISMATCH=" + ",".join(failed))
    raise SystemExit(1)
print("BENCHMARK_MANIFEST_RESUME_SIGNATURE=matched")
PY
    then
        "${VALIDATE_CMD[@]}"
        echo "BENCHMARK_MANIFEST_RESUME_STATUS=validated_reuse"
        exit 0
    fi
    echo "BENCHMARK_MANIFEST_RESUME_STATUS=rebuild_required"
fi

mkdir -p \
    "$(dirname "$CAPTION_MANIFEST")" \
    "$(dirname "$IMG_MANIFEST")" \
    "$(dirname "$BENCHMARK_MANIFEST_SUMMARY")" \
    "$(dirname "$BENCHMARK_MANIFEST_VALIDATION")"

"${BUILD_CMD[@]}"
"${VALIDATE_CMD[@]}"

echo "BENCHMARK_MANIFEST_REAL_STATUS=passed"
