# Relation-Aware HiFi Pipeline: Stage Runbook

Last verified update: 2026-06-24

## 1. Purpose

This runbook is the execution companion to:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/relation_aware_hifi_pipeline_implementation_map.md
```

The implementation map describes the architecture, provenance, and current status. This runbook records how each verified stage is invoked and which configuration values it requires.

Never infer that a stage is safe to run merely because a script path exists. Respect the status gate in each section.

---

## 2. Status legend

| Status | Meaning |
|---|---|
| `LOCKED` | Canonical implementation and hashes are fixed; rerun only for a deliberate new dataset/run |
| `VERIFIED` | Successfully smoke-tested with validated outputs |
| `PRESENT — AUDIT PENDING` | Files exist in the locked archive but must be independently verified before a real run |
| `SOURCE CONFIRMED — NOT INTEGRATED` | Historical implementation path is known but no locked reusable wrapper is approved |
| `MISSING` | No exact reusable entry script has been identified |
| `DO NOT RUN YET` | Real execution is prohibited until the listed gate is completed |

---

## 3. Canonical project paths

```text
PROJECT_ROOT=/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1
SOURCE_REPO=/home/aali/projects/HiFi-Score
ARTIFACT_ROOT=/home/aali/projects/HIFI
IMPLEMENTATION_MAP=$PROJECT_ROOT/relation_aware_hifi_pipeline_implementation_map.md
RUNBOOK=$PROJECT_ROOT/PIPELINE_STAGE_RUNBOOK.md
PIPELINE_LOCK=$PROJECT_ROOT/archive_metadata/pipeline_lock.json
SOURCE_PATHS=$PROJECT_ROOT/SOURCE_PATHS.tsv
ROOT_SHA256SUMS=$PROJECT_ROOT/SHA256SUMS.txt
```

Historical Flickr smoke configuration:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/config/config_flickr8k_exp_first3_smoke.env
```

OpenImages reference preprocessing configuration:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/config/config_openimages_relations_450_reference.env
```

---

## 4. Global execution rules

1. Run `preview` before a real stage whenever the stage supports it.
2. Use a deliberately bounded smoke input before a full dataset.
3. Do not use `PIPELINE_FORCE=1` unless existing outputs are known to be invalid or intentionally disposable.
4. Keep relation counts, caption counts, shard counts, candidate counts, and GPU counts dynamic.
5. Preserve original baseline code and output schemas.
6. Every output-generating stage must expose RTPT-style progress and JSON wall-clock summaries.
7. Do not run the top-level pipeline in real mode while any included stage is still marked `AUDIT PENDING`.
8. After every generated audit/log/archive, copy the review artifact to `C:\Users\asser\Downloads\tables\` with `scp`.

Common top-level variables:

```bash
export PIPELINE_MODE=preview   # preview or real
export PIPELINE_FORCE=0        # 0 preserves/resumes valid outputs; 1 forces regeneration
export PIPELINE_GPU_IDS=0      # comma-separated IDs where supported
export PIPELINE_RUN_ID="${DATASET}_$(date -u +%Y%m%dT%H%M%SZ)"
```

---

## 5. Stage index

| Pipeline stage | Logical step | Status | Entry point |
|---|---:|---|---|
| Manifest prerequisite | 1 | `MISSING` | No approved builder yet |
| Stage 00 — Text HSG | 2 | `LOCKED` | `scripts/00_text_hsg/run_text_hsg_stage.sh` |
| Stage 01 — Relation extraction + merge | 3–4 | `VERIFIED` | `scripts/01_relation_extraction/run_relation_extraction_stage.sh` |
| Stage 02 — Visual preprocessing | 5 | `VERIFIED` | `scripts/02_preprocessing/run_all_preprocessing.sh` |
| Stage 03 — Candidate masks | 6 | `LOCKED — VERIFIED` | `scripts/03_candidate_masks/run_candidate_masks_stage.sh` |
| Stage 04 — Clean/rank pairs | 7 | `LOCKED — VERIFIED` | `scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh` |
| Stage 05 — Verifier crops | 8 | `LOCKED — VERIFIED` | `scripts/05_verifier_crops/run_verifier_crops_stage.sh` |
| Stage 06 — Qwen verifier | 9 | `LOCKED — VERIFIED` | `scripts/06_qwen_verifier/run_qwen_verifier_stage.sh` |
| Stage 07 — Aggregate/select pair | 10 | `MISSING` | No approved entry point |
| Stage 08 — Apply selected masks | 11 | `MISSING` | No approved entry point |
| Stage 09 — BLIP local recomputation | 12 | `MISSING WRAPPER` | Baseline script known |
| Stage 10 — HiFi injection/evaluation | 13 | `MISSING WRAPPERS` | Baseline scripts known |

---

## 6. Manifest prerequisite — standard dataset manifest

**Status:** `MISSING`

Known Flickr manifest:

```text
/home/aali/projects/HIFI/standard_bench_rel_hifi_v1/flickr8k_exp/flickr8k_exp_manifest_from_clean_merged.jsonl
```

Required row information:

```text
source sample index
caption ID
image ID
absolute image path
caption text
dataset split
optional source metadata
```

Required future configuration:

```text
DATASET
ANNOTATIONS
IMAGE_ROOT
CAPTION_MANIFEST
CAPTION_ID_PREFIX
```

**DO NOT RUN YET:** no canonical manifest-builder script has been recovered. Reuse an existing manifest only after schema, image-path, caption-count, and uniqueness validation.

---

## 7. Stage 00 — Textual HSG generation

**Status:** `LOCKED`

Entry and supporting scripts:

```text
$PROJECT_ROOT/scripts/00_text_hsg/run_text_hsg_stage.sh
$PROJECT_ROOT/scripts/00_text_hsg/run_text_hsg_sharded.py
$PROJECT_ROOT/scripts/00_text_hsg/generate_text_hsg_qwen.py
```

Canonical hashes:

```text
ca3aa3e1791d38a168b8438f31c363061d673fca559ccec165e390a1de202774  generate_text_hsg_qwen.py
de6090b645063504cff5ddf059684d4007581480847e6787614536c44722b78f  run_text_hsg_sharded.py
0e5d87608de51ba5007951717d66573f715c3d20d8d00c774c0b7692c5ebb51f  run_text_hsg_stage.sh
```

Locked production policy:

```text
Model: Qwen/Qwen3-32B
Prompt: hifi_paper_style_v1_plus_author_alignment_v1
Thinking: disabled
LLM calls per caption: 1
Temperature: 0.0
Seed: 1234
Normalizer: off
Repair LLM: off
Deterministic correction: off
Fallback: off
```

Required configuration:

```bash
export DATASET="your_dataset_id"
export CAPTION_MANIFEST="/absolute/path/caption_manifest.jsonl"
export TEXT_HSG_STAGE_DIR="/absolute/path/stage00_text_hsg"
export TEXT_HSG_JSONL="/absolute/path/your_dataset_hsg.jsonl"

# Keep wrapper-visible values aligned with the hard lock.
export TEXT_HSG_MODEL_NAME="Qwen/Qwen3-32B"
export TEXT_HSG_QWEN_NO_THINKING=1
export TEXT_HSG_NORMALIZER_MODE=off
export TEXT_HSG_NORMALIZER_MAX_NEW_TOKENS=1

export TEXT_HSG_LIMIT_SOURCE_ROWS=0
export TEXT_HSG_NUM_SHARDS=0
export TEXT_HSG_MAX_GPUS=0
export TEXT_HSG_INCLUDE_GPUS=""
export TEXT_HSG_MAX_RETRIES=1
export PIPELINE_LIVE_CHILD_LOGS=1
```

Notes:

- The generator hard-locks Qwen3-32B, non-thinking, greedy generation, normalizer off, fallback off, and seed 1234 even if deprecated compatibility flags differ.
- `TEXT_HSG_NUM_SHARDS=0` selects a stable shard count from allowed physical GPUs on the first run and records it in the stage summary.
- Without `PIPELINE_FORCE=1`, the wrapper uses invalid-shard-only regeneration.

Preview:

```bash
PIPELINE_MODE=preview \
bash "$PROJECT_ROOT/scripts/00_text_hsg/run_text_hsg_stage.sh" \
  /absolute/path/config.env
```

Real bounded smoke:

```bash
PIPELINE_MODE=real PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/00_text_hsg/run_text_hsg_stage.sh" \
  /absolute/path/config.env
```

Validation outputs:

```text
$TEXT_HSG_STAGE_DIR/stage_summary.json
$TEXT_HSG_JSONL
shard raw-audit JSONL
shard failure JSONL
saved shard logs
```

Pass requirements:

```text
manifest rows == successful HSG rows
failure rows == 0
thinking tags == 0
normalizer calls == 0
repair calls == 0
stable output exists and parses
```

---

## 8. Stage 01 — Caption-level relation extraction and merge

**Status:** `VERIFIED`

Entry and supporting scripts:

```text
$PROJECT_ROOT/scripts/01_relation_extraction/run_relation_extraction_stage.sh
$PROJECT_ROOT/scripts/01_relation_extraction/run_relation_extraction_sharded.py
$PROJECT_ROOT/scripts/01_relation_extraction/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py
$PROJECT_ROOT/scripts/01_relation_extraction/merge_relation_extraction_shards.py
```

Required configuration:

```bash
export DATASET="your_dataset_id"
export CAPTION_MANIFEST="/absolute/path/caption_manifest.jsonl"
export TEXT_HSG_JSONL="/absolute/path/your_dataset_hsg.jsonl"
export RELATION_OUTPUT_DIR="/absolute/path/stage01_relations"

export RELATION_MODEL_NAME="Qwen/Qwen3-8B"
export RELATION_LIMIT_SOURCE_ROWS=0
export RELATION_NUM_SHARDS=0
export RELATION_GPU_GROUPS=auto
export RELATION_MAX_WORKERS=0
export RELATION_MAX_RETRIES=1
export RELATION_CAPTION_ID_PREFIX="$DATASET"
export RELATION_ID_PREFIX="${DATASET}_rel_"
```

Behavior:

- Non-thinking mode is used because the stage wrapper does not pass `--qwen_thinking`.
- `RELATION_NUM_SHARDS=0` allows the launcher to derive a dynamic shard plan.
- With existing compatible `run_config.json`, the stage resumes unless forced.
- The merger validates manifest hash, shard count, missing HSG rows, and raw-audit coverage.

Preview:

```bash
PIPELINE_MODE=preview \
bash "$PROJECT_ROOT/scripts/01_relation_extraction/run_relation_extraction_stage.sh" \
  /absolute/path/config.env
```

Real bounded smoke or full run:

```bash
PIPELINE_MODE=real PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/01_relation_extraction/run_relation_extraction_stage.sh" \
  /absolute/path/config.env
```

Expected outputs:

```text
$RELATION_OUTPUT_DIR/run_config.json
$RELATION_OUTPUT_DIR/shards/
$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.jsonl
$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.raw_audit.jsonl
$RELATION_OUTPUT_DIR/merged/${DATASET}_relation_merge.summary.json
```

Pass requirements:

```text
processed shards == expected shards
raw audit rows == active manifest rows
missing HSG rows == 0
relation IDs unique
merge status == complete
```

---

## 9. Stage 02 — Seven-component visual preprocessing

**Status:** `VERIFIED`

Composite entry point:

```text
$PROJECT_ROOT/scripts/02_preprocessing/run_all_preprocessing.sh
```

Individual stage wrappers:

```text
run_sam.sh
run_oneformer.sh
run_saliency.sh
run_img_feats.sh
run_depth.sh
run_glip_raw.sh
run_glip_with_sam.sh
```

Required shared configuration:

```bash
export DATASET="your_dataset_id"
export OUT_ROOT="/absolute/path/dataset_output_root"
export IMG_MANIFEST="/absolute/path/unique_images.txt"
export CAPTION_MANIFEST="/absolute/path/caption_manifest.jsonl"
export TEXT_HSG_JSONL="/absolute/path/your_dataset_hsg.jsonl"
export IMG_FLAT_DIR="${OUT_ROOT}/images_flat"
export LOG_DIR="${OUT_ROOT}/logs"

export HIFI_SCORE_ROOT="/home/aali/projects/HiFi-Score"
export HIFI_HPG_ROOT="/home/aali/projects/HiFi-Score/HPG"

export SAM_OUT_DIR="${OUT_ROOT}/SAM"
export ONEFORMER_OUT_DIR="${OUT_ROOT}/OneFormer"
export SALIENCY_OUT_DIR="${OUT_ROOT}/Saliency"
export GLOB_IMG_FEAT_DIR="${OUT_ROOT}/img_feats"
export DEPTH_MAP_OUT_DIR="${OUT_ROOT}/depth_maps"
export GLIP_RAW_OUT_DIR="${OUT_ROOT}/GLIP"
export GLIP_WITH_SAM_OUT_DIR="${OUT_ROOT}/GLIP_with_SAM"

export SAM_CHECKPOINT="/absolute/path/sam_vit_h_4b8939.pth"
export GLIP_REPO="/absolute/path/GLIP"
export GLIP_CONFIG="/absolute/path/glip_Swin_L.yaml"
export GLIP_WEIGHT="/absolute/path/glip_large_model.pth"
export SALIENCY_REPO="/absolute/path/saliency_repo"
export SALIENCY_MODEL_PATH="/absolute/path/pfan_checkpoint.pth"
export BLIP2_GLOBAL_MODEL_TYPE="pretrain"
export DEPTH_MODEL="Intel/dpt-large"
export ONEFORMER_CONFIG="/workspace/OneFormer/configs/coco/dinat/oneformer_dinat_large_bs16_100ep.yaml"
export ONEFORMER_WEIGHTS="/absolute/or/container/path/oneformer_weights.pth"

export DOCKER_SAM="sam-base-repo"
export DOCKER_ONEFORMER="oneformer-base-repo-fixed-with-assets"
export DOCKER_HIFI="hifi:base"
export DOCKER_GLIP="hifi:glip-paper"

GPUS=(0 1 2 3)
export TOTAL_PARTS="${#GPUS[@]}"
export PREPROCESS_GPU_IDS="0,1,2,3"
```

Important BLIP rule:

```text
Global preprocessing image features use BLIP-2 model_type=pretrain.
The VG-dense checkpoint is not required for this global preprocessing stage.
VG-dense is reserved for later local region/phrase scoring.
```

Static/full preflight:

```bash
bash "$PROJECT_ROOT/scripts/02_preprocessing/preflight.sh" \
  /absolute/path/config.env --static-only

bash "$PROJECT_ROOT/scripts/02_preprocessing/preflight.sh" \
  /absolute/path/config.env --full
```

Preview all seven stages:

```bash
PIPELINE_MODE=preview PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/02_preprocessing/run_all_preprocessing.sh" \
  /absolute/path/config.env
```

Real run with resume/skip-valid behavior:

```bash
PIPELINE_MODE=real PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/02_preprocessing/run_all_preprocessing.sh" \
  /absolute/path/config.env
```

Run one preprocessing component:

```bash
PREPROCESS_GPU_IDS="0,1" \
PREPROCESS_DRY_RUN=0 \
PREPROCESS_LAUNCHER_DRY_RUN=0 \
PREPROCESS_GENERATOR_DRY_RUN=0 \
PREPROCESS_FORCE=0 \
bash "$PROJECT_ROOT/scripts/02_preprocessing/run_glip_raw.sh" \
  /absolute/path/config.env
```

Validate outputs:

```bash
python "$PROJECT_ROOT/scripts/02_preprocessing/validate_preprocessing_outputs.py" \
  --config /absolute/path/config.env \
  --stages sam,oneformer,saliency,img_feats,depth,glip_raw,glip_with_sam \
  --load_check 1
```

Expected artifact roots:

```text
$SAM_OUT_DIR
$ONEFORMER_OUT_DIR
$SALIENCY_OUT_DIR
$GLOB_IMG_FEAT_DIR
$DEPTH_MAP_OUT_DIR
$GLIP_RAW_OUT_DIR
$GLIP_WITH_SAM_OUT_DIR
```

---

## 10. Stage 03 — Relation candidate masks

**Status:** `LOCKED — VERIFIED`

Canonical files:

```text
c5c5c656096184b1e78b284835a0c55e7978cab5061776f300502d80ec2fa1d4  $PROJECT_ROOT/scripts/03_candidate_masks/generate_relation_candidate_masks.py
afa90e593b0ec3217282b9cb0620472b09eaf21bb553901b4d38983000e63054  $PROJECT_ROOT/scripts/03_candidate_masks/prepare_relation_candidate_manifest.py
3fc8aa7e8060aba80f5f95097649957dcee9146257e86abcb794a4732cdbca28  $PROJECT_ROOT/scripts/03_candidate_masks/run_candidate_masks_sharded.py
e2337d29e24ace00b4e354f0896f0602f8e9f366cb9be2f4534799a01c33404f  $PROJECT_ROOT/scripts/03_candidate_masks/run_candidate_masks_stage.sh
4b976fc650325253aad8b0ee912ab948c789915410d1cf21937b6f68d3e28acf  $PROJECT_ROOT/scripts/03_candidate_masks/validate_candidate_mask_outputs.py
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  $PROJECT_ROOT/scripts/03_candidate_masks/relcf_113_clean_real_mask_recovery_pairs.py
```

Required configuration:

```bash
export DATASET="your_dataset_id"
export OUT_ROOT="/absolute/path/stage02_preprocessing_root"
export RELATION_OUTPUT_DIR="/absolute/path/stage01_relations"
export CANDIDATE_MASK_OUTPUT_DIR="/absolute/path/stage03_candidate_masks"
export HIFI_SCORE_SOURCE_ROOT="/home/aali/projects/HiFi-Score"

export CANDIDATE_MASK_NUM_SHARDS=3
export CANDIDATE_MASK_PARALLEL_SHARDS=3
export CANDIDATE_MASK_TOP_PER_BOX=6
export CANDIDATE_MASK_FALLBACK_PER_BOX=3
export CANDIDATE_MASK_MAX_PER_ROLE=12
export CANDIDATE_MASK_MIN_GLIP_SCORE=0.0
export CANDIDATE_MASK_MIN_INSIDE_BOX=0.35
export CANDIDATE_MASK_MIN_BBOX_IOU=0.12
export CANDIDATE_MASK_MIN_BOX_FILL=0.08
export CANDIDATE_MASK_MIN_ROLE_MARGIN=0.02
export CANDIDATE_MASK_EMPTY_ROLE_FALLBACK=12
export CANDIDATE_MASK_CROSS_ROLE_IOU=0.85
export CANDIDATE_MASK_CROSS_ROLE_CONTAINMENT=0.94
export CANDIDATE_MASK_CROSS_ROLE_AREA_RATIO=0.75
export CANDIDATE_MASK_CROSS_ROLE_CENTER=0.015
```

`CANDIDATE_MASK_NUM_SHARDS` and `CANDIDATE_MASK_PARALLEL_SHARDS` are dynamic. Choose bounded CPU parallelism appropriate for the dataset and host. Stage 03 consumes precomputed artifacts and does not initialize a GPU model.

Required inputs:

```text
$RELATION_OUTPUT_DIR/merged/${DATASET}_relations.jsonl
$OUT_ROOT/GLIP/<image_stem>.npy
$OUT_ROOT/GLIP_with_SAM/<image_stem>.npy
$OUT_ROOT/SAM/<image_filename>_sam_result.npy
$OUT_ROOT/OneFormer/<image_stem>.npy
$OUT_ROOT/depth_maps/<image_stem>.npy
```

Preview, with no candidate outputs:

```bash
PIPELINE_MODE=preview PIPELINE_FORCE=0 bash "$PROJECT_ROOT/scripts/03_candidate_masks/run_candidate_masks_stage.sh"   /absolute/path/config.env
```

Real execution:

```bash
PIPELINE_MODE=real PIPELINE_FORCE=0 bash "$PROJECT_ROOT/scripts/03_candidate_masks/run_candidate_masks_stage.sh"   /absolute/path/config.env
```

Expected outputs:

```text
$CANDIDATE_MASK_OUTPUT_DIR/manifest/relation_candidate_manifest.jsonl
$CANDIDATE_MASK_OUTPUT_DIR/manifest/relation_candidate_manifest.summary.json
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/recovery_summary.json
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/retained_subject_candidates.jsonl
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/retained_object_candidates.jsonl
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/all_augmented_pair_metrics.csv
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/glip_independent_evidence.jsonl
$CANDIDATE_MASK_OUTPUT_DIR/relations/<relation_id>/candidate_admission_audit.csv
$CANDIDATE_MASK_OUTPUT_DIR/candidate_mask_validation.json
$CANDIDATE_MASK_OUTPUT_DIR/stage03_summary.json
```

Resume contract:

- skip only outputs whose required files, configuration fingerprint, generator hash, dependency hash, relation ID, and validation state match;
- regenerate stale/incomplete relations unless a safety condition stops execution;
- `PIPELINE_FORCE=1` may remove only relation directories proven to be contained under the configured Stage 03 root;
- direct launcher preview and wrapper preview are read-only.

Semantic contract:

- direct independent GLIP+SAM masks are retained;
- target-relation phrase masks are excluded by independent whole-token alias recomputation;
- SAM/OneFormer fallback remains active when a role has no direct mask;
- same-label and cross-role conflicts are audited before pair generation.

Verification checkpoint:

```text
18/18 Flickr relations passed
1013 candidate pairs validated
0 forbidden direct masks
18/18 relations skipped on resume
0 relations regenerated on resume
754 relation-output files unchanged byte-for-byte
```

---

## 11. Stage 04 — Candidate cleaning and relation-pair ranking

**Status:** `LOCKED — VERIFIED`

Entry and supporting scripts:

```text
$PROJECT_ROOT/scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh
$PROJECT_ROOT/scripts/04_clean_rank_pairs/prepare_clean_rank_manifest.py
$PROJECT_ROOT/scripts/04_clean_rank_pairs/run_clean_rank_pair_item.py
$PROJECT_ROOT/scripts/04_clean_rank_pairs/run_clean_rank_pairs_sharded.py
$PROJECT_ROOT/scripts/04_clean_rank_pairs/validate_clean_rank_pair_outputs.py
$PROJECT_ROOT/scripts/04_clean_rank_pairs/relcf_113_clean_real_mask_recovery_pairs.py
```

Canonical hashes:

```text
a2fa08ca5070ca6998ffad931f5851970b189a7ce9ce28b67a447e0f4f093f2b  prepare_clean_rank_manifest.py
a5ddf128ceed0eea326ff7f7e45e04ee6861b798b2bbba9888e0789160c173cf  run_clean_rank_pair_item.py
ee26ad0c5b86dd42dcda11314ad20f855c3eea4da3076a8190e347bfdc262f77  run_clean_rank_pairs_sharded.py
f64bb8970a119191dee0e3e5a0532bfa211b779cbe696fdd70923de3bf827427  validate_clean_rank_pair_outputs.py
a988a67203803ca038c5c1c1cb8fcf1301ff237092f455f69082b43251e9f41c  run_clean_rank_pairs_stage.sh
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  relcf_113_clean_real_mask_recovery_pairs.py
```

Required configuration:

```bash
export DATASET="your_dataset_id"
export CANDIDATE_MASK_OUTPUT_DIR="/absolute/path/stage03_candidate_masks"
export CLEAN_RANK_OUTPUT_DIR="/absolute/path/stage04_clean_rank_pairs"

export CLEAN_RANK_NUM_SHARDS=1
export CLEAN_RANK_PARALLEL_SHARDS=1
export CLEAN_RANK_FORCE=0

export CLEAN_RANK_TOP_PAIRS=20
export CLEAN_RANK_RENDER_PAIR_LIMIT=20

export CLEAN_RANK_CLUSTER_IOU=0.72
export CLEAN_RANK_CLUSTER_CONTAINMENT=0.88
export CLEAN_RANK_CLUSTER_CENTER=0.025
export CLEAN_RANK_CLUSTER_AREA_RATIO=0.62

export CLEAN_RANK_CROSS_ROLE_DUPLICATE_IOU=0.85
export CLEAN_RANK_CROSS_ROLE_DUPLICATE_CONTAINMENT=0.94
export CLEAN_RANK_CROSS_ROLE_DUPLICATE_AREA_RATIO=0.75
export CLEAN_RANK_CROSS_ROLE_DUPLICATE_CENTER=0.015
```

Safety requirements:

```text
CANDIDATE_MASK_OUTPUT_DIR must be a verified Stage 03 output root
CLEAN_RANK_OUTPUT_DIR must be separate from and outside Stage 03
relation IDs must pass the safe-ID policy
CLEAN_RANK_FORCE=0 is the default
CLEAN_RANK_FORCE=1 requires explicit review
```

Real execution:

```bash
bash "$PROJECT_ROOT/scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh" \
  /absolute/path/stage04_config.env
```

Dynamic sharding example for a bounded CPU run:

```bash
export CLEAN_RANK_NUM_SHARDS=3
export CLEAN_RANK_PARALLEL_SHARDS=3

bash "$PROJECT_ROOT/scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh" \
  /absolute/path/stage04_config.env
```

Primary outputs:

```text
$CLEAN_RANK_OUTPUT_DIR/manifest/clean_rank_manifest.jsonl
$CLEAN_RANK_OUTPUT_DIR/manifest/clean_rank_manifest_summary.json
$CLEAN_RANK_OUTPUT_DIR/clean_rank_launcher_summary.json
$CLEAN_RANK_OUTPUT_DIR/clean_rank_validation.json
$CLEAN_RANK_OUTPUT_DIR/stage04_summary.json
$CLEAN_RANK_OUTPUT_DIR/relations/<relation_id>/...
```

Required per-relation outputs:

```text
retained_subject_candidates_cleaned.jsonl
retained_object_candidates_cleaned.jsonl
candidate_cluster_audit.csv
all_current_pairs.csv
all_cleaned_pairs.csv
rejected_near_duplicate_pairs.csv
top_cleaned_pairs.csv
verifier_input.jsonl
cleaned_pair_summary.json
stage04_relation_summary.json
```

Pass requirements:

```text
all manifest relations have valid Stage 04 outputs
global validation status == passed
stage04_summary status == complete
cleaned + rejected pairs == cleaned subject/object Cartesian product
top pairs are the leading cleaned ranks
verifier rows match top pairs exactly
rejected pairs never appear in verifier input
all mask and candidate references resolve safely
stage and relation wall-clock values are valid
resume skips only matching validated fingerprints
```

Zero-rejection compatibility:

```text
An existing zero-byte rejected_near_duplicate_pairs.csv is accepted only when
cleaned_pair_summary["counts"]["rejected_cross_role_near_duplicates"] == 0.
```

Verification checkpoint:

```text
18/18 Flickr relations passed
3 shards / 3 parallel CPU shards
125 input subject candidates
144 input object candidates
1013 current pairs
60 cleaned subject candidates
79 cleaned object candidates
268 cleaned pairs
0 rejected cross-role pairs
201 verifier rows
18/18 relations skipped on resume
0 relations regenerated on resume
1942 relation-output files unchanged byte-for-byte
```

---

## 12. Stage 05 — Verifier-crop preparation

**Status:** `LOCKED — VERIFIED`

Entry and supporting scripts:

```text
$PROJECT_ROOT/scripts/05_verifier_crops/run_verifier_crops_stage.sh
$PROJECT_ROOT/scripts/05_verifier_crops/prepare_verifier_crop_manifest.py
$PROJECT_ROOT/scripts/05_verifier_crops/run_verifier_crop_shard.py
$PROJECT_ROOT/scripts/05_verifier_crops/run_verifier_crops_sharded.py
$PROJECT_ROOT/scripts/05_verifier_crops/merge_verifier_crop_shards.py
$PROJECT_ROOT/scripts/05_verifier_crops/validate_verifier_crop_outputs.py
$PROJECT_ROOT/scripts/05_verifier_crops/relcf_117_prepare_direct_mask_locked_crops.py
$PROJECT_ROOT/scripts/05_verifier_crops/relcf_51_build_standard_benchmark_outline_crops_v3.py
```

Canonical hashes:

```text
f9ffc020d5bc1847ee2f2264d19c55b0c51743b8b995f17ee4c273c66117f5b6  merge_verifier_crop_shards.py
1c0ba5bff38bfeb26d976fce9da6852019fe3ddb90e6668b8ff2cb72ed337f56  prepare_verifier_crop_manifest.py
d3b93fd8dd64b6cc1e0a21700bda46c86827eb525c670a50b5043f6fca7b9422  relcf_117_prepare_direct_mask_locked_crops.py
95fb686149989391f48c433a14becf0d048191d06fcb10e8befbc64e6ca34df4  relcf_51_build_standard_benchmark_outline_crops_v3.py
fdc8ed350bb30a7c0861149529d7f3df59c36ab3ce0b3ce36e5cdbb45e43f1cb  run_verifier_crop_shard.py
1d0dca41c6d4e65948c250561c794f9fff17e0186c2abdc052bb8a5c56dd1434  run_verifier_crops_sharded.py
22e571ffe5de928840c66813e46c18f3714abe129129388a3ef98b37117d1701  run_verifier_crops_stage.sh
651b0d85aee4abbf34e95d112feb395dda64bc9aef70eb909d00adced2c1701e  validate_verifier_crop_outputs.py
```

Required configuration file:

```bash
export STAGE05_STAGE04_ROOT="/absolute/path/stage04_clean_rank_pairs"
export STAGE05_STAGE03_MANIFEST="/absolute/path/stage03_candidate_masks/manifest/relation_candidate_manifest.jsonl"
export STAGE05_OUTPUT_ROOT="/absolute/path/stage05_verifier_crops"
export STAGE05_RUN_LOG_DIR="/absolute/path/logs/stage05_run"

export STAGE05_RUN_ID="stage05_$(date -u +%Y%m%dT%H%M%SZ)"
export STAGE05_NUM_SHARDS=4
export STAGE05_PARALLEL_SHARDS=4
export STAGE05_FORCE=0
```

Real execution:

```bash
bash "$PROJECT_ROOT/scripts/05_verifier_crops/run_verifier_crops_stage.sh" \
  /absolute/path/stage05_config.env
```

Input requirements:

```text
STAGE05_STAGE04_ROOT is a complete validated Stage 04 output root
STAGE05_STAGE03_MANIFEST is the matching authoritative Stage 03 relation manifest
all Stage 04 verifier_input.jsonl paths resolve
all subject/object masks and images resolve
Stage 03 relation families are semantic, spatial, or possessive
STAGE05_OUTPUT_ROOT does not already exist for generation mode
STAGE05_RUN_LOG_DIR is separate from the canonical output
```

Image-preserving sharding:

```text
Rows are grouped by resolved image path before sharding.
All relations and candidate pairs for one image stay in one active shard.
The number of active shards is min(configured shards, unique image groups).
```

Required crop contract:

```text
union crop around subject and object
context padding
white background outside retained context
red subject outline
blue object outline
no filled overlay
no text banner
```

Primary outputs:

```text
$STAGE05_OUTPUT_ROOT/locked_crops/<candidate_uid>/
$STAGE05_OUTPUT_ROOT/canonical_verifier_input.jsonl
$STAGE05_OUTPUT_ROOT/logical_to_canonical_aliases.jsonl
$STAGE05_OUTPUT_ROOT/canonical_equivalence_groups.jsonl
$STAGE05_OUTPUT_ROOT/crop_generation_failures.jsonl
$STAGE05_OUTPUT_ROOT/crop_generation_summary.json
$STAGE05_OUTPUT_ROOT/_stage05_metadata/
$STAGE05_OUTPUT_ROOT/stage05_completion.json
```

Pass requirements:

```text
manifest fingerprint is stable and complete
logical alias count equals Stage 04 verifier-row count
all canonical crop directories and metadata resolve inside the output root
copied subject/object masks are identical to Stage 04 source masks
clean and outlined crops are distinct
crop.jpg is the verifier-outline alias
transparent context and white-background contracts pass
red subject and blue object outlines are outside-only
render failures == 0
aggregate validation status == passed
positive wall-clock timing is recorded
```

Resume contract:

```text
STAGE05_FORCE must remain 0
existing output must contain stage05_completion.json
existing configuration fingerprint must match
the entire existing output must pass validation
valid resume generates 0 rows and skips every logical row
the rendering core is not rerun
```

Verified full smoke:

```text
201 logical rows
18 relations
1 image group
4 configured shards / 1 active shard
201 canonical crops
201 aliases
201 equivalence groups
0 failures
0 validation errors
generation wall clock: 262.719727392 seconds
resume: 0 generated / 201 skipped / 0 failed
resume core rerun: false
output unchanged on resume: true
configuration fingerprint:
9b486205096609d1b9caf6aca1c04840b98cd87b20a7eee1c60ce8c52dbd53f3
```

The outlined crop is only for Qwen relation verification. It must not replace the clean BLIP region.

`HiFi-Score_ref` is deferred until the normal reference-free pipeline is complete.

---

## 13. Stage 06 — Qwen relation verifier

**Status:** `SOURCE CONFIRMED — NOT INTEGRATED`

Historical launcher and verifier:

```text
/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_82_run_qwen_verifier_sharded.py
/home/aali/projects/HiFi-Score/relcf/relcf_19_qwen3vl32b_yesno_relation_verifier_openvocab_hierarchy_v2.py
```

Model:

```text
Qwen/Qwen3-VL-32B-Instruct
```

Verifier unit:

```text
subject + relation phrase + object
```

It must not verify isolated subject/object tokens. The output should retain YES/NO probability information, candidate IDs, crop path, relation ID, and provenance.

Required future configuration:

```text
candidate-pair manifest
verifier-crop root
model path/name
GPU groups
shards/workers
max retries
output shard root
resume/force
```

**DO NOT RUN YET:** inspect, copy, generalize, and smoke-test first.

---

## 14. Stage 07 — Aggregate verifier outputs and select best pair

**Status:** `LOCKED — VERIFIED WRAPPER`

Canonical files:

```text
f92c669d9d298db78f9b782fa095d5f96ff4438ef3bb888a69de4d1add3e9614  $PROJECT_ROOT/scripts/07_relation_selection/aggregate_and_select_relation_pairs.py
81c9d1cdf1b18f481f9c7fde29e6b2b87067600a1e53f1b0611c425ada85c998  $PROJECT_ROOT/scripts/07_relation_selection/validate_relation_pair_selection.py
9a6aa2571b32016dea72932f243b78bee42fa6dc9c583f7cd2815d379cefcaf2  $PROJECT_ROOT/scripts/07_relation_selection/run_stage07_selection.sh
```

Required behavior is implemented: strict one-to-one join by `candidate_uid`, dynamic grouping by `pipeline_item_id`, deterministic positive selection, explicit all-NO evidence, complete provenance, atomic outputs, RTPT, and fingerprint-safe resume.

Asset hashes use two different contracts:

```text
subject/object mask: Stage 05 logical boolean-mask digest
locked crop:         raw file SHA-256
```

The logical mask digest is `SHA256(str(mask.shape).encode("utf-8") + mask.tobytes())` after the canonical Stage 05 load/unwrap/squeeze/boolean conversion and non-empty 2-D validation.

**DO NOT RUN REAL AGGREGATION YET:** first complete and validate the full 201-candidate Stage 06 canonical output. Then run Stage 07 over the 18 real relation groups.

---

## 15. Stage 08 — Apply selected subject/object masks

**Status:** `MISSING`

Required behavior:

```text
selected relation ID
selected subject mask ID
selected object mask ID
source image ID
candidate provenance
Qwen P(YES)
original direct-GLIP pair
replacement reason
```

Suggested path only if no original implementation is recovered:

```text
$PROJECT_ROOT/scripts/07_apply_selection/apply_selected_relation_masks.py
```

**DO NOT RUN YET:** the exact BLIP input structure and phrase/mask alignment must be verified first.

---

## 16. Stage 09 — Recompute BLIP local relation scores

**Status:** `BASELINE KNOWN — RELATION-AWARE WRAPPER MISSING`

Expected baseline component:

```text
/home/aali/projects/HiFi-Score/blip2_matching_and_scoring.py
```

Supporting files to verify:

```text
/home/aali/projects/HiFi-Score/dataset.py
/home/aali/projects/HiFi-Score/text_hsg.py
/home/aali/projects/HiFi-Score/build_HPG.py
/home/aali/projects/HiFi-Score/mask_utils.py
/home/aali/projects/HiFi-Score/bbox.py
/home/aali/projects/HiFi-Score/glip_util_for_one_img.py
```

Required phrase-array invariants:

```python
grounded_position = grounded_phrase_idxs.index(phrase_index)
array_index = grounded_position + 1
```

```text
len(itc) == len(itm)
len(itc) == 1 + len(grounded_phrases)
len(itc) == 1 + len(grounded_phrase_idxs)
len(itc) == 1 + len(grounded_seg_idxs)
```

The Qwen outline crop must not be used for BLIP scoring. BLIP must use the clean selected subject-object region.

**DO NOT RUN YET:** identify the exact historical relation-aware entry script and VG-dense checkpoint contract.

---

## 17. Stage 10 — Relation-aware HiFi injection and evaluation

**Status:** `BASELINE KNOWN — RELATION-AWARE WRAPPERS MISSING`

Baseline scripts:

```text
/home/aali/projects/HiFi-Score/score.py
/home/aali/projects/HiFi-Score/test_flickr8k_exp.py
```

Required behavior:

```text
preserve original global score
preserve all non-relation local phrase scores
replace/inject only the selected relation-aware local score
preserve hierarchical phrase structure
run the original benchmark aggregation logic
```

Suggested paths only if no historical implementations are recovered:

```text
$PROJECT_ROOT/scripts/09_hifi_evaluation/inject_relation_scores_into_hifi.py
$PROJECT_ROOT/scripts/09_hifi_evaluation/evaluate_relation_aware_hifi.py
```

**DO NOT RUN YET:** exact injection and evaluation entry points are not locked.

---

## 18. Top-level launcher

Current top-level launcher:

```text
$PROJECT_ROOT/scripts/run_pipeline.sh
SHA256: bb9a1230850c0d938ac68d4697d43107d4e299783886be67d40245b9324ed5cf
```

It currently invokes:

```text
00_text_hsg
01_relation_extraction
02_preprocessing
03_candidate_masks
```

Preview all included stages:

```bash
PIPELINE_MODE=preview PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/run_pipeline.sh" \
  /absolute/path/config.env
```

The top-level launcher is verified through Stage 03. Real mode is permitted for Stages 00–03 after validating the dataset configuration. This command does not execute Stage 04 or later stages:

```bash
PIPELINE_MODE=real PIPELINE_FORCE=0 \
bash "$PROJECT_ROOT/scripts/run_pipeline.sh" \
  /absolute/path/config.env
```

Pipeline logs and summary:

```text
$PIPELINE_LOG_DIR/${PIPELINE_RUN_ID}_<stage>.log
$PIPELINE_SUMMARY_DIR/${PIPELINE_RUN_ID}.json
$PIPELINE_SUMMARY_DIR/${PIPELINE_RUN_ID}.stages.tsv
```

---

## 19. Consolidated configuration template for Stages 00–05

This is a template, not a ready-to-run dataset configuration. Replace every placeholder and validate paths before execution.

```bash
# Identity and common roots
export DATASET="your_dataset_id"
export OUT_ROOT="/absolute/path/dataset_output_root"
export CAPTION_MANIFEST="/absolute/path/caption_manifest.jsonl"
export IMG_MANIFEST="/absolute/path/unique_images.txt"
export IMG_FLAT_DIR="${OUT_ROOT}/images_flat"
export LOG_DIR="${OUT_ROOT}/logs"

# Pipeline control
export PIPELINE_MODE=preview
export PIPELINE_FORCE=0
export PIPELINE_GPU_IDS="0"
export PIPELINE_RUN_ID="${DATASET}_$(date -u +%Y%m%dT%H%M%SZ)"
export PIPELINE_LOG_DIR="${OUT_ROOT}/logs/pipeline"
export PIPELINE_SUMMARY_DIR="${OUT_ROOT}/logs/pipeline_summaries"

# Stage 00
export TEXT_HSG_STAGE_DIR="${OUT_ROOT}/stage00_text_hsg"
export TEXT_HSG_JSONL="${OUT_ROOT}/${DATASET}_hsg.jsonl"
export TEXT_HSG_MODEL_NAME="Qwen/Qwen3-32B"
export TEXT_HSG_QWEN_NO_THINKING=1
export TEXT_HSG_NORMALIZER_MODE=off
export TEXT_HSG_NORMALIZER_MAX_NEW_TOKENS=1
export TEXT_HSG_LIMIT_SOURCE_ROWS=0
export TEXT_HSG_NUM_SHARDS=0
export TEXT_HSG_MAX_GPUS=0
export TEXT_HSG_INCLUDE_GPUS=""
export TEXT_HSG_MAX_RETRIES=1
export PIPELINE_LIVE_CHILD_LOGS=1

# Stage 01
export RELATION_OUTPUT_DIR="${OUT_ROOT}/stage01_relations"
export RELATION_MODEL_NAME="Qwen/Qwen3-8B"
export RELATION_LIMIT_SOURCE_ROWS=0
export RELATION_NUM_SHARDS=0
export RELATION_GPU_GROUPS=auto
export RELATION_MAX_WORKERS=0
export RELATION_MAX_RETRIES=1
export RELATION_CAPTION_ID_PREFIX="${DATASET}"
export RELATION_ID_PREFIX="${DATASET}_rel_"

# Stage 02 output roots
export SAM_OUT_DIR="${OUT_ROOT}/SAM"
export ONEFORMER_OUT_DIR="${OUT_ROOT}/OneFormer"
export SALIENCY_OUT_DIR="${OUT_ROOT}/Saliency"
export GLOB_IMG_FEAT_DIR="${OUT_ROOT}/img_feats"
export DEPTH_MAP_OUT_DIR="${OUT_ROOT}/depth_maps"
export GLIP_RAW_OUT_DIR="${OUT_ROOT}/GLIP"
export GLIP_WITH_SAM_OUT_DIR="${OUT_ROOT}/GLIP_with_SAM"

# Stage 02 source/checkpoint/container values
export HIFI_SCORE_ROOT="/home/aali/projects/HiFi-Score"
export HIFI_HPG_ROOT="/home/aali/projects/HiFi-Score/HPG"
export SAM_CHECKPOINT="/absolute/path/sam_vit_h_4b8939.pth"
export GLIP_REPO="/absolute/path/GLIP"
export GLIP_CONFIG="/absolute/path/glip_Swin_L.yaml"
export GLIP_WEIGHT="/absolute/path/glip_weights.pth"
export SALIENCY_REPO="/absolute/path/saliency_repo"
export SALIENCY_MODEL_PATH="/absolute/path/pfan_checkpoint.pth"
export BLIP2_GLOBAL_MODEL_TYPE=pretrain
export DEPTH_MODEL="Intel/dpt-large"
export ONEFORMER_CONFIG="/workspace/OneFormer/configs/coco/dinat/oneformer_dinat_large_bs16_100ep.yaml"
export ONEFORMER_WEIGHTS="/absolute/or/container/path/oneformer_weights.pth"
export DOCKER_SAM="sam-base-repo"
export DOCKER_ONEFORMER="oneformer-base-repo-fixed-with-assets"
export DOCKER_HIFI="hifi:base"
export DOCKER_GLIP="hifi:glip-paper"
GPUS=(0)
export TOTAL_PARTS="${#GPUS[@]}"
export PREPROCESS_GPU_IDS="0"

# Stage 03 — verified dynamic CPU sharding
export CANDIDATE_MASK_OUTPUT_DIR="${OUT_ROOT}/stage03_candidate_masks"
export HIFI_SCORE_SOURCE_ROOT="/home/aali/projects/HiFi-Score"
export CANDIDATE_MASK_NUM_SHARDS=3
export CANDIDATE_MASK_PARALLEL_SHARDS=3
export CANDIDATE_MASK_TOP_PER_BOX=6
export CANDIDATE_MASK_FALLBACK_PER_BOX=3
export CANDIDATE_MASK_MAX_PER_ROLE=12
export CANDIDATE_MASK_MIN_GLIP_SCORE=0.0
export CANDIDATE_MASK_MIN_INSIDE_BOX=0.35
export CANDIDATE_MASK_MIN_BBOX_IOU=0.12
export CANDIDATE_MASK_MIN_BOX_FILL=0.08
export CANDIDATE_MASK_MIN_ROLE_MARGIN=0.02
export CANDIDATE_MASK_EMPTY_ROLE_FALLBACK=12
export CANDIDATE_MASK_CROSS_ROLE_IOU=0.85
export CANDIDATE_MASK_CROSS_ROLE_CONTAINMENT=0.94
export CANDIDATE_MASK_CROSS_ROLE_AREA_RATIO=0.75
export CANDIDATE_MASK_CROSS_ROLE_CENTER=0.015

# Stage 04 — verified candidate cleaning and ranking
export CLEAN_RANK_OUTPUT_DIR="${OUT_ROOT}/stage04_clean_rank_pairs"
export CLEAN_RANK_NUM_SHARDS=3
export CLEAN_RANK_PARALLEL_SHARDS=3
export CLEAN_RANK_FORCE=0
export CLEAN_RANK_TOP_PAIRS=20
export CLEAN_RANK_RENDER_PAIR_LIMIT=20

# Stage 05 — verified verifier-crop generation
export STAGE05_STAGE04_ROOT="${CLEAN_RANK_OUTPUT_DIR}"
export STAGE05_STAGE03_MANIFEST="${CANDIDATE_MASK_OUTPUT_DIR}/manifest/relation_candidate_manifest.jsonl"
export STAGE05_OUTPUT_ROOT="${OUT_ROOT}/stage05_verifier_crops"
export STAGE05_RUN_LOG_DIR="${OUT_ROOT}/logs/stage05"
export STAGE05_NUM_SHARDS=4
export STAGE05_PARALLEL_SHARDS=4
export STAGE05_FORCE=0
```

---

## 20. Resume, force, and cleanup policy

| Setting | Use |
|---|---|
| `PIPELINE_FORCE=0` | Default. Resume or skip validated outputs where supported. |
| `PIPELINE_FORCE=1` | Regenerate stage outputs only after explicit review. |
| Stage 00 invalid-shard mode | Default wrapper behavior when not forced. |
| Stage 01 resume | Used when a compatible `run_config.json` already exists. |
| Stage 02 skip-valid | Each artifact stage is validated and skipped when complete unless forced. |
| Stage 03 force | Supported with strict relation-ID and output-root containment guards; use only after explicit review. |
| Stage 04 force | Supported with safe relation paths, isolated outputs, and fingerprint validation; use only after explicit review. |
| Stage 05 force | Unsupported by the locked wrapper. Keep `STAGE05_FORCE=0`; regenerate only into a reviewed new output root. |
| Stage 05 resume | Requires a matching completion fingerprint and complete validation; valid resume skips every logical row and does not rerun the renderer. |

Never delete a run merely because it failed. Preserve logs and diagnostics until the replacement run and provenance archive are verified. When cleanup is approved, list candidates first, quarantine them, validate the active pipeline, then delete quarantine.

---

## 21. Next-stage command gate

Stages 03 through 07 are locked and verified at wrapper/smoke level. The full 201-candidate Stage 06 inference and real Stage 07 production aggregation remain separately gated.

Stage 06 audit sequence:

```text
1. Read the historical relcf_82 launcher and relcf_19 verifier completely.
2. Verify their exact input contract against locked Stage 05 canonical_verifier_input.jsonl.
3. Confirm that each request verifies the complete subject + relation phrase + object, never isolated tokens.
4. Preserve candidate UID, relation ID, crop path, relation family, YES/NO probability, model response, and provenance.
5. Verify Qwen/Qwen3-VL-32B-Instruct loading, GPU grouping, dynamic sharding, RTPT, wall-clock timing, retry handling, validation, and resume.
6. Search for and reuse the best existing implementation before creating any new script.
7. Copy or patch only inside the locked archive after the source passes the audit.
8. Run one-pair and bounded multi-family smoke tests before any complete Stage 06 run.
9. Keep HiFi-Score_ref deferred until the normal reference-free pipeline is complete.
10. Update documentation and lock metadata only after Stage 06 generation and resume proofs pass.
```


<!-- STAGE06_LOCK_CHECKPOINT_20260624 -->
## Stage 06 locked checkpoint — 2026-06-24

Stage 06 is installed at `scripts/06_qwen_verifier/` and is locked after a six-control mixed smoke covering spatial, semantic, and possessive relations on both YES and NO paths.

- Model: `Qwen/Qwen3-VL-32B-Instruct`
- Default Pass-1 generation/history limits: `768/768`
- GPU policy: dynamic discovery, four GPUs per worker, configurable worker cap
- Resume: exact input/core/model/token/prompt/token-ID/order/shard fingerprint required
- Outputs: `raw_verifier_output.jsonl` and sanitized `canonical_qwen_verifier_output.jsonl`
- Validation: exact one-level/one-status contract; level/status/decision consistency; probability sum; generation-cap and history-truncation rejection; source identity/order preservation
- Mixed smoke: 6/6 passed; 3 YES and 3 NO; two candidates per relation family; max Pass-1 output `588/768` tokens
- Canonical validator cross-process determinism: passed under `PYTHONHASHSEED=1` and `777` with byte-identical output
- Exact resume proof: passed without changing raw or canonical output bytes
- Fingerprint mismatch rejection: passed before inference
- Full 201-candidate Stage 06 run: not executed; requires separate approval

Canonical Stage 06 hashes:

```text
213f727f0f4c84b8b6d405ac6c4366abfc3e23930116e90073055a8ffa00bc7b  scripts/06_qwen_verifier/relcf_19_qwen3vl32b_exact_relation_consistency.py
b30cb44c7cef8e300da053230a8b560974f6b2f199622d33525ebea73e6aa61d  scripts/06_qwen_verifier/run_qwen_verifier_sharded.py
d91ae15d0ad373c2ddf7efcc60e8add7ab792a8aeaf542af73453d76a63929b7  scripts/06_qwen_verifier/run_qwen_verifier_stage.sh
568338f6794dfd5026965444420675303045084ee003c242fc48af3529422795  scripts/06_qwen_verifier/validate_qwen_verifier_outputs.py
```


<!-- STAGE07_LOCK_CHECKPOINT_20260624 -->
## Stage 07 locked checkpoint — 2026-06-24

Stage 07 is installed at `scripts/07_relation_selection/`. It performs deterministic candidate aggregation without Qwen inference.

```bash
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/07_relation_selection/run_stage07_selection.sh \
  --stage05-jsonl /path/to/canonical_verifier_input.jsonl \
  --stage06-jsonl /path/to/canonical_qwen_verifier_output.jsonl \
  --output-root /path/to/stage07_output
```

Default behavior is strict: complete candidate coverage, validated probabilities and level/status/decision consistency, Stage 05 logical mask-digest verification, raw crop-file hash verification, deterministic ties, no neutral fabricated rows, and all-NO evidence without replacement. `--resume` requires an exact semantic input/script/policy fingerprint.

The production command must not be run until the full 201-candidate Stage 06 canonical output is separately approved and available.
