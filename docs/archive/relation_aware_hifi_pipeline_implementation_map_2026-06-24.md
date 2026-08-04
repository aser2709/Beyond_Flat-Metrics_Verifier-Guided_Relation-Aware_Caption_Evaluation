# Relation-Aware HiFi Pipeline: Implementation Map and Handoff

Last verified update: 2026-06-24

## 1. Purpose

This document is the implementation map for the relation-aware HiFi pipeline.

The goal is to ensure that every logical pipeline stage has:

- one clear entry script,
- a full absolute path,
- documented inputs and outputs,
- a clear status,
- and a plan for making the stage reusable across datasets.

The intended datasets include:

- Flickr8k-Expert,
- OpenImages,
- GQA,
- ARO Visual Genome,
- Pascal50S,
- and future image-caption or relation benchmarks.

The pipeline is not considered complete until every stage has an actual entry script.

---

## 2. Main project locations

### Locked pipeline archive

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1
```

### Main source-code repository

```text
/home/aali/projects/HiFi-Score
```

### Main experiment and artifact root

```text
/home/aali/projects/HIFI
```

### Locked archive bookkeeping files

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/README.md

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/SOURCE_PATHS.tsv

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/SHA256SUMS.txt

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/pipeline_lock.json

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/PIPELINE_STAGE_RUNBOOK.md
```

---

## 3. Core implementation rules

### 3.1 Dynamic relation count

The number of extracted relations must never be hardcoded.

The historical Flickr run produced:

```text
9707 accepted relation rows
```

This is only a historical reference value.

A future dataset may produce any number of relations. Every downstream stage must determine the number of relations from its actual input files.

The following values must not be used as fixed pipeline constants:

```text
9707 Flickr relation rows
5822 Flickr source captions
399 OpenImages relations
216 benchmark pairs
```

These are dataset-specific historical results.

### 3.2 Dynamic shard count

The historical Flickr relation-extraction run used 16 shards.

The number of shards must eventually be configurable through a parameter such as:

```text
--num-shards
```

The shard count and relation count are independent:

- the shard count controls how source captions are divided,
- the relation count depends on the relations extracted from those captions.

### 3.3 Dataset-independent core logic

Dataset-specific information should be passed through arguments or configuration files.

Examples include:

```text
dataset name
manifest path
image root
textual HSG path
output root
caption ID prefix
relation ID prefix
number of shards
GPU list
preprocessing output roots
```

The main extraction, candidate generation, pair ranking, verification, BLIP scoring, and final HiFi logic should remain shared across datasets.

### 3.4 Preserve the original baseline

The original HiFi components should not be silently modified.

The following baseline components must remain traceable:

```text
SAM
OneFormer
GLIP
BLIP-2
textual HSG construction
HPG construction
original score aggregation
```

Any relation-aware modification should be implemented in separate scripts or clearly isolated code paths.

### 3.5 Verify scripts before locking them

The implementation map is guidance, not unquestioned truth. Before a script is copied, patched, or promoted, independently verify its role, inputs, outputs, sharding, resume behavior, validation, dataset assumptions, RTPT coverage, and wall-clock summaries.

Create a new script only after confirming that no suitable existing implementation can be recovered.

---

## 4. Full pipeline overview

| Step | Stage | Current status |
|---:|---|---|
| 1 | Build a standard dataset manifest | Producer still not identified; existing manifests may be reused only after validation |
| 2 | Build textual HSGs | **Final Stage 00 locked**: Qwen3-32B, one call per caption, non-thinking, no normalizer/repair/fallback |
| 3 | Extract caption-level relations in dynamic shards | Integrated and smoke-tested |
| 4 | Merge relation and audit shards | Integrated, byte-preserving, and smoke-tested |
| 5 | Run visual preprocessing | Seven runners integrated and smoke-tested |
| 6 | Generate subject and object mask candidates | **Locked and verified**: direct-mask retention, semantic guard, sharding, validation, and resume passed |
| 7 | Clean candidates and generate/rank relation pairs | **Locked and verified**: complete cleaning, ranking, validation, sharding, timing, and resume passed |
| 8 | Prepare locked crops for the relation verifier | **Locked and verified**: historical rendering core preserved; manifest, image-preserving sharding, merge, validation, timing, and resume passed |
| 9 | Run the Qwen relation verifier | **Locked and verified**: exact-relation prompt, dynamic four-GPU sharding, RTPT, fingerprint-safe resume, canonical sanitization, and six-control YES/NO smoke passed |
| 10 | Aggregate verifier outputs and select the best pair | Exact reusable entry script not yet identified |
| 11 | Apply selected subject/object masks | Exact reusable entry script not yet identified |
| 12 | Recompute BLIP local relation scores | Baseline component known; relation-aware wrapper not yet confirmed |
| 13 | Inject relation results into HiFi and evaluate | Baseline scoring known; final relation-aware entry points not yet confirmed |

---

# 5. Step 1 — Standard dataset-manifest construction

## Status

```text
NOT YET IDENTIFIED
```

## Required role

This stage should convert the source dataset into a standard JSONL manifest consumed by the relation-extraction and preprocessing stages.

```text
raw dataset annotations
        ↓
standard dataset manifest
```

## Known Flickr manifest

```text
/home/aali/projects/HIFI/standard_bench_rel_hifi_v1/flickr8k_exp/flickr8k_exp_manifest_from_clean_merged.jsonl
```

## Missing information

The exact script that created this manifest has not yet been confirmed.

Before creating a new script, search the repositories for the original producer.

## Required generic interface

A future manifest builder should accept dataset-specific information such as:

```text
--dataset-name
--annotations
--image-root
--output-jsonl
--caption-id-prefix
```

## Required output fields

Each row should preserve enough information for later stages, such as:

```text
source sample index
caption ID
image ID
image path
caption text
dataset split
optional source metadata
```

## Suggested generic entry script if no original script is found

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/00_manifest/build_standard_manifest.py
```

---

# 6. Step 2 — Caption-level relation extraction

## Status

```text
CONFIRMED AND LOCKED
```

## Locked script

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py
```

## Original source script

```text
/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py
```

## Secondary verified historical copy

```text
/home/aali/projects/HIFI/final_locked_hifi_relation_results/scripts/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py
```

## Purpose

The script reads a standard dataset manifest and textual HSG information, then extracts structured subject-relation-object triplets from each caption.

```text
caption
+ textual HSG information
        ↓
subject-relation-object requests
```

## Confirmed Flickr inputs

### Manifest

```text
/home/aali/projects/HIFI/standard_bench_rel_hifi_v1/flickr8k_exp/flickr8k_exp_manifest_from_clean_merged.jsonl
```

### Textual HSG

```text
/home/aali/projects/HIFI/Flickr/GPT_text/flickr8k_hsg_by_gpt_v2.txt
```

## Confirmed historical model configuration

```text
Model: Qwen/Qwen3-8B
Backend: local Hugging Face
torch_dtype: float16
device_map: auto
attention implementation: eager
Qwen thinking: disabled
max_new_tokens: 512
temperature: 0.0
minimum confidence: 0.3
maximum relations per caption: unlimited
source-row limit: unlimited
trust_remote_code: disabled
```

## Dataset-dependent arguments

The following values should remain configurable:

```text
manifest path
textual HSG path
output relation JSONL
output raw-audit JSONL
output summary JSON
caption ID prefix
relation ID prefix
model name
number of shards
shard ID
confidence threshold
```

---

# 7. Step 3 — Parallel relation-extraction launcher

## Status

```text
IMPLEMENTED, LOCKED, AND SMOKE-TESTED
```

## Active locked launcher

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/run_relation_extraction_sharded.py
```

## Integrated stage wrapper

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/run_relation_extraction_stage.sh
SHA256: 106b01d46279f1f2f680f38278e5e38ba04981fdbb7443cf051a16515d87c044
```

## Confirmed behavior

The launcher dynamically accepts:

```text
dataset ID
manifest JSONL
textual-HSG JSONL
output directory
number of shards
GPU selection
resume or force behavior
model settings
```

It validates completed shards, resumes missing work, writes a GPU plan, and records wall-clock timing. The historical Flickr 16-shard shell launcher is provenance only and must not be used as the active generic entry point.

## Verified one-image Flickr smoke result

```text
Dataset: flickr8k_exp_first3_smoke
Source captions: 8
Shards: 1
GPU: 0
Relation rows: 18
Raw-audit rows: 8
Missing HSG rows: 0
Status: passed
```

---

# 8. Step 4 — Merge relation-extraction shards

## Status

```text
IMPLEMENTED, LOCKED, AND SMOKE-TESTED
```

## Active locked merger

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/merge_relation_extraction_shards.py
SHA256: 48abc109f59437260eccf9f4a43d7b73cf0b20e28eb6f0259aaeec71ac73c33c
```

## Confirmed behavior

The merger performs byte-preserving numeric shard concatenation. It does not parse and rewrite JSON, sort records globally, deduplicate rows, or alter fields.

It records:

```text
processed shard count
expected shard count
relation row count
raw-audit row count
unique relation IDs
input and output hashes
wall-clock timing
```

## Verified one-image Flickr smoke result

```text
Processed shards: 1/1
Relation rows: 18
Raw-audit rows: 8
Unique relation IDs: 18
Byte preserving: true
Inserted separator bytes: 0
JSON rewritten: false
Status: complete
```

Historical Flickr references remain useful provenance only:

```text
Historical relation rows: 9707
Historical raw-audit rows: 5822
```

---

# 9. Step 5 — Visual preprocessing

## Status

```text
CONFIRMED
```

## Main launcher

```text
/home/aali/projects/HIFI/real_preprocess_launcher/run_all_real_preprocess.sh
```

## Supporting scripts

```text
/home/aali/projects/HIFI/real_preprocess_launcher/preflight.sh

/home/aali/projects/HIFI/real_preprocess_launcher/prepare_flat_images.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_stage.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_sam.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_oneformer.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_glip_raw.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_glip_with_sam.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_depth.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_saliency.sh

/home/aali/projects/HIFI/real_preprocess_launcher/run_img_feats.sh

/home/aali/projects/HIFI/real_preprocess_launcher/validate_real_outputs.py
```

## Purpose

This stage produces the visual artifacts used by the original and relation-aware HiFi pipelines:

```text
flat image directory
SAM masks
OneFormer masks
raw GLIP detections
GLIP+SAM masks
depth information
saliency information
global image features
```

## Existing dataset configurations

```text
/home/aali/projects/HIFI/real_preprocess_launcher/config_openimages_relations_450.env

/home/aali/projects/HIFI/real_preprocess_launcher/config_gqa_relation_aware_smoke20.env

/home/aali/projects/HIFI/real_preprocess_launcher/config_aro_vg_relation_full.env

/home/aali/projects/HIFI/real_preprocess_launcher/config_aro_vg_relation_smoke.env

/home/aali/projects/HIFI/real_preprocess_launcher/config_pascal50s_hsg_alignment_full.env
```

## Missing Flickr configuration

A confirmed Flickr-specific preprocessing configuration has not yet been identified.

The next implementation should either locate the historical Flickr configuration or create a generic configuration template.

---


## Locked Step 5 implementation checkpoint — 2026-06-20

### Current status

```text
PARTIALLY VERIFIED — RAW-GLIP RECOVERY AUDIT REQUIRED BEFORE ANY NEW MODEL RUN
```

The locked preprocessing implementation now exists under:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing
```

The original `real_preprocess_launcher` paths above remain useful provenance, but the active locked copies are now the scripts under this locked directory.

### Verified locked launcher files

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/prepare_flat_images.sh
SHA256: 06da9dd9589e00988c841bd829b86354e303fae19fe442df04897951f7a777bf

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/preflight.sh
SHA256: 530d44047c0d2ddf9cd0530e2c5d2b48ebdc8cc23c7662e92d4e8d0a06f96f6c

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/run_stage.sh
SHA256: 74e9da7bbd4aec8f3296a60370a88b3e49822e0f07e519d6991f2e03077c7a97

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/config/config_openimages_relations_450_reference.env
SHA256: 553a5854341f1f010c63ebd1eb956acb600300bc17399b14b8c465244db174f9
```

### Verified locked generator files

```text
SAM generator
SHA256: fb01a662cb8930af0b93cdeb496747a0fe1aacd42df2d0f0e00388e75f61e113

OneFormer generator
SHA256: b6fd8fca9738416143e86b5cf6f79783bfe00f33b56fde8efd5fe3acbd013d55

PFAN/saliency generator
SHA256: 4c6aca36e1c92a284822a666192c7e0de80fb218a00e2c294490386687b0ddd6

BLIP-2 global-image-feature generator
SHA256: 1d52bf4bda9c68d548c78bdae5525033a0c7ea2ae8791ae21b12aad445e25718

DPT/depth generator
SHA256: 3772cfa6fb5fdc8224b6a8cc278bb38b60d2abc1c63ed2f9cc146b0637bcd333

Raw-GLIP generator
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/generators/generate_glip_raw.py
SHA256: 48e28121ec568773cf3316742e4a78b194b4ac12bc9bca86e47ba32fc4370aa3

Patched GLIP+SAM generator
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/generators/generate_glip_with_sam.py
SHA256: 8d2d1c78e8469892b0a3148a57a7d987f008bbdc8e40ba1a2b0220a5d61a8d57
```

The GLIP+SAM generator was patched from historical SHA256
`a9e157df572acd9426f69f48aa8a3e22438a1e21b4b51143c603c635258db779`.
A rollback copy was retained at:

```text
/tmp/generate_glip_with_sam.before_locked_patch_v2.py
```

### Vendored RTPT compatibility package

The Docker images did not consistently contain the external `rtpt` package. A local compatibility package was therefore installed under the locked generator directory:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/generators/rtpt/__init__.py
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/generators/rtpt/rtpt.py
```

This avoids repeated `pip install`, internet dependence, container mutation, and version drift. Its final hashes still need to be recorded in the next chat before the Step 5 checkpoint is locked.

### Verified OpenImages preprocessing state before recovery

```text
Expected flat images:              347
Valid flat-image symlinks:         347
Existing valid Raw GLIP:           314
Missing Raw GLIP:                   33
Invalid Raw GLIP:                    0
Existing valid GLIP+SAM:           314
Missing GLIP+SAM:                   33
Invalid GLIP+SAM:                    0
```

Canonical image manifest:

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/real_preprocess_manifests/unique_images.txt
SHA256: 5d3885912a494566bd41c2eff13d6967b9ee108e906a04a2c1084771b1348e01
```

### GLIP+SAM validation completed

The patched GLIP+SAM generator passed a complete real-data dry-run with the historical artifacts:

```text
Selected images:                  347
Valid Raw GLIP:                   314
Missing Raw GLIP:                  33
Invalid Raw GLIP:                   0
Valid existing GLIP+SAM:          314
Invalid existing GLIP+SAM:          0
Generated outputs:                  0
Runtime initialized:            False
Status:             dry_run_incomplete
```

A real one-image SAM smoke test also passed using:

```text
Image: 00c5be8db0e25f5e.jpg
Docker: sam-base-repo:latest
Checkpoint: /home/aali/projects/HiFi-Score/repro_steps/sam_official_v1/checkpoints/sam_vit_h_4b8939.pth
GPU: 0, Tesla V100-SXM3-32GB-H
```

The temporary regenerated output matched the historical output statistics exactly:

```text
Candidates: 1
Phrases:    3
Entities:   4
Masks:      6
```

The production `GLIP_with_SAM` directory remained unchanged during this smoke test.

Smoke-test audit directory:

```text
/tmp/step5_glip_with_sam_real_sam_smoke_v2
```

### Missing-33 recovery workspace

The exact 33-image recovery subset was constructed under a Docker-visible path:

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/recovery/step5_missing33_raw_glip_v1
```

Important files:

```text
flat_missing33/
missing33_manifest.json
missing33_image_names.txt
missing33_source_images.txt
config_missing33_glip_raw.env
raw_glip_before.tsv
raw_glip_after.tsv
```

The subset validation passed:

```text
All flat images:        347
Existing Raw GLIP:      314
Missing Raw GLIP:        33
Subset symlinks:         33
Valid targets:           33
Duplicate names:          0
```

### Failed recovery attempts that must not be repeated

1. The first recovery config placed the caption manifest under `/tmp`. The Docker containers mounted `/home/aali` only, so all 16 shards failed with `FileNotFoundError`. No model inference occurred in that attempt.
2. Exporting a Bash array `GPUS=(0)` did not control the Python launcher. A scalar environment value is required, but the current launcher still selected all 16 GPUs even though the corrected recovery config recorded `configured_gpu_ids: [0]`.

Failed work directory from the invisible-manifest attempt:

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/.preprocess_work/20260620T213339Z_3557560
```

Do not remove failed-run logs until the recovery audit is complete.

### Critical unresolved anomaly — audit before any new run

The corrected recovery command was intended as a dry-run, but the stage summary says:

```text
dry_run: false
status: passed
selected_images: 33
shard_count: 16
successful_shards: 16
failed_shards: 0
configured_gpu_ids: [0]
selected_gpu_ids: [0, 1, 2, ..., 15]
```

Summary path:

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/logs/stage_summaries/glip_raw_missing33_glip_raw_dry_visible_v1.json
```

The worker commands recorded in that summary do not export a dry-run variable to `generate_glip_raw.py`. The final comparison also reported that these files differ:

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/recovery/step5_missing33_raw_glip_v1/raw_glip_before.tsv
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/recovery/step5_missing33_raw_glip_v1/raw_glip_after.tsv
```

Therefore the supposed dry-run may already have generated some or all of the 33 missing Raw-GLIP artifacts. No further Raw-GLIP or GLIP+SAM generation is allowed until this is audited.

### Immediate next actions for the next chat

The next chat must begin with a read-only audit. It must not launch GLIP, SAM, or any other model before completing these checks:

1. Recompute the current Raw-GLIP count.
2. Compare `raw_glip_before.tsv` and `raw_glip_after.tsv` by filename, size, and modification time.
3. Identify exactly which files were created or modified by run `missing33_glip_raw_dry_visible_v1`.
4. Validate the schema of every current Raw-GLIP artifact, especially newly created files.
5. Confirm whether the current state is `314/347`, partially recovered, or `347/347`.
6. Inspect `run_stage.sh` and `generate_glip_raw.py` to determine why the dry-run flag was not propagated.
7. Inspect why `configured_gpu_ids: [0]` still resulted in all 16 GPUs being selected.
8. Record hashes for the vendored RTPT files.
9. If all 347 Raw-GLIP files already exist and validate, do not regenerate them; proceed to a controlled GLIP+SAM missing-only dry-run after fixing launcher propagation.
10. If any Raw-GLIP files remain missing or invalid, patch the launcher first, validate the patch, then regenerate only the remaining files.

Do not update `SOURCE_PATHS.tsv`, `pipeline_lock.json`, or the root `SHA256SUMS.txt` until the Step 5 artifact state and launcher behavior are fully resolved.

## Locked Stage 00–02 integration checkpoint — 2026-06-21

> Historical checkpoint. The Stage 00 script hashes and model-policy text in this subsection were superseded by the final author-aligned Stage 00 lock dated 2026-06-22. Stage 01 and Stage 02 results remain valid. The active Stage 00 hashes are recorded in Appendix A and `pipeline_lock.json`.

### Status

```text
PASSED END-TO-END ON ONE FLICKR8K-EXPERT IMAGE
```

### Single top-level launcher

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/run_pipeline.sh
SHA256: 468211d3197f8e49847ac6631957550543903c745bf5131d50211e430b2a95e3
```

The launcher currently integrates:

```text
00_text_hsg
01_relation_extraction + merge
02_preprocessing
```

### Stage 00 — textual HSG

Active files:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/00_text_hsg/generate_text_hsg_qwen.py
SHA256: 3bce8e43e7db3d929d40912fed1c838ddcc0cf5100a09684b77306f744f2c4af

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/00_text_hsg/run_text_hsg_sharded.py
SHA256: 14385d985edce81b1352e6ab5a752df554280c97aa556f8fc2a2d9e90fe04030

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/00_text_hsg/run_text_hsg_stage.sh
SHA256: 3970fb0239fd6c8eef003a7b99e02c1307a9476786bd47772ffd82d5020e03f1
```

Verified fixes:

```text
Qwen thinking mode disabled
Thinking/meta output explicitly rejected
Fallback output remains disabled
Invalid prior partial outputs archived
Child generator log streamed live and also saved
Resume and shard validation preserved
```

Verified result:

```text
Manifest rows: 8
Unique captions: 8
HSG rows: 8
Audit rows: 8
Failure rows: 0
Qwen no-thinking: true
Status: passed
```

### Stage 01 — relation extraction and merge

Active wrapper:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/run_relation_extraction_stage.sh
SHA256: 106b01d46279f1f2f680f38278e5e38ba04981fdbb7443cf051a16515d87c044
```

Verified result:

```text
Source captions: 8
LLM calls: 8
Relation rows: 18
Unique relation IDs: 18
Missing HSG rows: 0
Merge validation: passed
Status: passed
```

### Stage 02 — all seven preprocessing runners

Active composite launcher:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/run_all_preprocessing.sh
SHA256: bbd6a247d4729dbbfaaf8b669b9ce250f248d9390be34aeef4903eba26aaebd3
```

Shared stage launcher:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/run_stage.sh
SHA256: fc4cc3da9699f1ab8e39ae9a2798c5a9da884a41b1c841391962ca1c4f5162a1
```

Dataset-independent validator:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/validate_preprocessing_outputs.py
SHA256: 68817a73ccc68a5f6a9c3487e548dec0d02fb07a5818d4c0d542fcc48e38f166
```

The validator now reads expected image-caption pairs directly from `CAPTION_MANIFEST` and uses the legacy dataset registry only as a compatibility fallback. Temporary dataset names therefore do not need to be added to production `dataset.py`.

All seven runners passed and produced loadable outputs:

```text
SAM
OneFormer
Saliency
BLIP-2 global image features using model_type=pretrain
Depth
Raw GLIP
GLIP+SAM
```

Important BLIP-2 rule:

```text
Global preprocessing img_feats uses BLIP-2 pretrain.
The VG-dense checkpoint is not required at this preprocessing stage.
VG-dense remains relevant later for local region/phrase scoring.
```

GLIP+SAM caption coverage:

```text
Caption source: CAPTION_MANIFEST
Expected image-caption pairs: 8
Missing candidate entries: 0
Status: passed
```

### Smoke-test paths

```text
Smoke root:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline

Config:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/config/config_flickr8k_exp_first3_smoke.env
SHA256: 6a1858fae9a01cbace8d3dcd99b642a93ba1b7c90bb1a36a48f0d14301d9c244

Caption manifest:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/inputs/caption_manifest_8rows.jsonl
SHA256: b62989ea7a0a25c64e7dc0b40fd9912e5899ff71904be3a568c7da5d8e52752b

Image manifest:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/inputs/unique_images.txt
SHA256: a3c2ba54e8bd7977fc302dc4843e46c89a8753a6cccdba6a77bb0ece43308dd3
```

Final successful run:

```text
Run ID: flickr_first3_resume_after_validator_fix_20260621T152512Z
Exit code: 0
Pipeline status: passed
Wall clock: 9.111585 seconds for validation/resume run
```

Final log and summary:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/logs/flickr_first3_resume_after_validator_fix_20260621T152512Z.console.txt

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/summaries/flickr_first3_resume_after_validator_fix_20260621T152512Z.json
```

### RTPT and live-log coverage

Verified coverage:

```text
Top-level pipeline: stage-level RTPT-style progress and wall-clock JSON summary
Stage 00: per-caption generator progress, shard progress, live child-log streaming, saved child log
Stage 01: shard progress and wall-clock summary
Stage 02: stage progress, per-shard progress, per-generator progress, and wall-clock summaries
```

Remaining consistency improvement:

```text
Stage 01 worker logs and Stage 02 container-internal logs are not yet streamed with the same detail as Stage 00. Launcher-level progress is visible and worker logs are retained.
```

### Files intentionally not updated at this checkpoint

```text
SOURCE_PATHS.tsv
pipeline_lock.json
root SHA256SUMS.txt
PDF mirror
```

These should be updated only when the user explicitly decides to checkpoint-lock this integrated state.

---

# 10. Step 6 — Candidate-mask generation

## Status

```text
LOCKED — VERIFIED
```

The canonical Stage 03 files are:

```text
c5c5c656096184b1e78b284835a0c55e7978cab5061776f300502d80ec2fa1d4  scripts/03_candidate_masks/generate_relation_candidate_masks.py
afa90e593b0ec3217282b9cb0620472b09eaf21bb553901b4d38983000e63054  scripts/03_candidate_masks/prepare_relation_candidate_manifest.py
3fc8aa7e8060aba80f5f95097649957dcee9146257e86abcb794a4732cdbca28  scripts/03_candidate_masks/run_candidate_masks_sharded.py
e2337d29e24ace00b4e354f0896f0602f8e9f366cb9be2f4534799a01c33404f  scripts/03_candidate_masks/run_candidate_masks_stage.sh
4b976fc650325253aad8b0ee912ab948c789915410d1cf21937b6f68d3e28acf  scripts/03_candidate_masks/validate_candidate_mask_outputs.py
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  scripts/03_candidate_masks/relcf_113_clean_real_mask_recovery_pairs.py
```

Historical source provenance remains:

```text
/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_115_generate_glip_independent_sam_oneformer_recovery.py
SHA256: a5c05b5cd08e393c120168a4695394e38b9f889709f5ea91d9d51dd4d1c2de42
```

The original source file was not modified. The verified `relcf_113` ranking helper was copied into the locked Stage 03 directory and hash-locked locally.

## Locked behavior

Stage 03 now:

- prepares a dataset-independent relation-candidate manifest from the merged Stage 01 relation JSONL;
- loads SAM, OneFormer, depth, raw-GLIP provenance, and aligned `GLIP_with_SAM` artifacts;
- preserves direct independent GLIP+SAM subject/object masks as candidates;
- supports direct mask tensors with arbitrary leading detection dimensions, including `[1,1,H,W]`;
- excludes direct masks from target-relation phrases when the phrase text contains whole-token aliases for both target roles, even if GLIP grounded only one entity;
- keeps SAM and OneFormer fallback active when one role has no independent GLIP mask;
- uses whole-token/controlled alias matching rather than arbitrary substring matching;
- validates relation IDs and output-root containment before creation, overwrite, or deletion;
- stores generator/dependency hashes and a configuration fingerprint for safe resume;
- coordinates all configured CPU shards and validates globally only after every shard completes;
- records per-item/per-shard RTPT and JSON wall-clock timing;
- independently validates candidate masks, pair references, CSV row counts, path containment, provenance, semantic guards, fingerprints, and hashes.

Relation-phrase detections remain diagnostic evidence only. They are never required for candidate admission and their direct masks are forbidden from the subject/object candidate pools.

## Verified Flickr smoke tests

One-relation semantic-guard smoke:

```text
relation: flickr8k_exp_smoke_rel_000000_r00
subject candidates: 5
object candidates: 12
candidate pairs: 60
retained direct subject masks: 3
retained direct object masks: 0
forbidden target-relation candidates: 0
status: passed
```

Complete preserved first-three-image relation set:

```text
relations: 18/18 passed
relation outputs: 18/18
subject candidates: 125
object candidates: 144
candidate pairs: 1013
GLIP evidence rows: 105
phrase-inventory rows: 170
forbidden direct masks: 0
global validation: passed
```

Corrected resume proof:

```text
relations skipped: 18
relations regenerated: 0
relation-output files compared: 754
relation outputs unchanged: true
before/after inventory SHA256: 7a940368846488b50d02bde82c4c2b5d4b557c1272c49dbc5eb8b34f62e123d6
canonical Stage 03 output unchanged: true
```

Final evidence archive:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage03_first3_smoke_20260623T202128Z/stage03_first3_smoke_20260623T202128Z_corrected_resume_review.zip
SHA256: c254fb2b37915354750fd50eb97e1f42d718c140b711c193747b64798fe28311
```

Stage 03 is now approved for real execution with validated dataset configuration. Stage 04 and later stages remain outside this lock.

---

# 11. Step 7 — Candidate cleaning and relation-pair ranking

## Status

```text
LOCKED — VERIFIED
```

## Canonical locked files

```text
a2fa08ca5070ca6998ffad931f5851970b189a7ce9ce28b67a447e0f4f093f2b  scripts/04_clean_rank_pairs/prepare_clean_rank_manifest.py
a5ddf128ceed0eea326ff7f7e45e04ee6861b798b2bbba9888e0789160c173cf  scripts/04_clean_rank_pairs/run_clean_rank_pair_item.py
ee26ad0c5b86dd42dcda11314ad20f855c3eea4da3076a8190e347bfdc262f77  scripts/04_clean_rank_pairs/run_clean_rank_pairs_sharded.py
f64bb8970a119191dee0e3e5a0532bfa211b779cbe696fdd70923de3bf827427  scripts/04_clean_rank_pairs/validate_clean_rank_pair_outputs.py
a988a67203803ca038c5c1c1cb8fcf1301ff237092f455f69082b43251e9f41c  scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  scripts/04_clean_rank_pairs/relcf_113_clean_real_mask_recovery_pairs.py
```

## Provenance and design decision

The canonical cleaning and ranking core is the unchanged historical implementation:

```text
/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_113_clean_real_mask_recovery_pairs.py
SHA256: 5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac
```

The historical `relcf_114_run_clean_real_mask_recovery_pairs.py` was audited and rejected as the final locked runner because it is only a subprocess orchestration wrapper and does not provide the dataset-independent manifest, sharding, safe resume, validation, RTPT, timing, or output-containment guarantees required by this pipeline.

Stage 04 is separate from Stage 03. Stage 03 uses selected canonical metric helpers while producing retained candidates and initial pair metrics, but it does not execute the complete candidate clustering, cross-role near-duplicate rejection, cleaned Cartesian pair rebuilding, ranking, and verifier-handoff workflow implemented by `relcf_113`.

## Locked behavior

Stage 04 now:

- discovers relation directories from the verified Stage 03 output and creates a dataset-independent manifest;
- validates relation IDs, required input files, hashes, and safe output containment;
- executes the unchanged `relcf_113` core once per relation inside an isolated Stage 04 relation directory;
- clusters near-duplicate subject and object candidates independently;
- selects cleaned role candidates and writes the candidate-cluster audit;
- rebuilds the cleaned subject-object Cartesian product;
- rejects cross-role near-duplicate pairs;
- recalculates and deterministically ranks canonical pair metrics;
- writes the top-ranked verifier handoff rows;
- supports dynamic CPU sharding and bounded parallel shard execution;
- stores a configuration fingerprint covering implementation hashes, Stage 03 inputs, thresholds, and output limits;
- skips only fully validated matching outputs and regenerates stale or invalid outputs;
- records per-relation, per-shard, and stage-level RTPT-style progress;
- records positive high-resolution wall-clock timing using nanosecond timestamps;
- strictly validates cleaned candidates, mask paths, pair references, Cartesian counts, ranking continuity, top-pair ordering, verifier ordering, and rejection exclusion;
- accepts a zero-byte `rejected_near_duplicate_pairs.csv` only when the recorded rejection count is zero.

## Canonical outputs per relation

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

## Verified Flickr smoke tests

Real one-relation generation and resume:

```text
relation: flickr8k_exp_smoke_rel_000000_r00
input subjects: 5
input objects: 12
current pairs: 60
cleaned subjects: 1
cleaned objects: 9
cleaned pairs: 9
rejected pairs: 0
verifier rows: 9
resume generated: 0
resume skipped: 1
relation-output files unchanged: 111
status: passed
```

Evidence:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage04_one_relation_smoke_20260624T002229Z/stage04_one_relation_smoke_20260624T002229Z_review.zip
SHA256: 308ff67a37aad3ef20593ff7bc9ca00e09e2db462c40fa1bed75f46eb1b2d70f
```

Complete preserved first-three-image relation set:

```text
relations: 18/18 passed
shards: 3
parallel shards: 3
input subject candidates: 125
input object candidates: 144
current pairs: 1013
cleaned subject candidates: 60
cleaned object candidates: 79
cleaned pairs: 268
rejected cross-role pairs: 0
top pairs: 201
verifier rows: 201
cluster-audit rows: 269
first-run wall clock: 13.014071759 seconds
global validation: passed
```

Resume proof:

```text
relations skipped: 18
relations regenerated: 0
relations failed: 0
relation-output files compared: 1942
relation outputs unchanged: true
before/after inventory SHA256: c6bd5f8868fdd36c87298b76f0c60083a55e93fecce73c7af842cd871ce2b5d5
resume wall clock: 1.696289345 seconds
source Stage 03 unchanged: true
isolated Stage 03 unchanged: true
canonical Stage 04 output unchanged: true
```

Final evidence archive:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage04_first3_smoke_20260624T003347Z/stage04_first3_smoke_20260624T003347Z_review.zip
SHA256: 42396954b8729d9a3561e7c9f7cbfba4a3ec3164c49d8b710ec99b6a618472be
```

At the Stage 04 checkpoint, Stage 05 and later stages were still outside that lock. Stage 05 and Stage 06 were subsequently installed, verified, and locked at the checkpoints documented below; The Stage 07 wrapper is now installed and locked; real Stage 07 production aggregation and later stages remain pending.

---

# 12. Step 8 — Verifier-crop preparation

## Status

```text
LOCKED — VERIFIED
```

## Canonical locked files

```text
f9ffc020d5bc1847ee2f2264d19c55b0c51743b8b995f17ee4c273c66117f5b6  scripts/05_verifier_crops/merge_verifier_crop_shards.py
1c0ba5bff38bfeb26d976fce9da6852019fe3ddb90e6668b8ff2cb72ed337f56  scripts/05_verifier_crops/prepare_verifier_crop_manifest.py
d3b93fd8dd64b6cc1e0a21700bda46c86827eb525c670a50b5043f6fca7b9422  scripts/05_verifier_crops/relcf_117_prepare_direct_mask_locked_crops.py
95fb686149989391f48c433a14becf0d048191d06fcb10e8befbc64e6ca34df4  scripts/05_verifier_crops/relcf_51_build_standard_benchmark_outline_crops_v3.py
fdc8ed350bb30a7c0861149529d7f3df59c36ab3ce0b3ce36e5cdbb45e43f1cb  scripts/05_verifier_crops/run_verifier_crop_shard.py
1d0dca41c6d4e65948c250561c794f9fff17e0186c2abdc052bb8a5c56dd1434  scripts/05_verifier_crops/run_verifier_crops_sharded.py
22e571ffe5de928840c66813e46c18f3714abe129129388a3ef98b37117d1701  scripts/05_verifier_crops/run_verifier_crops_stage.sh
651b0d85aee4abbf34e95d112feb395dda64bc9aef70eb909d00adced2c1701e  scripts/05_verifier_crops/validate_verifier_crop_outputs.py
```

## Historical source provenance

The two rendering cores were copied without modification:

```text
/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_117_prepare_direct_mask_locked_crops.py
SHA256: d3b93fd8dd64b6cc1e0a21700bda46c86827eb525c670a50b5043f6fca7b9422

/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_51_build_standard_benchmark_outline_crops_v3.py
SHA256: 95fb686149989391f48c433a14becf0d048191d06fcb10e8befbc64e6ca34df4
```

## Locked input contract

Stage 05 reads all Stage 04 `relations/<relation_id>/verifier_input.jsonl` rows and joins the authoritative `relation_family` from the verified Stage 03 relation manifest.

Each logical row must resolve:

```text
pipeline_item_id / relation_id
caption
subject
relation phrase
object
image_path
subject_mask_path
object_mask_path
candidate rank and pair provenance
relation_family
```

## Locked behavior

Stage 05 now:

- discovers all verifier rows dynamically from the selected Stage 04 output;
- joins and validates `semantic`, `spatial`, or `possessive` relation families from Stage 03;
- generates safe deterministic candidate UIDs without trusting dataset-specific path fragments;
- groups complete image records together before sharding so one image is never split across active shards;
- runs the unchanged historical renderer in isolated shard output roots;
- preserves the approved verifier-crop contract;
- merges canonical crops, aliases, equivalence groups, failures, and shard metadata;
- rewrites temporary absolute paths before atomic promotion;
- validates copied-mask identity, output containment, crop dimensions, transparent context, white background, red subject outline, blue object outline, aliases, metadata, and aggregate counts;
- records external RTPT-style progress and high-resolution wall-clock timing;
- refuses the historical `--force` behavior on an established output root;
- resumes only when the configuration fingerprint matches and the existing output passes complete validation;
- skips all valid rows without rerunning the rendering core.

## Canonical verifier-crop contract

```text
union crop around subject and object
context padding
white background outside retained context
red subject outline
blue object outline
no filled mask overlay
no text banner
```

The outlined crop is for Qwen relation verification only. The clean crop remains separate and must not be replaced automatically in later BLIP scoring.

## Canonical outputs

```text
locked_crops/<candidate_uid>/
canonical_verifier_input.jsonl
logical_to_canonical_aliases.jsonl
canonical_equivalence_groups.jsonl
crop_generation_failures.jsonl
crop_generation_summary.json
_stage05_metadata/
stage05_completion.json
```

## Verified Flickr8k-Expert benchmark membership

The smoke manifest was checked against the authoritative Flickr8k-Expert record for `1056338697_4f7d7ce270.jpg`:

```text
raw human-judgement rows: 24
unique evaluated candidate captions: 8
smoke manifest captions matched: 8/8
ratings per evaluated caption: 3
image/candidate propagation bug: not present
```

The Flickr8k ground-truth captions are reference captions and are not additional candidate rows in the normal reference-free HiFi-Score path.

Evidence:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage05_benchmark_membership_pair_smoke_20260624T041324Z/stage05_benchmark_membership_pair_smoke_20260624T041324Z_review.zip
SHA256: 17009d9aebbfafe5c53fe3a789fbc01f5c58453dfd2b5fac8cce0b69471e293f
```

## Verified complete Stage 05 smoke

```text
logical verifier rows: 201
relations: 18
image groups: 1
configured shards: 4
active image-preserving shards: 1
successful shards: 1
failed shards: 0
canonical crops: 201
logical aliases: 201
equivalence groups: 201
crop directories: 201
render failures: 0
validation errors: 0
relation families: spatial 116, possessive 67, semantic 18
launcher wall clock: 162.771342686 seconds
generation wall clock: 262.719727392 seconds
output files excluding completion state: 1824
output inventory SHA256: 240f7c5498e79c322fb4b7ad4b098fbd51ec0b88d6a9af8dfb9cf68dea26f5c9
configuration fingerprint: 9b486205096609d1b9caf6aca1c04840b98cd87b20a7eee1c60ce8c52dbd53f3
```

Resume proof:

```text
generated: 0
skipped: 201
failed: 0
rendering core rerun: false
output unchanged: true
before/after inventory TSV SHA256: 4e394b3993b2d5dbfc6ed6699d615356932360de9af2911e306d2b3df8fd4bcf
resume wall clock: 49.527655765 seconds
Stage 04 unchanged: true
installed scripts unchanged: true
canonical Stage 05 output unchanged: true
documentation and lock checkpoint unchanged during smoke: true
Qwen executed: false
```

Final evidence:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage05_full201_smoke_20260624T051535Z/stage05_full201_smoke_20260624T051535Z_review.zip
SHA256: 35081a9b895d62bcc0b5d42b14e0df2581a343164b5253be21b54e072de5447b
```

Stage 05 remains approved and locked for real reference-free pipeline execution with validated Stage 03 and Stage 04 inputs. Stage 06 and the Stage 07 wrapper are installed, smoke-tested, and locked. The full 201-candidate Stage 06 Flickr inference remains separately gated; after its canonical output is verified, execute the real 18-relation Stage 07 aggregation.

The reference-aware `HiFi-Score_ref` and relation-aware reference variant are explicitly deferred until the normal reference-free pipeline is complete.

---

# 13. Step 9 — Qwen relation verification

## Status

```text
LOCKED — VERIFIED
```

## Canonical installed entry point

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/06_qwen_verifier/run_qwen_verifier_stage.sh
```

## Canonical installed files

```text
213f727f0f4c84b8b6d405ac6c4366abfc3e23930116e90073055a8ffa00bc7b  scripts/06_qwen_verifier/relcf_19_qwen3vl32b_exact_relation_consistency.py
b30cb44c7cef8e300da053230a8b560974f6b2f199622d33525ebea73e6aa61d  scripts/06_qwen_verifier/run_qwen_verifier_sharded.py
d91ae15d0ad373c2ddf7efcc60e8add7ab792a8aeaf542af73453d76a63929b7  scripts/06_qwen_verifier/run_qwen_verifier_stage.sh
568338f6794dfd5026965444420675303045084ee003c242fc48af3529422795  scripts/06_qwen_verifier/validate_qwen_verifier_outputs.py
```

## Model and exact-relation contract

```text
Model: Qwen/Qwen3-VL-32B-Instruct
Default Pass-1 generation limit: 768 tokens
Default Pass-1 history limit: 768 tokens
GPUs per worker: 4
Default maximum workers: 3
YES tokenizer IDs: [7414, 9454, 9693, 9834, 14004, 14080]
NO tokenizer IDs:  [902, 2152, 2308, 2753, 5664, 8996]
```

The verifier evaluates the complete directional subject–relation–object phrase. It must assign the hierarchy level to the exact quoted relation rather than to a weaker component relation such as touching, holding, or manual control.

Required consistency:

```text
LEVEL_3 or LEVEL_4  <=> CONFIRMED     <=> YES
LEVEL_0, 1, or 2    <=> NOT_CONFIRMED or CONTRADICTED <=> NO
```

## Input and output role

The canonical Stage 05 input is:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/flickr8k_exp/smoke_test/first3_pipeline/recovery/stage05_full201_smoke_20260624T051535Z/05_verifier_crops/canonical_verifier_input.jsonl
SHA256: e26f28c1a28f719780bb754195389a0afeba702057cd8757cbec3d68fc2dbc5c
Rows: 201
```

Stage 06 writes both the direct raw verifier output and a canonical sanitized output. The canonical validator preserves newly generated evidence, probabilities, decision, exact-relation level/status, timing, token IDs, and provenance while stripping inherited historical score, decision, aggregation, calibration, threshold, and temporary-path fields.

The verifier probability is used by the locked Stage 07 wrapper to select the best valid candidate pair. It does not replace BLIP ITC or ITM scores.

## Verified boundary

The installed-wrapper six-control smoke, deterministic serialization proof, exact-resume proof, and altered-input fingerprint rejection all passed. The complete checkpoint is recorded in the Stage 06 lock section at the end of this document.

```text
Full Flickr 201-candidate Stage 06 inference: NOT EXECUTED — separate approval required
Stage 07 implementation: LOCKED — VERIFIED WRAPPER (production aggregation pending full Stage 06 run)
Next action: separately approve the full 201-candidate Stage 06 inference, then execute real Stage 07 aggregation
```

---

# 14. Step 10 — Aggregate verifier outputs and select the best pair

## Status

```text
LOCKED — VERIFIED WRAPPER
REAL 18-RELATION PRODUCTION AGGREGATION NOT YET EXECUTED
```

## Canonical locked files

```text
f92c669d9d298db78f9b782fa095d5f96ff4438ef3bb888a69de4d1add3e9614  scripts/07_relation_selection/aggregate_and_select_relation_pairs.py
81c9d1cdf1b18f481f9c7fde29e6b2b87067600a1e53f1b0611c425ada85c998  scripts/07_relation_selection/validate_relation_pair_selection.py
9a6aa2571b32016dea72932f243b78bee42fa6dc9c583f7cd2815d379cefcaf2  scripts/07_relation_selection/run_stage07_selection.sh
```

## Locked role

Stage 07 joins the complete Stage 05 candidate manifest to the canonical Stage 06 verifier output by `candidate_uid`, groups dynamically by `pipeline_item_id`, and emits exactly one auditable relation result per group.

Selection order among internally valid positive candidates is:

```text
higher yes_probability
lower candidate_rank
lexicographically smaller pair_key
lexicographically smaller candidate_uid
```

All-NO groups emit no replacement and preserve the strongest rejected candidate under `evidence_*` fields.

## Asset-hash contract

Stage 05 mask hashes are semantic mask digests, not raw `.npy` file hashes:

```text
subject_mask_sha256 = SHA256(str(bool_mask.shape) + bool_mask.tobytes())
object_mask_sha256  = SHA256(str(bool_mask.shape) + bool_mask.tobytes())
locked_crop_sha256  = raw file SHA-256
```

The Stage 07 aggregator and independent validator use the exact Stage 05 boolean-mask loading and digest logic. The correction was verified against all 402 real Stage 05 subject/object mask references without rewriting any mask or manifest row.

## Production boundary

The full 201-candidate Stage 06 inference and real 18-relation Stage 07 aggregation remain unexecuted at this checkpoint. Stage 08 remains unstarted.

---

# 15. Step 11 — Apply selected masks or patch relation inputs

## Status

```text
EXACT SCRIPT NOT YET IDENTIFIED
```

## Required role

This stage should take the selected candidate pair and apply it to the relation-aware scoring inputs.

```text
selected subject candidate
+ selected object candidate
        ↓
final relation mask IDs
or
patched BLIP relation input
```

## Required behavior

The stage should preserve:

```text
relation ID
subject mask ID
object mask ID
source image ID
candidate provenance
Qwen P(YES)
original direct-GLIP pair information
replacement reason
```

## Important requirement

The selected mask IDs must be mapped into the exact array or JSON structure used by BLIP scoring without breaking the original phrase alignment.

## Next action

Search for scripts containing logic related to:

```text
replace relation mask IDs
patch BLIP JSON
selected subject mask
selected object mask
relation segmentation indices
```

## Suggested generic path if needed

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/07_apply_selection/apply_selected_relation_masks.py
```

---

# 16. Step 12 — Recompute BLIP local relation scores

## Status

```text
BASELINE COMPONENT CONFIRMED
EXACT RELATION-AWARE ENTRY SCRIPT NOT FULLY CONFIRMED
```

## Expected main BLIP script

```text
/home/aali/projects/HiFi-Score/blip2_matching_and_scoring.py
```

The existence and active server location of this path should be verified before locking it into the archive.

## Supporting baseline files to verify

```text
/home/aali/projects/HiFi-Score/dataset.py

/home/aali/projects/HiFi-Score/text_hsg.py

/home/aali/projects/HiFi-Score/build_HPG.py

/home/aali/projects/HiFi-Score/mask_utils.py

/home/aali/projects/HiFi-Score/bbox.py

/home/aali/projects/HiFi-Score/glip_util_for_one_img.py
```

Some of these files may exist under a subdirectory such as:

```text
/home/aali/projects/HiFi-Score/HPG
```

Their exact active paths should be verified.

## Purpose

BLIP computes:

```text
global image-caption matching
local phrase-region ITC scores
local phrase-region ITM scores
```

For relation-aware scoring, BLIP should recompute the local score using the selected clean subject-object visual region.

## Important distinction

The Qwen verifier crop contains colored outlines and is used only for verification.

BLIP should use the clean selected subject-object region, not the outlined diagnostic crop.

## Phrase-array alignment requirement

For a grounded phrase:

```python
grounded_position = grounded_phrase_idxs.index(phrase_index)
array_index = grounded_position + 1
```

The `+1` is required because index `0` stores the global image-caption score.

Expected invariants:

```python
len(itc) == len(itm)

len(itc) == 1 + len(grounded_phrases)

len(itc) == 1 + len(grounded_phrase_idxs)

len(itc) == 1 + len(grounded_seg_idxs)
```

## Missing implementation information

The exact entry script or wrapper that:

```text
loads selected relation masks
recomputes relation ITC/ITM
writes updated BLIP matching outputs
```

has not yet been fully identified.

## Suggested generic path if needed

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/08_blip_scoring/recompute_selected_relation_blip_scores.py
```

---

# 17. Step 13 — Relation-aware HiFi injection and evaluation

## Status

```text
BASELINE SCORING SCRIPT KNOWN
EXACT RELATION-AWARE ENTRY SCRIPT NOT YET CONFIRMED
```

## Expected baseline scoring script

```text
/home/aali/projects/HiFi-Score/score.py
```

## Expected Flickr evaluation script

```text
/home/aali/projects/HiFi-Score/test_flickr8k_exp.py
```

These paths should be verified on the server before being copied into the locked archive.

## Required role

The final relation-aware stage should combine:

```text
original global HiFi score
original local phrase scores
selected relation-aware local score
hierarchical phrase structure
```

The selected relation score should be inserted at the correct phrase position while preserving all original non-relation phrase scores.

## Important requirement

The original HiFi aggregation logic should remain unchanged except for the clearly defined relation-aware local-score replacement or injection.

## Missing implementation information

The exact script used for:

```text
phrase-level relation injection
relation-aware BLIP score replacement
final pairwise benchmark evaluation
final relation-aware accuracy calculation
```

has not yet been identified.

## Suggested generic paths if needed

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/09_hifi_evaluation/inject_relation_scores_into_hifi.py

/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/09_hifi_evaluation/evaluate_relation_aware_hifi.py
```

---

# 18. Confirmed OpenImages reference implementation

The OpenImages work should be treated as the current reference implementation for candidate generation and verification.

## Reference root

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/glip_independent_sam_oneformer_full399_v1
```

## Locked final relation-aware results

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/final_files/relation_aware_hifi_score_results_v2_final_locked
```

## Final verifier input

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/final_vlm_relation_verifier_openvocab_hierarchy_v1_cleanrun_split.jsonl
```

## Manual relation ground truth

```text
/home/aali/projects/HIFI/Open_Image/openimages_relations_450/manual_relation_ground_truth.jsonl
```

The OpenImages implementation should be examined to recover the missing stages:

```text
best Qwen pair selection
selected-mask application
BLIP relation recomputation
final relation-score injection
```

---

# 19. Scripts still missing or requiring verification

| Missing or uncertain role | Required next action |
|---|---|
| Standard manifest builder | Search for original producer |
| Generic shard merger | Search, otherwise create |
| Flickr preprocessing configuration | Search, otherwise create |
| Qwen output aggregator | Search for best-pair selection logic |
| Selected-mask application | Search for mask-ID replacement logic |
| Relation-aware BLIP recomputation | Identify exact entry script |
| Final relation-aware HiFi injection | Identify exact script |
| Final relation-aware evaluation entry point | Identify exact script |
| Baseline helper paths | Verify active server locations |

---

# 20. Required repository search before creating missing scripts

The next developer or chat should first search both roots:

```text
/home/aali/projects/HiFi-Score

/home/aali/projects/HIFI
```

Search concepts should include:

```text
manifest
merge shard
P(YES)
p_yes
best pair
selected pair
selected candidate
max yes
replace mask
relation mask
patch BLIP
grounded_seg_idxs
phrase-level relation
relation injection
relation-aware score
```

Search historical output folders as well as source-code folders because some experiment scripts may have been copied into result directories.

Do not immediately recreate a missing script merely because its filename is unknown.

First search by implementation terms inside all Python and shell files.

---

# 21. Desired final generic script layout

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/
├── README.md
├── SOURCE_PATHS.tsv
├── SHA256SUMS.txt
├── archive_metadata/
│   └── pipeline_lock.json
├── configs/
│   ├── flickr8k_exp.env
│   ├── openimages.env
│   ├── gqa.env
│   └── aro_vg.env
└── scripts/
    ├── 00_manifest/
    │   └── build_standard_manifest.py
    ├── 01_relation_extraction/
    │   ├── extract_caption_relations.py
    │   ├── run_relation_extraction_sharded.sh
    │   └── merge_relation_extraction_shards.py
    ├── 02_preprocessing/
    │   └── run_visual_preprocessing.sh
    ├── 03_candidate_masks/
    │   ├── generate_relation_candidates.py
    │   └── run_relation_candidate_generation.py
    ├── 04_candidate_pairs/
    │   ├── clean_and_rank_relation_pairs.py
    │   └── run_relation_pair_preparation.py
    ├── 05_verifier_crops/
    │   └── prepare_relation_verifier_crops.py
    ├── 06_qwen_verifier/
    │   ├── run_relation_verifier_sharded.py
    │   ├── verify_relation_pair.py
    │   └── select_best_verified_relation_pair.py
    ├── 07_apply_selection/
    │   └── apply_selected_relation_masks.py
    ├── 08_blip_scoring/
    │   └── recompute_selected_relation_blip_scores.py
    └── 09_hifi_evaluation/
        ├── inject_relation_scores_into_hifi.py
        └── evaluate_relation_aware_hifi.py
```

These generic filenames describe the target architecture.

They do not mean that all files already exist.

Where an original script exists, it should be copied and documented rather than unnecessarily rewritten.

---

# 22. Documentation and execution guide

The stage-by-stage execution contract is maintained in:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/PIPELINE_STAGE_RUNBOOK.md
```

The runbook records, for every stage:

- current verification status,
- exact entry and supporting scripts,
- required inputs and expected outputs,
- required configuration variables,
- model, checkpoint, Docker, GPU, shard, RTPT, resume, and validation settings,
- preview, smoke-test, and full-run command templates,
- and explicit `DO NOT RUN YET` gates for unverified or missing stages.

The implementation map explains what exists and why. The runbook explains how verified stages are invoked. Both documents must be updated together after each verified checkpoint.

---

# 23. Handoff instructions for the next chat

The next chat must treat this merged 2026-06-24 map, `PIPELINE_STAGE_RUNBOOK.md`, and `archive_metadata/pipeline_lock.json` as the current source of truth.

Workflow rules:

1. Do not rerun completed Stage 00 model-selection experiments.
2. Preserve the final Stage 00 configuration: Qwen3-32B, one non-thinking call per caption, no normalizer, no repair model, no deterministic rewrite, and no fallback.
3. Do not modify original baseline files such as `text_hsg.py`, `score.py`, or BLIP/HPG helpers unless explicitly approved.
4. Inspect and verify an existing script before copying or patching it.
5. Search for an existing implementation before creating a new script.
6. Copy and patch only inside the locked pipeline folder.
7. Keep dataset size, relation count, shard count, candidate count, and GPU count dynamic.
8. Use RTPT progress for output-generating loops and launchers, and record wall-clock time in JSON summaries.
9. Use preview or a deliberately bounded smoke test before any real long-running stage.
10. Preserve historical schemas and baseline scoring behavior.
11. Update this Markdown, the runbook, `pipeline_lock.json`, and `SHA256SUMS.txt` only at a verified checkpoint.
12. Do not regenerate a PDF mirror unless explicitly requested.
13. Use direct terminal-ready Linux commands; do not use Git.
14. After any command that generates logs or artifacts, provide the corresponding PowerShell `scp` command to copy the needed review output to `C:\Users\asser\Downloads\tables\`.

The next implementation priority is a read-only Stage 07 aggregation and deterministic best-pair-selection source audit. First search the existing repositories and historical outputs for reusable logic that groups complete candidate sets by logical relation, compares newly generated Stage 06 P(YES), selects exactly one pair with deterministic tie handling, preserves candidate/crop/mask/relation provenance, rejects incomplete or duplicated groups, and emits the selected mask paths needed by Stage 08. Do not run the full 201-candidate Stage 06 inference and do not create Stage 07 code until the source audit is reviewed and separately approved.

---

# 24. Current completion status

## Completed, locked, and provenance-preserved

```text
Final Stage 00 Text-HSG generator and dynamic launcher
Qwen/Qwen3-32B author-aligned prompt
One LLM call per caption
Thinking, normalizer, repair LLM, deterministic correction, and fallback disabled
Permanent selected-source and smoke-test evidence
Stage 00 metadata repair and checksum synchronization
Stage 00 recovery cleanup with no active dependencies on deleted paths
```

## Integrated, locked, and smoke-tested

```text
Stage 01 relation extraction and byte-preserving merge
Stage 02 seven-component visual preprocessing
Stage 03 candidate-mask generation, validation, semantic guard, dynamic sharding, and safe resume
Stage 04 candidate cleaning, deterministic pair ranking, verifier handoff, dynamic CPU sharding, and safe resume
Stage 05 verifier-crop manifest, image-preserving sharding, historical crop rendering, merge, full pixel/mask validation, and fingerprint resume
Stage 06 exact-relation Qwen verifier, dynamic four-GPU sharding, canonical sanitization, deterministic serialization, fingerprint-safe resume, and mixed YES/NO smoke
Top-level launcher structure for Stages 00–03
One-image / eight-caption Flickr smoke inputs and preserved outputs
```

## Locked checkpoints requiring no further source audit

```text
Stages 00 through 06
```

## Not yet integrated or still missing

```text
Standard manifest builder
Stage 07 verifier aggregation and deterministic best-pair selection
Stage 08 selected-mask application
Stage 09 relation-aware BLIP local-score recomputation wrapper
Stage 10 relation-score injection and final HiFi evaluation wrappers
```

## Execution gates

```text
Full 201-candidate Stage 06 Flickr inference: not executed; requires separate approval
Reference-aware HiFi-Score_ref: deferred until the reference-free pipeline is complete
```

## Next stage

```text
Stage 07 — read-only aggregation and deterministic best-pair-selection source audit
```

---

# Appendix A — Final Stage 00 author-aligned lock

Locked at: `2026-06-22T21:35:11.446264+00:00`

```text
Model: Qwen/Qwen3-32B
Prompt: hifi_paper_style_v1_plus_author_alignment_v1
Pipeline mode: author_additive_v1_single_pass_nonthinking
Thinking: disabled and hard-locked
LLM calls: exactly one per caption
Normalizer LLM: disabled and removed from production execution
Repair LLM: disabled and removed from production execution
Deterministic post-generation correction: none
Fallback HSG generation: disabled
Textual_HSG_new(): unchanged
```

Canonical Stage 00 hashes:

```text
ca3aa3e1791d38a168b8438f31c363061d673fca559ccec165e390a1de202774  scripts/00_text_hsg/generate_text_hsg_qwen.py
de6090b645063504cff5ddf059684d4007581480847e6787614536c44722b78f  scripts/00_text_hsg/run_text_hsg_sharded.py
0e5d87608de51ba5007951717d66573f715c3d20d8d00c774c0b7692c5ebb51f  scripts/00_text_hsg/run_text_hsg_stage.sh
```

Prompt SHA-256:

```text
0c130fd96c35815669c52bb969972d7c10113abe6b03d8eb910aee72a19afd79
```

Final canonical smoke test:

```text
Manifest rows: 8
Success rows: 8
Failure rows: 0
Thinking outputs: 0
Normalizer calls: 0
Repair calls: 0
Wall-clock seconds: 116.285
```

Permanent provenance:

```text
Evidence root:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/stage00_decision_evidence/author_additive_v1_nonthinking_20260622T213314Z

Verified selected source:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/stage00_decision_evidence/author_additive_v1_nonthinking_20260622T213314Z/selected_source/generate_text_hsg_qwen_author_additive_v1.py
SHA256: 0d61ef2d521487a68d46c03a40d745fc251dc684f96ce4b19a207a2fc9383d97

Canonical smoke summary:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/stage00_decision_evidence/author_additive_v1_nonthinking_20260622T213314Z/canonical_smoke/canonical_stage00_smoke_summary.json
SHA256: 5dceab3a3d44622eb6fac149fd295788309724e136c0df946f8bca70f3613684
```

Cleanup checkpoint:

```text
Temporary Stage 00 recovery directories deleted: 21
Deleted bytes: 4,460,517
Active dependencies on deleted paths: 0
Successful final-lock run preserved: yes
Permanent evidence preserved and checksum-verified: yes
Canonical Stage 00 code unchanged: yes
SOURCE_PATHS.tsv unchanged: yes
```

---

# Appendix B — Current locked script inventory checkpoint

Snapshot source: `stage00_docs_snapshot_20260622T230219Z.zip`

```text
Top-level launcher:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/run_pipeline.sh
SHA256: bb9a1230850c0d938ac68d4697d43107d4e299783886be67d40245b9324ed5cf

Stage 01 wrapper:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/01_relation_extraction/run_relation_extraction_stage.sh
SHA256: 106b01d46279f1f2f680f38278e5e38ba04981fdbb7443cf051a16515d87c044

Stage 02 composite launcher:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/run_all_preprocessing.sh
SHA256: bbd6a247d4729dbbfaaf8b669b9ce250f248d9390be34aeef4903eba26aaebd3

Stage 02 shared launcher:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/run_stage.sh
SHA256: fc4cc3da9699f1ab8e39ae9a2798c5a9da884a41b1c841391962ca1c4f5162a1

Stage 02 validator:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/02_preprocessing/validate_preprocessing_outputs.py
SHA256: 68817a73ccc68a5f6a9c3487e548dec0d02fb07a5818d4c0d542fcc48e38f166

Stage 03 wrapper:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/03_candidate_masks/run_candidate_masks_stage.sh
SHA256: 857dd4bf51415ee551ec161e2ffa475eadb251f173d0684e00ff5daa3081d110
```

---

# Appendix B — Final Stage 03 candidate-mask lock

Locked at the 2026-06-23 verified checkpoint.

```text
Status: LOCKED — VERIFIED
First-three Flickr relation smoke: 18/18 passed
Corrected resume test: 18 skipped, 0 regenerated
Relation-output files unchanged: 754
Forbidden target-relation direct masks: 0
Next stage: 04_clean_rank_pairs_independent_audit_and_smoke
```

Canonical Stage 03 hashes:

```text
c5c5c656096184b1e78b284835a0c55e7978cab5061776f300502d80ec2fa1d4  scripts/03_candidate_masks/generate_relation_candidate_masks.py
afa90e593b0ec3217282b9cb0620472b09eaf21bb553901b4d38983000e63054  scripts/03_candidate_masks/prepare_relation_candidate_manifest.py
3fc8aa7e8060aba80f5f95097649957dcee9146257e86abcb794a4732cdbca28  scripts/03_candidate_masks/run_candidate_masks_sharded.py
e2337d29e24ace00b4e354f0896f0602f8e9f366cb9be2f4534799a01c33404f  scripts/03_candidate_masks/run_candidate_masks_stage.sh
4b976fc650325253aad8b0ee912ab948c789915410d1cf21937b6f68d3e28acf  scripts/03_candidate_masks/validate_candidate_mask_outputs.py
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  scripts/03_candidate_masks/relcf_113_clean_real_mask_recovery_pairs.py
```

# Appendix C — Final Stage 04 clean-and-rank lock

Locked at: `2026-06-24`

```text
Status: LOCKED — VERIFIED
Stage: 04_clean_rank_pairs
Stage 03 prerequisite: remains LOCKED — VERIFIED
Next stage at the Stage 04 checkpoint: 05_verifier_crops_independent_audit_and_smoke (subsequently completed and locked)
```

Canonical Stage 04 hashes:

```text
a2fa08ca5070ca6998ffad931f5851970b189a7ce9ce28b67a447e0f4f093f2b  scripts/04_clean_rank_pairs/prepare_clean_rank_manifest.py
a5ddf128ceed0eea326ff7f7e45e04ee6861b798b2bbba9888e0789160c173cf  scripts/04_clean_rank_pairs/run_clean_rank_pair_item.py
ee26ad0c5b86dd42dcda11314ad20f855c3eea4da3076a8190e347bfdc262f77  scripts/04_clean_rank_pairs/run_clean_rank_pairs_sharded.py
f64bb8970a119191dee0e3e5a0532bfa211b779cbe696fdd70923de3bf827427  scripts/04_clean_rank_pairs/validate_clean_rank_pair_outputs.py
a988a67203803ca038c5c1c1cb8fcf1301ff237092f455f69082b43251e9f41c  scripts/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh
5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac  scripts/04_clean_rank_pairs/relcf_113_clean_real_mask_recovery_pairs.py
```

Verification checkpoint:

```text
18/18 relations passed
18/18 relations skipped on resume
0 relations regenerated on resume
1942 relation-output files unchanged byte-for-byte
Stage 03 inputs unchanged
canonical Stage 04 output unchanged
```

<!-- STAGE05_FINAL_LOCK_20260624 -->
# Appendix D — Final Stage 05 verifier-crop lock

Locked at: `2026-06-24`

## Status and current transition

```text
Status: LOCKED — VERIFIED
Stage: 05_verifier_crops
Verified run ID: stage05_full201_smoke_20260624T051535Z
Stage 03 prerequisite: LOCKED — VERIFIED
Stage 04 prerequisite: LOCKED — VERIFIED
Subsequent Stage 06 status: LOCKED — VERIFIED
Current next stage: separately approved full Stage 06 inference, followed by real Stage 07 aggregation
Reference-aware HiFi-Score_ref: deferred until normal reference-free pipeline completion
```

## Canonical Stage 05 scripts and hashes

```text
f9ffc020d5bc1847ee2f2264d19c55b0c51743b8b995f17ee4c273c66117f5b6  scripts/05_verifier_crops/merge_verifier_crop_shards.py
1c0ba5bff38bfeb26d976fce9da6852019fe3ddb90e6668b8ff2cb72ed337f56  scripts/05_verifier_crops/prepare_verifier_crop_manifest.py
d3b93fd8dd64b6cc1e0a21700bda46c86827eb525c670a50b5043f6fca7b9422  scripts/05_verifier_crops/relcf_117_prepare_direct_mask_locked_crops.py
95fb686149989391f48c433a14becf0d048191d06fcb10e8befbc64e6ca34df4  scripts/05_verifier_crops/relcf_51_build_standard_benchmark_outline_crops_v3.py
fdc8ed350bb30a7c0861149529d7f3df59c36ab3ce0b3ce36e5cdbb45e43f1cb  scripts/05_verifier_crops/run_verifier_crop_shard.py
1d0dca41c6d4e65948c250561c794f9fff17e0186c2abdc052bb8a5c56dd1434  scripts/05_verifier_crops/run_verifier_crops_sharded.py
22e571ffe5de928840c66813e46c18f3714abe129129388a3ef98b37117d1701  scripts/05_verifier_crops/run_verifier_crops_stage.sh
651b0d85aee4abbf34e95d112feb395dda64bc9aef70eb909d00adced2c1701e  scripts/05_verifier_crops/validate_verifier_crop_outputs.py
```

## Canonical input and output contract

```text
Input source: all Stage 04 relations/<relation_id>/verifier_input.jsonl rows
Authoritative family source: verified Stage 03 relation manifest
Canonical output: 05_verifier_crops/canonical_verifier_input.jsonl
Canonical input SHA256: e26f28c1a28f719780bb754195389a0afeba702057cd8757cbec3d68fc2dbc5c
Logical verifier rows: 201
Relation families: 116 spatial, 18 semantic, 67 possessive
```

The locked crop contract is a union crop around the subject and object with context padding, white background outside retained context, red subject outline, blue object outline, no filled-mask overlay, and no text banner. The outlined crop is for Qwen verification only; the clean crop remains separate for later BLIP scoring.

Stage 05 dynamically discovers relations and candidates, joins the authoritative relation family, creates deterministic candidate UIDs, preserves complete image groups during sharding, runs the unchanged historical crop renderer in isolated shard roots, merges aliases and equivalence groups, rewrites temporary paths before atomic promotion, validates pixels/masks/metadata/counts, records RTPT and wall-clock time, and resumes only when the fingerprint and complete output validation both match.

## Benchmark-membership checkpoint

```text
Flickr8k-Expert image: 1056338697_4f7d7ce270.jpg
Raw human-judgement rows: 24
Unique evaluated candidate captions: 8
Smoke manifest captions matched: 8/8
Ratings per evaluated caption: 3
Image/candidate propagation bug: not present
Ground-truth captions added as normal candidate rows: no
```

Membership evidence:

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage05_benchmark_membership_pair_smoke_20260624T041324Z/stage05_benchmark_membership_pair_smoke_20260624T041324Z_review.zip
SHA256: 17009d9aebbfafe5c53fe3a789fbc01f5c58453dfd2b5fac8cce0b69471e293f
```

## Full 201-candidate verification checkpoint

```text
Logical verifier rows: 201
Relations: 18
Image groups: 1
Configured shards: 4
Active image-preserving shards: 1
Successful shards: 1
Failed shards: 0
Canonical crops: 201
Logical aliases: 201
Equivalence groups: 201
Crop directories: 201
Render failures: 0
Validation errors: 0
Launcher wall-clock seconds: 162.771342686
Generation wall-clock seconds: 262.719727392
Output files excluding completion state: 1824
Output inventory SHA256: 240f7c5498e79c322fb4b7ad4b098fbd51ec0b88d6a9af8dfb9cf68dea26f5c9
Configuration fingerprint: 9b486205096609d1b9caf6aca1c04840b98cd87b20a7eee1c60ce8c52dbd53f3
```

## Resume and isolation proof

```text
Generated on resume: 0
Skipped on resume: 201
Failed on resume: 0
Historical rendering core rerun: false
Output unchanged: true
Before/after inventory TSV SHA256: 4e394b3993b2d5dbfc6ed6699d615356932360de9af2911e306d2b3df8fd4bcf
Resume wall-clock seconds: 49.527655765
Stage 04 unchanged: true
Installed Stage 05 scripts unchanged: true
Canonical Stage 05 output unchanged: true
Documentation/lock unchanged during smoke: true
Qwen executed during Stage 05: false
```

## Final Stage 05 evidence

```text
Audit directory:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage05_full201_smoke_20260624T051535Z

Review ZIP:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage05_full201_smoke_20260624T051535Z/stage05_full201_smoke_20260624T051535Z_review.zip

Review ZIP SHA256:
35081a9b895d62bcc0b5d42b14e0df2581a343164b5253be21b54e072de5447b
```

Stage 05 is approved for real reference-free execution. Its 201-row canonical verifier manifest is the locked input contract for Stage 06. Stage 06 subsequently passed installation and mixed-control verification without modifying Stage 05.

---
<!-- STAGE06_IMPLEMENTATION_LOCK_20260624 -->
# Appendix E — Final Stage 06 Qwen relation-verifier lock

Locked at: `2026-06-24`

## Status and scope

```text
Status: LOCKED — VERIFIED
Verified run ID: stage06_install_and_mixed_smoke_20260624T203221Z
Model: Qwen/Qwen3-VL-32B-Instruct
Default Pass-1 generation limit: 768 tokens
Default Pass-1 history limit: 768 tokens
GPUs per worker: 4
Default maximum workers: 3
Full Flickr 201-candidate Stage 06 run: NOT EXECUTED — requires separate approval
Next independent target: separately approved full Stage 06 inference, followed by real Stage 07 aggregation
Reference-aware HiFi-Score_ref: deferred until the reference-free pipeline is complete
```

The verified prompt-consistency core was copied into the locked pipeline. Model loading, image processing, Pass-1 generation, Pass-2 prefix construction, YES/NO token IDs, logit-mass computation, softmax probability computation, and binary-decision logic remain AST-identical to the approved source. The installed implementation adds only the approved exact-relation prompt contract, RTPT, high-resolution timing, accurate generation/history metadata, stable-working-directory handling, and configurable 768-token defaults.

## Installed entry point

```text
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/scripts/06_qwen_verifier/run_qwen_verifier_stage.sh
```

## Installed files and locked hashes

```text
213f727f0f4c84b8b6d405ac6c4366abfc3e23930116e90073055a8ffa00bc7b  scripts/06_qwen_verifier/relcf_19_qwen3vl32b_exact_relation_consistency.py
b30cb44c7cef8e300da053230a8b560974f6b2f199622d33525ebea73e6aa61d  scripts/06_qwen_verifier/run_qwen_verifier_sharded.py
d91ae15d0ad373c2ddf7efcc60e8add7ab792a8aeaf542af73453d76a63929b7  scripts/06_qwen_verifier/run_qwen_verifier_stage.sh
568338f6794dfd5026965444420675303045084ee003c242fc48af3529422795  scripts/06_qwen_verifier/validate_qwen_verifier_outputs.py
```

## Locked verifier, sharding, and resume contract

```text
YES tokenizer IDs: [7414, 9454, 9693, 9834, 14004, 14080]
NO tokenizer IDs:  [902, 2152, 2308, 2753, 5664, 8996]
Prompt fingerprint: f32022f390d410d2b149c61b597f844ef09868024da22aa99c8b5e8ad9d975f1
Identity policy: candidate_uid when available; relation_id as dataset-independent fallback
Sharding policy: dynamic eligible-GPU discovery; four GPUs per worker; input order preserved
Resume policy: reuse only when input/core/model/token/prompt/token-ID/candidate-order/shard fingerprints match exactly
Canonical policy: preserve direct verifier evidence and new Stage 06 values; strip inherited scores, decisions, aggregation, calibration, thresholds, groups, instances, and temporary pass1 paths
```

## Six-control installed-wrapper smoke

| Family | Exact relation | Parsed result | Decision | P(YES) | Pass-1 tokens |
|---|---|---|---:|---:|---:|
| Spatial negative | young child → sitting in → float | `LEVEL_0 / CONTRADICTED` | NO | 0.0000044267 | 394/768 |
| Semantic negative | boy → kicks → soccer ball | `LEVEL_0 / CONTRADICTED` | NO | 0.0000053395 | 484/768 |
| Possessive negative | young child → wearing → blue goggles | `LEVEL_0 / CONTRADICTED` | NO | 0.0000054238 | 386/768 |
| Spatial positive | wine glass → on → table | `LEVEL_4 / CONFIRMED` | YES | 0.9999692440 | 398/768 |
| Semantic positive | man → playing with → accordion | `LEVEL_4 / CONFIRMED` | YES | 0.9999328852 | 588/768 |
| Possessive positive | girl → wearing → sunglasses | `LEVEL_4 / CONFIRMED` | YES | 0.9999580383 | 449/768 |

```text
Candidates: 6/6 passed
Decision counts: 3 YES, 3 NO
Family counts: 2 spatial, 2 semantic, 2 possessive
Maximum Pass-1 output length: 588/768 tokens
Generation-limit hits: 0
Pass-1 history truncations: 0
Worker failures: 0
Dynamic GPU groups: 0,1,2,3 | 4,5,6,7 | 8,9,10,11
Launcher wall-clock seconds: 195.203912
Torch runtime: 2.10.0+cu128
Stable worker cwd: /home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1
```

## Canonical outputs and hashes

```text
Input SHA256:
3f411ff45c37c37dd435c498b955a0de84b5c30c743d567162e47ba93049a88a

Run fingerprint:
b6ad985abec9a6dcaa57e451343a1e2f1a730ddc0541b56c638302f22ff696e8

Raw verifier output SHA256:
8256cbe46fc55507d8492e63a443c5c82bca30efdfed80fc853ce962333aacba

Canonical verifier output SHA256:
1d30a6526bcca1d90d3df751d7abd4a2145dea8c68a761c7b716511f1e3f8ea9
```

Canonicalization removed inherited historical probability, decision, aggregation, calibration, threshold, group, instance, union-mask, and temporary `pass1_output_path` fields. Newly generated Stage 06 evidence, exact-relation level/status, probabilities, decision, token IDs, timing, and provenance were preserved.

## Determinism, resume, and safety proofs

```text
Cross-process canonical serialization:
PYTHONHASHSEED=1   -> 1d30a6526bcca1d90d3df751d7abd4a2145dea8c68a761c7b716511f1e3f8ea9
PYTHONHASHSEED=777 -> 1d30a6526bcca1d90d3df751d7abd4a2145dea8c68a761c7b716511f1e3f8ea9
Main canonical output -> same SHA256

Exact-resume proof:
Raw before/after:       8256cbe46fc55507d8492e63a443c5c82bca30efdfed80fc853ce962333aacba
Canonical before/after: 1d30a6526bcca1d90d3df751d7abd4a2145dea8c68a761c7b716511f1e3f8ea9
Resume wall-clock seconds: 3.925684

Altered-input resume:
Rejected before inference because the run fingerprint did not match.
```

Additional safety checks:

```text
Stage 05 canonical verifier input unchanged: yes
OpenImages positive-control source artifacts unchanged: yes
Installed Stage 06 script hashes verified: yes
Production scripts outside Stage 06 unchanged: yes
Stable-working-directory Torch preflight: passed for three concurrent four-GPU groups
Documentation and pipeline lock updated only after all smoke/resume/determinism checks passed: yes
Full 201-candidate run disabled: yes
PDF regeneration performed: no
```

## Final Stage 06 evidence

```text
Audit directory:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage06_install_and_mixed_smoke_20260624T203221Z

Review ZIP:
/home/aali/projects/HIFI/locked_relation_hifi_pipeline_v1/archive_metadata/audits/stage06_install_and_mixed_smoke_20260624T203221Z_review.zip

Review ZIP SHA256:
298f540fdbed7980af1e7d25cabd2754a575979bba9e9ee56f4a4e53a47b4fea
```

## Current boundary and next action

Stage 05 and Stage 06 are locked and verified. The read-only Stage 07 source audit was completed before implementation, and Stage 07 is now installed and locked at wrapper/no-Qwen smoke level. The full 201-candidate Stage 06 Flickr inference remains intentionally unexecuted and requires separate approval. Real Stage 07 production aggregation over the 18 Flickr relation groups has not run.

The next gated operation is the full 201-candidate Stage 06 inference using the locked Stage 05 canonical verifier input. After that output passes the locked Stage 06 validation contract, run the locked Stage 07 wrapper on the real 18 relation groups. Stage 08 selected-mask application remains unstarted and may begin only after the real Stage 07 output is verified. Reference-aware `HiFi-Score_ref` and the relation-aware reference variant remain deferred until the normal reference-free pipeline is complete.

<!-- STAGE07_LOCK_CHECKPOINT_20260624 -->
# Appendix F — Final Stage 07 deterministic relation-selection wrapper lock

Status: **LOCKED — VERIFIED WRAPPER**

Verified installation/no-Qwen smoke run: `stage07_install_and_noqwen_smoke_20260624T221344Z`

Historical source provenance: `/home/aali/projects/HiFi-Score/relcf/final_standard_bench/relcf_83_aggregate_top4_verifier.py` (`5c1579b456aeb2baa38d5ce676ef35e773cab303246d4e8be2cd65426ec6578f`), reused only as the semantic basis for highest-P(YES) selection. The locked implementation replaces its fixed-manifest assumptions, neutral missing fallback, incomplete all-NO provenance, and input-order-dependent ties.

Installed files:

```text
f92c669d9d298db78f9b782fa095d5f96ff4438ef3bb888a69de4d1add3e9614  scripts/07_relation_selection/aggregate_and_select_relation_pairs.py
81c9d1cdf1b18f481f9c7fde29e6b2b87067600a1e53f1b0611c425ada85c998  scripts/07_relation_selection/validate_relation_pair_selection.py
9a6aa2571b32016dea72932f243b78bee42fa6dc9c583f7cd2815d379cefcaf2  scripts/07_relation_selection/run_stage07_selection.sh
```

Locked contract:

- strict one-to-one Stage 05/Stage 06 join by `candidate_uid`;
- grouping by `pipeline_item_id`;
- verifier-positive only for internally consistent `LEVEL_3/LEVEL_4 + CONFIRMED + YES`;
- deterministic selection by higher `yes_probability`, lower `candidate_rank`, lexicographically smaller `pair_key`, then `candidate_uid`;
- all-NO groups emit no replacement and retain the strongest rejected candidate under `evidence_*`;
- Stage 05 logical boolean-mask digests and raw crop-file SHA-256 values are verified before output;
- atomic output promotion, per-relation RTPT, wall-clock summary, deterministic serialization, strict missing/extra/duplicate rejection, and fingerprint-safe exact resume.

No-Qwen smoke evidence:

- candidate rows: `16`; relation groups: `11`;
- relation found: `7`; all-NO: `4`;
- higher-probability, probability/rank tie, rank/pair-key tie, and complete candidate-UID tie paths passed;
- all-NO diagnostic provenance passed;
- missing candidate and duplicate candidate hard failures passed;
- reversed Stage 05/06 input order produced byte-identical output;
- exact resume preserved output bytes; altered-input resume was rejected;
- six existing Stage 06 controls passed through the Stage 07 interface: three selected positives and three all-NO negatives.

Smoke selected-output SHA-256: `bce5c46a4890e2623f67536e813998daca610de5800596ef3c01bf3e887442d6`

### Mask-hash contract correction

The original synthetic smoke encoded mask hashes as raw `.npy` file hashes, while canonical Stage 05 stores logical boolean-mask digests. Before production inference, the Stage 07 aggregator and validator were corrected to reuse the exact Stage 05 mask loader and digest definition. A new no-Qwen deterministic smoke, strict negative tests, exact resume, altered-input rejection, and a complete 402-mask real Stage 05 preflight are required by the correction installer. No Stage 05 file is rewritten.

Full 201-candidate Stage 06 inference: **NOT EXECUTED — separate approval required**

Real 18-relation Stage 07 production aggregation: **NOT EXECUTED — requires the full canonical Stage 06 output**

Stage 08 selected-mask application: **NOT STARTED**
<!-- CHECKPOINT3_STAGE00_06_ORCHESTRATION_PROPOSED_20260626 -->
# Appendix G — Proposed canonical Stage 00–06 orchestration contract

Status: **PROPOSED TREE ONLY — NOT APPLIED TO PRODUCTION**

This appendix records the Checkpoint 3 orchestration design prepared after the isolated Checkpoint 2 components were verified. It does not authorize production modification or real model inference.

## Canonical entry point and supported command line

The only production entry point for the locked Stage 00–06 pipeline remains:

```text
scripts/run_pipeline.sh
```

Required supported arguments:

```text
--datasets <one dataset or comma-separated datasets>
--from-stage 00
--to-stage 06
--mode preview
--mode generator_dry_run
--mode real
--resume
```

The locked full-dataset execution order is:

```text
flickr8k_exp
pascal50s
aro_visual_genome
```

A later dataset may start only after the preceding dataset has completed every requested stage successfully. The runner is fail-fast and never skips a stage merely because a directory exists.

Stage 07 and all later stages are outside this runner and are not invoked.

## Authoritative benchmark inputs

### Flickr8K-Expert

```text
Source:
/home/aali/datasets/hifi/flickr8k_exp/flickr8k.json

Source SHA-256:
faab5edbd9a58151f0ba7e33a9e400187e6e4ea6088fcdee5c56cca53eed72c8

Source records:
1000

Image root:
/home/aali/datasets/hifi/flickr8k_exp/Images

Unique referenced images:
1000

Missing referenced images:
0
```

The manifest adapter preserves every candidate caption, all available ratings, mean rating, reference captions and original source identity.

### Pascal-50S

```text
Source:
/home/aali/datasets/hifi/pascal50s/annotations/pascal50s_official_pairs.json

Source SHA-256:
b38f493b9f29570d1c79ad4e241d92965194684132970821588b7a72539a58f6

Official pairs:
4000

Generated caption members:
8000

Image root:
/home/aali/datasets/hifi/pascal50s/images

Unique referenced images:
1000

Missing referenced images:
0
```

The manifest adapter preserves pair ID, A/B member identity, category, preference label, votes, winner and references.

### ARO Visual Genome Relations

```text
Source:
/home/aali/projects/HIFI/relation_benchmarks/aro_data/visual_genome_relation.json

Source SHA-256:
409465875a8dc4217313865cd75b7e246652ee73b8e98ec5310a72b03ea90b85

Relation pairs:
23937

Generated caption members:
47874

Image root:
/home/aali/projects/HIFI/relation_benchmarks/aro_data/images

Unique referenced images:
5316

Missing referenced images:
0
```

The official relation crop is:

```text
(x, y, x + width, y + height)
```

The negative caption remains first, the positive caption remains second, and relation metadata, object IDs, bbox values and crop provenance remain preserved.

## Stage inputs and outputs

### Stage 00 — canonical text HSG

Input:

```text
CAPTION_MANIFEST
```

Locked execution:

```text
Qwen/Qwen3-32B
thinking disabled
temperature 0
seed 1234
normalizer off
repair off
fallback off
```

Canonical stable output:

```text
TEXT_HSG_JSONL
```

### Stage 01 — relation extraction

Inputs:

```text
CAPTION_MANIFEST
TEXT_HSG_JSONL
```

Outputs:

```text
RELATION_OUTPUT_DIR/merged/<dataset>_relations.jsonl
relation extraction run configuration and merge summaries
```

The extracted relation and relation-family classification semantics remain unchanged.

### Stage 02 — preprocessing

Input:

```text
IMG_MANIFEST
CAPTION_MANIFEST
TEXT_HSG_JSONL
```

Outputs remain isolated by dataset:

```text
SAM
OneFormer
Saliency
img_feats
depth_maps
GLIP
GLIP_with_SAM
```

The paper-aligned assets remain:

```text
SAM ViT-H
OneFormer DiNAT-L
PFAN saliency
BLIP-2 pretrain global feature model
Intel DPT-large
GLIP Swin-L
```

### Stage 03 — independent role candidates

Inputs:

```text
Stage 01 merged relations
Stage 02 preprocessing artifacts
```

Outputs:

```text
relation_candidate_manifest.jsonl
per-relation independent subject candidates
per-relation independent object candidates
validation and stage summaries
```

The independent subject-candidate × independent object-candidate methodology remains unchanged.

### Stage 04 — clean, rank and lock Top-20

Input:

```text
CANDIDATE_MASK_OUTPUT_DIR
```

Locked ranking:

```text
normalized edge gap ascending
normalized center distance ascending
normalized depth difference ascending
entity-pair confidence descending
pair_key ascending
```

Production Top-K is hard-locked to 20.

Outputs:

```text
clean_rank_manifest.jsonl
per-relation verifier_input.jsonl
clean-rank validation summary
stage04_summary.json
```

Shortage cases remain explicit when fewer than 20 valid pairs exist.

### Stage 05 — verifier crops

Inputs:

```text
Stage 04 output root
Stage 03 relation-candidate manifest
```

Canonical output:

```text
STAGE05_OUTPUT_ROOT/canonical_verifier_input.jsonl
```

Rendering remains:

```text
red = subject outside-only
blue = object outside-only
```

The canonical Stage 05 schema remains unchanged.

### Stage 06 — strict Qwen relation verifier

Input:

```text
STAGE05_OUTPUT_ROOT/canonical_verifier_input.jsonl
```

Locked model:

```text
Qwen/Qwen3-VL-32B-Instruct
```

Locked decision:

```python
decision = "YES" if p_yes > p_no else "NO"
```

Ties are `NO`. Invalid verifier output is a technical failure.

Outputs:

```text
raw_verifier_output.jsonl
canonical_qwen_verifier_output.jsonl
validation_summary.json
stage06_summary.json
```

The Stage 06 fingerprint binds:

```text
input hash and input order
crop and candidate identities
verifier-core hash
launcher hash
validator hash
model
token limits
strict-rule version
```

Outputs created with the historical `p_yes >= p_no` rule are incompatible with resume. The Stage 06 rule update does not invalidate Stage 00–05 outputs.

## Resume and safety

Real mode without `--resume` rejects existing non-empty stage roots. `--resume` does not skip based on directory existence; each stage wrapper must validate its own fingerprint and output contract.

Dataset writable roots are isolated. Shared dataset output, log, summary, work, shard or resume roots are rejected by the configuration validator.

Every run writes parent, dataset and stage run IDs, command lines, script/config hashes, logs, elapsed time, failure information and JSON summaries.

## RTPT coverage boundary

Required reporting levels are:

```text
per-item progress inside generation loops
per-shard progress in launchers
per-stage/component progress
per-dataset progress
elapsed time
estimated remaining time
```

The verified call graph shows that all seven Stage 02 component delegates use the shared `scripts/02_preprocessing/run_stage.sh`, which provides launcher-level progress, elapsed time and remaining-time reporting. Their generation workers provide item-level progress.

The top-level runner provides dataset-level and stage-level progress and an estimated remaining time derived from completed-stage elapsed time. No model inputs, outputs, ordering or generation semantics are changed merely to add progress reporting.

## Top-20 manual recall gate

The recall-review tools are read-only and external to Stage 04–06 fingerprints.

The mandatory manual acceptance gate applies only to a bounded smoke-review relation subset. For that subset, report:

```text
correct at rank 1
correct within Top-5
correct within Top-20
absent from Top-20
```

Acceptance requires:

```text
all selected smoke relations annotated
zero absent_from_top20 cases
```

Full production datasets may generate larger review manifests, but the pipeline is not blocked on manually annotating every full-dataset relation.

## Future HSG-to-relation sidecar boundary

```text
Stage 00 remains the canonical HSG.
Stage 01 remains the canonical extracted relation source.
The future HSG-to-relation mapping sidecar joins through unchanged
relation_id and/or pipeline_item_id.
Stage 05 and Stage 06 schemas are not extended merely for future
BLIP mapping.
```

The sidecar is documented only and is not implemented in this Checkpoint 3 phase.

## Current safety state

```text
Production patch applied: no
Real Qwen inference: not run
Real SAM inference: not run
Real OneFormer inference: not run
Real GLIP inference: not run
Real PFAN inference: not run
Real depth inference: not run
Real BLIP inference: not run
Stage 07 or later invoked: no
```

The next gate is a combined Checkpoint 3 review bundle containing the exact `base_tree` to `proposed_tree` diff and all requested preview, generator-dry-run, resume, isolation, fail-fast, configuration and RTPT evidence.

## Checkpoint 3 corrected benchmark and execution contracts

### Flickr8k-Expert reproducibility inventory

The paper describes 5,644 Flickr8k-Expert image-caption pairs. The released original HiFi matching-result file contains 5,664 ordered rows. The production adapter therefore distinguishes three counts instead of conflating them:

- paper-described dataset size: 5,644;
- exact live-loader candidates before inventory filtering: 5,822;
- released original-result / production reproducibility inventory: 5,664.

Ratings and references come from the locked live annotation JSON. Candidate membership and order come from the immutable released original HiFi result inventory. No arbitrary 5,644-row subset is synthesized.

### ARO Visual Genome crop units

ARO contains 23,937 relation-pair preprocessing units and 47,874 caption-member rows, while only 5,316 unique full-source images are referenced. Each pair retains its own official crop. Crop coordinates are exactly `(x, y, x+w, y+h)` and are passed directly to `PIL.Image.crop` without clamping. This preserves native zero padding for the 1,097 boxes that extend partially outside their source image. Each crop inventory records source image SHA-256, annotation index, pair ID, original and effective coordinates, dimensions, and crop SHA-256.

### Stage 00 grouped Qwen3-32B execution

The model and generation contract remains unchanged: `Qwen/Qwen3-32B`, bfloat16, `device_map=auto`, thinking disabled, temperature 0, seed 1234, normalizer/repair/fallback disabled, and the locked prompt/parser/schema.

Production scheduling uses four non-overlapping physical GPUs per worker, at most four simultaneous workers, and automatic deterministic groups. With 16 eligible GPUs the resolved groups are `[0,1,2,3]`, `[4,5,6,7]`, `[8,9,10,11]`, and `[12,13,14,15]`. Logical shard identity remains independent of worker count. Busy, low-memory, incomplete, overlapping, or disallowed groups are rejected. The Stage 00 fingerprint binds the grouping contract, resolved groups, worker limit, model name, dtype, device-map policy, prompt hash, generation settings, and generator/sharder hashes. Historical one-GPU launcher fingerprints are incompatible.

### Dependency-aware clean-root generator dry-run

A top-level `generator_dry_run` first validates each real benchmark source without writing production manifests, then creates minimal synthetic contract fixtures only under the parent dry-run work directory. Fixtures are explicitly marked synthetic, non-model-generated, and resume-incompatible. They exist solely to visit and validate all selected Stage 00–06 wrappers and producer/consumer command contracts from empty isolated roots. During isolated `proposed_tree` review, the runner also creates an ephemeral effective source overlay under the same parent run directory: the unchanged production `scripts/` tree is copied read-only into the test area and every proposed script is overlaid on top, so modified wrappers can resolve unchanged helper files without editing production. The overlay is inventoried, marked ephemeral and resume-incompatible, and removed by the same explicit cleanup command. The parent summary inventories every temporary fixture and source-overlay file. Neither fixtures nor the source overlay enter production dataset roots or production resume validation. The minimal fixture keeps the locked Stage 00 orchestration at 16 logical shards, but explicitly reduces the independent Stage 01 synthetic relation-extraction contract to one logical shard, one explicit dry-run GPU group, and one worker because the fixture contains one active caption row. This stage-specific dry-run override is recorded in the fixture inventory and never changes production Stage 01 shard settings. After all selected wrappers finish, the runner rescans both the fixture tree and effective source overlay, records every regular file and symlink with final hashes/targets, and only then exposes the cleanup command.

### Future HSG-to-relation sidecar boundary

Stage 00 remains the canonical textual HSG and Stage 01 remains the canonical extracted-relation source. Any later mapping is a deterministic sidecar joined through the unchanged `relation_id` and/or `pipeline_item_id`; Stage 05 and Stage 06 schemas are not extended merely to anticipate that future work.
