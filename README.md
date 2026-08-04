# Relation-Aware HiFi-Score — Private Thesis Evaluation Snapshot

Complete source snapshot accompanying the master’s thesis **“Revisiting Scene
Graph Evaluation: Beyond Flat Metrics.”** This repository is private and is
provided only to the supervisor and examiners for thesis evaluation.

It contains the source necessary to inspect and reconstruct the thesis pipeline,
including the modified HiFi runtime snapshot, the focused modified LAVIS/VG-dense
files and the relation-aware stages. It intentionally excludes datasets, model
weights, generated masks/crops/features, raw model outputs, score JSON and result
exports.

See `EVALUATION_ONLY_NOTICE.md` before sharing or changing repository visibility.

## Pipeline

```text
Dataset files and captions
  -> benchmark manifest
  -> Stage 00: textual HSG generation
  -> Stage 01: caption-level relation extraction
  -> Stage 02: SAM / OneFormer / GLIP / PFAN / DPT / BLIP-2 preprocessing
  -> Stage 03: subject-object candidate masks
  -> Stage 04: candidate cleaning and ranking
  -> Stage 05: top-10 relation-verifier crops
  -> Stage 06: Qwen3-VL relation verification
  -> Stage 07: candidate aggregation and relation selection
  -> Stage 08: relation-map construction and BLIP relation scoring
  -> frozen Stage 08R12F-V2 formula
  -> benchmark-specific evaluation and tables
```

The top-level runner covers Stages 00–06. Stage 07 and Stage 08 are launched
separately as documented below.

## Complete source included

| Step | Main source location | Purpose |
|---|---|---|
| Dataset manifests | `src/pipeline/dataset_manifests/` | Build and validate caption/image manifests |
| Stage 00 | `src/pipeline/00_text_hsg/` | Generate textual hierarchical parsing graphs |
| Stage 01 | `src/pipeline/01_relation_extraction/` | Extract relations, shard inference and merge outputs |
| Stage 02 | `src/pipeline/02_preprocessing/` | SAM, OneFormer, GLIP, saliency, depth and BLIP features |
| Stage 03 | `src/pipeline/03_candidate_masks/` | Build subject-object candidate masks |
| Stage 04 | `src/pipeline/04_clean_rank_pairs/` | Clean candidates and rank top pairs |
| Stage 05 | `src/pipeline/05_verifier_crops/` | Build and merge verifier crops |
| Stage 06 | `src/pipeline/06_qwen_verifier/` | Qwen3-VL verification and canonical validation |
| Stage 07 | `src/pipeline/07_relation_selection/` | Aggregate verifier evidence and select relation pairs |
| Stage 08 | `src/evaluation/`, `src/relation_scoring/` | Build relation maps, append scores and evaluate |
| HiFi runtime | `src/hifi_runtime/` | Frozen HiFi runtime files used by the experiments |
| LAVIS patch | `third_party/lavis_patch/` | VG-dense BLIP-2 registration and training/scoring changes |

Previously withheld public-release files are present here because this repository
is private and evaluator-only, including:

- the Stage 01 caption relation extractor and sharded launcher;
- the raw GLIP and GLIP+SAM generators;
- Stage 03 candidate-mask core;
- Stage 04 clean/rank core;
- Stage 05 crop builder and renderer;
- Stage 06 verifier core and shard launcher;
- modified HiFi runtime files;
- the focused modified LAVIS source used by VG-dense BLIP-2.

## Models and checkpoints

Model weights are not stored in Git. Obtain them separately and configure paths
through `configs/paths.local.env` and the dataset-specific configuration.

| Component | Locked model/configuration |
|---|---|
| Text HSG | `Qwen/Qwen3-32B`, thinking disabled |
| Relation extraction | `Qwen/Qwen3-8B` |
| Relation verifier | `Qwen/Qwen3-VL-32B-Instruct` |
| SAM | ViT-H, `sam_vit_h_4b8939.pth` |
| OneFormer | DiNAT-L COCO, `oneformer_dinat_large_bs16_100ep.yaml` |
| OneFormer weights | `150_16_dinat_l_oneformer_coco_100ep.pth` |
| GLIP | Swin-L, `glip_Swin_L.yaml`, `glip_large_model.pth` |
| Saliency | PFAN, `best-model_epoch-204_mae-0.0505_loss-0.1370.pth` |
| Depth | `Intel/dpt-large` |
| BLIP-2 | LAVIS `blip2`, model type `vg_dense` |
| Selected BLIP-2 checkpoint | `checkpoint_4.pth` |
| Checkpoint-4 SHA-256 | `415ed4bd52938eeddee3fa118ad21015ca1c0a8c22d06dc941656b6df6e70300` |

Historical Docker locks recorded by the scripts:

| Use | Image | Recorded ID where available |
|---|---|---|
| Stage 00/01 text models | `hifi-relcf:vlm-v3` | `sha256:5d365e4e2b2403f5f3ce4b96bfa8f77a77ccbda17cb9ecbc706e62ac9c6e1d23` |
| Stage 06 verifier | `hifi-relcf:qwen3vl-v3` | `sha256:117e640aae0f6bd0dc1e5b521254ca16575fc77e8b2865d25d74b53d4ba94999` |
| SAM | `sam-base-repo:latest` | not frozen here |
| OneFormer | `oneformer-base-repo-fixed-with-assets:latest` | not frozen here |
| HiFi/PFAN/DPT/BLIP | `hifi:base` | see `environment/` |
| GLIP | `hifi:glip-paper` | not frozen here |

## Locked stage behavior

- Stage 00: `Qwen/Qwen3-32B`, `bfloat16`, no thinking, four GPUs per worker.
- Stage 04: retain/rank top 20 candidate pairs.
- Stage 05: render at most 10 candidates per relation; minimum crop side 96 px.
- Stage 06: `Qwen/Qwen3-VL-32B-Instruct`; stop after five YES decisions;
  strict subject/object identity gate; full-image fallback.
- Stage 07: choose the highest valid `P(YES)` candidate under the locked rules.

## Frozen scoring rule

For each raw metric:

```text
S = B + max(0, A - B)
    + 0.20 * C_yes * residual_scale
    - 0.10 * C_no  * residual_scale
```

- `B`: raw score without relation insertion.
- `A`: raw relation-inserted score.
- `C_yes`: accepted verifier evidence.
- `C_no`: rejected verifier evidence.
- compared raw metrics: `raw_itc`, `raw_itm`, `raw_itc_itm`.
- excluded auxiliary keys: `fid_geom`, `fid_depth`.

Formula identity: **Stage 08R12F-V2 — `BOTH_STRONG_B020_G010`**.

## Repository setup

```bash
git clone <private-repository-url>
cd relation-aware-hifi-score-thesis-evaluation
cp configs/paths.example.env configs/paths.local.env
$EDITOR configs/paths.local.env
source configs/paths.local.env
```

Verify checkpoint 4:

```bash
echo "415ed4bd52938eeddee3fa118ad21015ca1c0a8c22d06dc941656b6df6e70300  $BLIP2_VG_DENSE_CHECKPOINT" \
  | sha256sum --check -
```

The recorded environment evidence is under `environment/`. External datasets,
checkpoints and container images must be installed separately.

## Dataset configuration

Copy and edit one of:

```text
configs/datasets/flickr8k_exp.env.example
configs/datasets/pascal50s.env.example
configs/datasets/aro_visual_genome.env.example
```

The completed local files must be named without `.example`. They contain the
paths and source SHA required by `validate_pipeline_config.py`.

The thesis also evaluates SugarCrepe `replace_rel`, VRD and PSG-small. Their
final Stage 08 inputs are prepared separately from the Stage 00–06 top-level
runner; no dataset content is committed here.

## Validate configuration

```bash
python src/pipeline/validate_pipeline_config.py \
  --config configs/datasets/flickr8k_exp.env \
  --phase preflight \
  --mode real
```

Use the corresponding config for Pascal-50S or ARO Visual Genome.

## Run Stages 00–06

Preview commands without model execution:

```bash
bash src/pipeline/run_pipeline.sh \
  --datasets flickr8k_exp \
  --from-stage 00 \
  --to-stage 06 \
  --mode preview
```

Run the complete configured sequence:

```bash
bash src/pipeline/run_pipeline.sh \
  --datasets flickr8k_exp,pascal50s,aro_visual_genome \
  --from-stage 00 \
  --to-stage 06 \
  --mode real \
  --resume
```

Each stage can also be run directly:

```text
00  src/pipeline/00_text_hsg/run_text_hsg_stage.sh CONFIG.env
01  src/pipeline/01_relation_extraction/run_relation_extraction_stage.sh CONFIG.env
02  src/pipeline/02_preprocessing/run_all_preprocessing.sh CONFIG.env
03  src/pipeline/03_candidate_masks/run_candidate_masks_stage.sh CONFIG.env
04  src/pipeline/04_clean_rank_pairs/run_clean_rank_pairs_stage.sh CONFIG.env
05  src/pipeline/05_verifier_crops/run_verifier_crops_stage.sh CONFIG.env
06  src/pipeline/06_qwen_verifier/run_qwen_verifier_stage.sh CONFIG.env
```

## Run Stage 07

```bash
bash src/pipeline/07_relation_selection/run_stage07_selection.sh \
  --stage05-jsonl /path/to/stage05/canonical_verifier_input.jsonl \
  --stage06-jsonl /path/to/stage06/canonical_qwen_output.jsonl \
  --output-root /path/to/stage07 \
  --resume
```

Primary output:

```text
/path/to/stage07/selected_relation_pairs.jsonl
```

## Run Stage 08

1. Build the relation and relation-row maps:

```bash
python src/evaluation/stage08r12h_build_relation_maps.py \
  --dataset DATASET \
  --base-json /path/to/raw_no_relation.json \
  --selected-jsonl /path/to/stage07/selected_relation_pairs.jsonl \
  --canonical-jsonl /path/to/stage06/canonical_qwen_output.jsonl \
  --manifest-jsonl /path/to/benchmark_manifest.jsonl \
  --output-dir /path/to/stage08/maps
```

2. Append relation crop/phrase BLIP scores:

```bash
python src/evaluation/stage08r12h_append_relation_scores.py \
  --base-json /path/to/raw_no_relation.json \
  --relation-map /path/to/stage08/maps/relation_augment_map.jsonl \
  --output-json /path/to/stage08/relation_inserted.json \
  --audit-json /path/to/stage08/append_audit.json \
  --model-type vg_dense
```

3. Apply the frozen formula and evaluate:

```bash
python src/evaluation/stage08r12h_score_and_evaluate.py \
  --dataset DATASET \
  --eval-mode pascal \
  --base-json /path/to/raw_no_relation.json \
  --aug-json /path/to/stage08/relation_inserted.json \
  --relation-map /path/to/stage08/maps/relation_augment_map.jsonl \
  --relation-row-map /path/to/stage08/maps/relation_row_map.jsonl \
  --canonical-qwen-jsonl /path/to/stage06/canonical_qwen_output.jsonl \
  --output-dir /path/to/stage08/evaluation
```

Use `--eval-mode sugarcrepe` for the SugarCrepe evaluation input contract.

## Model-free source validation

```bash
python scripts/validate_evaluator_repo.py
```

The validator checks that the complete source set is present, Python and shell
files parse, no checkpoints/datasets/generated artifacts are committed, and the
frozen checkpoint/formula markers remain documented.

## Generated data policy

Not committed:

- datasets, images and annotation packages;
- checkpoints or model caches;
- HSG outputs, masks, detections, saliency/depth maps and BLIP features;
- ranked-pair JSON, verifier crops and Qwen outputs;
- raw or merged HiFi score JSON;
- logs, shards, experiments and table exports.

Only source, configuration templates and reproduction documentation belong in
this repository. Any compact final score input or result table will be reviewed
before a later commit.
