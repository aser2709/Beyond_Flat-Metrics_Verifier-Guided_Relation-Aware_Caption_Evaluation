# Beyond Flat Metrics: Verifier-Guided Relation-Aware Caption Evaluation

Complete source snapshot accompanying the master's thesis **“Beyond Flat Metrics: Verifier-Guided Relation-Aware Caption Evaluation.”**

This public repository contains the source needed to inspect and reconstruct the thesis pipeline, including the modified HiFi runtime, the focused LAVIS/VG-dense integration, and the relation-aware evaluation stages. The thesis author obtained permission from the relevant HiFi-Score rights holder to include the modified HiFi-Score source in this public thesis repository. LAVIS-derived files remain under the upstream BSD 3-Clause License.

The repository intentionally excludes datasets, model weights, generated masks, crops, image features, raw model outputs, logs, and large result artifacts.

## Repository setup

```bash
git clone https://github.com/aser2709/Beyond_Flat-Metrics_Verifier-Guided_Relation-Aware_Caption_Evaluation.git
cd Beyond_Flat-Metrics_Verifier-Guided_Relation-Aware_Caption_Evaluation
cp configs/paths.example.env configs/paths.local.env
$EDITOR configs/paths.local.env
source configs/paths.local.env
```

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

The top-level runner covers Stages 00–06. Stage 07 and Stage 08 are launched separately as documented in `docs/PIPELINE_STAGE_RUNBOOK.md` and `docs/REPRODUCING_THESIS_RESULTS.md`.

## Source map

| Step | Main source location | Purpose |
|---|---|---|
| Dataset manifests | `src/pipeline/dataset_manifests/` | Build and validate caption/image manifests |
| Stage 00 | `src/pipeline/00_text_hsg/` | Generate textual hierarchical parsing graphs |
| Stage 01 | `src/pipeline/01_relation_extraction/` | Extract relations, shard inference, and merge outputs |
| Stage 02 | `src/pipeline/02_preprocessing/` | SAM, OneFormer, GLIP, saliency, depth, and BLIP features |
| Stage 03 | `src/pipeline/03_candidate_masks/` | Build subject-object candidate masks |
| Stage 04 | `src/pipeline/04_clean_rank_pairs/` | Clean candidates and rank top pairs |
| Stage 05 | `src/pipeline/05_verifier_crops/` | Build and merge verifier crops |
| Stage 06 | `src/pipeline/06_qwen_verifier/` | Qwen3-VL verification and canonical validation |
| Stage 07 | `src/pipeline/07_relation_selection/` | Aggregate verifier evidence and select relation pairs |
| Stage 08 | `src/evaluation/`, `src/relation_scoring/` | Build relation maps, append scores, and evaluate |
| HiFi runtime | `src/hifi_runtime/` | Frozen HiFi runtime files used by the experiments |
| LAVIS patch | `third_party/lavis_patch/` | VG-dense BLIP-2 registration and scoring changes |

## Locked models and checkpoints

Model weights are not stored in Git. Obtain them separately and configure their paths through `configs/paths.local.env` and the dataset-specific configuration files.

| Component | Locked model/configuration |
|---|---|
| Text HSG | `Qwen/Qwen3-32B`, thinking disabled |
| Relation extraction | `Qwen/Qwen3-8B` |
| Relation verifier | `Qwen/Qwen3-VL-32B-Instruct` |
| SAM | ViT-H, `sam_vit_h_4b8939.pth` |
| OneFormer | DiNAT-L COCO |
| GLIP | Swin-L |
| Saliency | PFAN |
| Depth | `Intel/dpt-large` |
| BLIP-2 | LAVIS `blip2`, model type `vg_dense` |
| Selected BLIP-2 checkpoint | `checkpoint_4.pth` |
| Checkpoint-4 SHA-256 | `415ed4bd52938eeddee3fa118ad21015ca1c0a8c22d06dc941656b6df6e70300` |

## Locked stage behavior

- Stage 00: `Qwen/Qwen3-32B`, `bfloat16`, thinking disabled, four GPUs per worker.
- Stage 04: retain and rank up to 20 candidate pairs.
- Stage 05: construct at most 10 usable verifier crops per relation; minimum crop side 96 px.
- Stage 06: `Qwen/Qwen3-VL-32B-Instruct`; stop after five YES decisions; strict subject/object identity gate; full-image fallback.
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
- Compared raw metrics: `raw_itc`, `raw_itm`, and `raw_itc_itm`.
- Excluded auxiliary keys: `fid_geom` and `fid_depth`.

Formula identity: **Stage 08R12F-V2 — `BOTH_STRONG_B020_G010`**.

## Dataset configuration

Copy and edit one of:

```text
configs/datasets/flickr8k_exp.env.example
configs/datasets/pascal50s.env.example
configs/datasets/aro_visual_genome.env.example
```

The completed local files must be named without `.example`. The thesis also evaluates SugarCrepe `replace_rel`, VRD, and PSG-small; dataset content is not committed here.

## Run and validate

Validate the configured paths:

```bash
python src/pipeline/validate_pipeline_config.py \
  --config configs/datasets/flickr8k_exp.env \
  --phase preflight \
  --mode real
```

Preview Stages 00–06 without model execution:

```bash
bash src/pipeline/run_pipeline.sh \
  --datasets flickr8k_exp \
  --from-stage 00 \
  --to-stage 06 \
  --mode preview
```

Run model-free repository validation:

```bash
python tools/validate_repository.py
```

The validator checks that the complete source set is present, Python and shell files parse, prohibited generated artifacts are absent, and the frozen checkpoint and formula markers remain documented.

## Generated data policy

Not committed:

- datasets, images, and annotation packages;
- checkpoints or model caches;
- HSG outputs, masks, detections, saliency/depth maps, and BLIP features;
- ranked-pair JSON, verifier crops, and Qwen outputs;
- raw or merged HiFi score JSON;
- logs, shards, experiments, and large table exports.

Only source, configuration templates, licensing notices, compact locked summaries, and reproduction documentation belong in this repository.

## Licensing

This is a mixed-origin repository:

- thesis-authored source is available under the repository's BSD 3-Clause license where applicable;
- modified HiFi-Score source is included with permission obtained from the relevant rights holder for this public thesis repository;
- files under `third_party/lavis_patch/` remain subject to Salesforce's BSD 3-Clause License;
- other dependencies remain subject to their own licenses and terms.

Read `LICENSE.md`, `LICENSE_STATUS.md`, `THIRD_PARTY_NOTICE.md`, and `third_party/lavis_patch/LICENSE.txt` before redistribution or reuse.

## Citation

GitHub's **Cite this repository** panel is generated from `CITATION.cff`.

```bibtex
@software{ali2026relationawarecode,
  author = {Aser Ashraf Mohamed Ali Ali},
  title = {Beyond Flat Metrics: Verifier-Guided Relation-Aware Caption Evaluation},
  year = {2026},
  version = {1.0.0},
  url = {https://github.com/aser2709/Beyond_Flat-Metrics_Verifier-Guided_Relation-Aware_Caption_Evaluation}
}
```
