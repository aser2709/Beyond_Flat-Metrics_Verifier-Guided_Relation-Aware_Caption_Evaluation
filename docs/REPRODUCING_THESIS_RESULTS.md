# Reproducing the thesis results

Reproduction is divided into three levels so that source validation is not
confused with a full multi-model rerun.

## Level 0: validate the released source snapshot

```bash
python tools/validate_repository.py
```

This level requires no datasets, weights, GPUs, or model imports.

## Level 1: recompute locked scores from preserved intermediate inputs

The final Stage 08R12F-V2 rule is:

```text
S = B + max(0, A - B)
    + 0.20 * C_yes * residual_scale
    - 0.10 * C_no  * residual_scale
```

Use:

```bash
DATASET=<dataset-name> \
BASE_JSON=/path/to/raw_no_relation.json \
AUG_JSON=/path/to/raw_with_relation_insertion.json \
REL_MAP=/path/to/relation_augment_map.jsonl \
QWEN_FULL_JSONL=/path/to/full_raw_qwen_output.jsonl \
EVAL_MODE=<flickr_tau|pair_adjacent|none> \
bash src/relation_scoring/stage08r12f_locked_b020_g010_universal_rawonly.sh
```

The raw-only lock uses ITC, ITM, and ITC+ITM and excludes `fid_geom` and
`fid_depth` from the frozen comparison.

Dataset-specific evaluation is implemented in `src/evaluation/`. The committed
files under `results/` are the locked summaries, not the complete row-level
intermediate inputs.

## Level 2: rerun the complete relation-aware pipeline

The full sequence is:

```text
manifest
→ Stage 00 textual HSG generation
→ Stage 01 relation extraction
→ Stage 02 visual preprocessing
→ Stage 03 candidate masks
→ Stage 04 cleaning/ranking
→ Stage 05 verifier crops
→ Stage 06 Qwen3-VL verification
→ Stage 07 relation selection
→ Stage 08R12 scoring/evaluation
```

Start with:

```bash
cp configs/paths.example.env configs/paths.local.env
source configs/paths.local.env
bash src/pipeline/run_pipeline.sh --help
```

A full rerun additionally requires the external datasets, checkpoints,
repositories, container images, and compute resources described in
`docs/INSTALLATION.md`, `docs/PATH_CONFIGURATION.md`, and
`docs/DATASET_PATHS.md`.

## Dataset reporting contracts

- Flickr8k-Expert: Kendall's tau-c in the thesis reporting pipeline.
- Pascal-50S: strict pairwise accuracy, with ties counted as incorrect.
- SugarCrepe `replace_rel`: filtered relation-only pairs and rank-biserial
  correlation, with supporting accuracy/concordance reporting.
- VRD and PSG-small: relation-pair evaluation on the locked `n=500` subsets.

Do not substitute a different dataset membership or tie rule while presenting
the result as a reproduction of the locked thesis tables.
