# Locked benchmark manifest adapters

This directory prepares the three benchmark inputs used by the locked relation-aware HiFi Stage 00–06 runner.

## Common output contract

The caption JSONL contains one benchmark member per row and always includes:

- `source_key`
- `caption`
- `image_path`
- `dataset`

The image JSONL contains one preprocessing image unit per row and always includes:

- `source_key`
- `image_path`
- `dataset`

No caption-dependent row is removed merely because another row has the same caption text.

## Dataset rules

### Flickr8k-Expert

Each distinct candidate caption within an image record becomes one manifest row. All individual human ratings, their count, their mean, the original image key, and the ground-truth references are retained.

### Pascal-50S

Every official pair produces exactly two rows in official A/B order. Category, label, winner, votes, vote counts, references, pair identity and correct-member identity are retained.

### ARO Visual Genome

Every official relation item produces exactly two rows: false/negative first and true/positive second. The correct member index is `1`. The preprocessing image is the official relation crop computed as:

`(bbox_x, bbox_y, bbox_x + bbox_w, bbox_y + bbox_h)`

## Modes

`run_benchmark_manifest_stage.sh CONFIG.env` supports:

- `PIPELINE_MODE=preview`
- `PIPELINE_MODE=generator_dry_run`
- `PIPELINE_MODE=real`

A real invocation with existing validated outputs and `PIPELINE_FORCE=0` performs validated reuse rather than rebuilding.

## Corrected locked benchmark contracts

### Flickr8k-Expert

The live annotation source contains 5,822 valid candidate groups after applying
the original loader sequence (special-image exclusion, NaN-rating exclusion,
consecutive groups of three, and candidate/reference identity checks).

The released original HiFi matching result contains 5,664 rows. It is the
immutable ordered evaluation inventory used by this adapter:

```text
$ORIGINAL_HIFI_ROOT/matching_results/
flickr8k_exp_modeltype-vg_dense_embsize-256_globimgfeat-True_splitcand-False_part0.json
```

The adapter reads ratings and references from the live annotation JSON, maps
rows by the unique `(image basename, normalized candidate)` identity, and
retains the 5,664 rows in original-result order. The paper text reports 5,644;
the released result differs by 20 rows and the discrepancy is documented rather
than hidden.

### ARO Visual Genome Relations

Each of the 23,937 relation pairs is one preprocessing crop unit. The image
manifest therefore contains 23,937 rows, not 5,316. The latter is only the
number of unique full-source images.

The crop operation is exactly:

```text
(bbox_x, bbox_y, bbox_x + bbox_w, bbox_y + bbox_h)
```

It uses PIL's native out-of-bounds crop behavior and never clamps coordinates.
Each image row records source-image SHA-256, original bbox, effective crop
coordinates, crop dimensions, crop SHA-256, source annotation index and pair ID.

### Stage 06 decision version

The canonical identifier is `strict_yes_gt_no_v1` everywhere. The decision
remains `YES` only when `p_yes > p_no`; ties remain `NO`.
