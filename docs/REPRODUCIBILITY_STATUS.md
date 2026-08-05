# Reproducibility status

This document describes the current public-release status of the source accompanying the master's thesis **“Beyond Flat Metrics: Verifier-Guided Relation-Aware Caption Evaluation.”**

## Validated source snapshot

- All included Python source passes syntax compilation.
- All included shell scripts pass `bash -n`.
- The embedded Stage 02 Python launcher compiles.
- Active source and configuration contain no `/home/aali`, `/home/lm1`, or Windows drive defaults.
- No model weights, datasets, images, arrays, virtual environments, compiled Python files, shell history, or console logs are included.
- The credential-pattern scan is empty.
- Locked result JSON files parse successfully.
- The Stage 08R12F-V2 formula name and coefficients are checked by CI.
- A model-free formula unit test is included.

## Public-release licensing status

- Thesis-authored source is distributed under the repository license where applicable.
- Modified HiFi-Score source is included with permission obtained from the relevant rights holder for this public thesis repository.
- The focused modified LAVIS snapshot remains subject to its upstream BSD 3-Clause License and notices.
- Other dependencies, datasets, and model weights remain subject to their respective licenses and terms.

See `LICENSE.md`, `LICENSE_STATUS.md`, and `THIRD_PARTY_NOTICE.md` for the precise licensing boundary.

## Preserved but not redistributed

- dataset images and restricted annotations;
- dataset-membership rows where redistribution permission is unclear;
- BLIP-2, SAM, GLIP, OneFormer, Qwen, and other model weights;
- generated masks, crops, feature arrays, verifier queues, and row-level score files.

## Remaining reproducibility limitations

The public repository preserves the source snapshot, configuration contracts, validation scripts, frozen scoring rule, and locked summary outputs. A complete end-to-end rerun still requires independently obtained datasets, checkpoints, external repositories, container images, and suitable compute resources. A clean-machine GPU rerun is therefore not represented as a single turnkey command.
