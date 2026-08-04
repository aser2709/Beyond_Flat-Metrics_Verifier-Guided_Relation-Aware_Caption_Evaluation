# Reproducibility status

## Validated in the private thesis snapshot

- All included Python source passes syntax compilation.
- All included shell scripts pass `bash -n`.
- The embedded Stage 02 Python launcher compiles.
- Active source/configuration contains no `/home/aali`, `/home/lm1`, or Windows
  drive defaults.
- No model weights, datasets, images, arrays, virtual environments, compiled
  Python files, shell history, or console logs are included.
- The credential-pattern scan is empty.
- Locked result JSON files parse successfully.
- The Stage 08R12F-V2 formula name and coefficients are checked by CI.
- A model-free formula unit test is included.

## Preserved but not redistributed

- dataset images and restricted annotations;
- dataset-membership rows where redistribution permission is unclear;
- BLIP-2, SAM, GLIP, OneFormer, Qwen, and other model weights;
- generated masks, crops, feature arrays, verifier queues, and row-level score
  files.

## Work still required before a public release

- Resolve the licensing boundary for HiFi-derived runtime files and the focused
  modified LAVIS snapshot.
- Add permitted dataset-membership manifests or deterministic regeneration
  scripts for every reported subset.
- Test and document an independently reconstructable GPU/container environment.
- Perform a clean-machine smoke run using legally obtained datasets and weights.

The repository can be merged into its private `main` branch after CI passes,
but it should remain private until the licensing boundary is resolved.
