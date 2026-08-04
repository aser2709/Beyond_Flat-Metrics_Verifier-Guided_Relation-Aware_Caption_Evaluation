# Installation and environment status

## Model-free source validation

The repository-level checks require only:

- Python 3.10 or newer;
- Bash;
- Git.

Run:

```bash
python tools/validate_repository.py
```

This compiles the included Python source without importing model libraries,
checks all shell scripts with `bash -n`, validates the locked formula identity,
parses the committed result JSON files, scans active source for private machine
paths and credential patterns, and runs the small formula unit test.

## Path configuration

Create a local configuration that is never committed:

```bash
cp configs/paths.example.env configs/paths.local.env
$EDITOR configs/paths.local.env
source configs/paths.local.env
```

See `docs/PATH_CONFIGURATION.md` and `docs/DATASET_PATHS.md`.

## Full GPU pipeline

A complete GPU installation is not represented as a single tested
`pip install` command. The thesis experiments combined several upstream
projects and externally obtained model weights:

- HiFi-Score runtime components;
- the included focused LAVIS/VG-dense modifications;
- BLIP-2 VG-dense checkpoint;
- Segment Anything (SAM);
- OneFormer;
- GLIP;
- Qwen3-32B and Qwen3-VL-32B-Instruct;
- dataset-specific annotations and images.

The recorded scoring container used Python 3.10.13, PyTorch 2.1.2,
torchvision 0.16.2, transformers 4.26.1, NumPy 1.26.2, and CUDA 12.1.1.
The files in `environment/` are evidence captured from that environment; the
full freeze includes machine/build-specific package references and should not
be treated as a portable lock file.

Model weights, datasets, and generated intermediate artifacts are intentionally
not included. Obtain them from their official sources and comply with their
licenses and terms.

## Current reproducibility claim

The repository preserves the frozen code, configuration contracts, final
formula, evaluation scripts, and locked summary outputs. It does not yet claim
that a new machine can reproduce every end-to-end GPU artifact from one command.
