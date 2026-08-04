# Path configuration

The committed source must not depend on the original `/home/aali/...` layout.
Copy `configs/paths.example.env` to `configs/paths.local.env`, edit it locally,
and source it before invoking a stage:

```bash
cp configs/paths.example.env configs/paths.local.env
$EDITOR configs/paths.local.env
set -a
source configs/paths.local.env
set +a
```

`configs/paths.local.env` and dataset-specific `configs/datasets/*.env` files are
ignored by Git. Historical locked result summaries retain original paths as
provenance and are intentionally not treated as executable configuration.

This first normalization pass fixes repository-relative entrypoints, packaged
runtime imports, Docker home/cache mounts, Stage 07 Python selection, Stage 08
output defaults, Pascal-50S root selection, and SAM checkpoint selection.
Remaining path occurrences in active code are recorded in
`release_metadata/ACTIVE_ABSOLUTE_PATH_AUDIT.txt` for the next cleanup pass.
