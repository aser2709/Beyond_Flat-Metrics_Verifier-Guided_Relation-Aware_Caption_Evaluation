# Dataset and preprocessing paths

The legacy HiFi dataset registries are retained for compatibility, but their
machine-specific roots have been replaced with environment variables. Configure
at least `HIFI_DATA_ROOT` and `HIFI_OUTPUT_ROOT` through
`configs/paths.local.env`.

Additional compatibility variables are available for historical datasets:

- `HIFI_EXTERNAL_DATA_ROOT`
- `HIFI_LEGACY_DATA_ROOT`
- `HIFI_LEGACY_WORK_ROOT`
- `HIFI_LEGACY_HSG_ROOT`
- `LAVIS_OUTPUT_ROOT`

The focused LAVIS configuration files now use repository-relative placeholder
paths under `datasets/` and `checkpoints/`. The datasets and checkpoints are not
distributed. Create local symlinks or provide equivalent paths in your runtime
configuration.

Stage 02 Docker mounts use `HIFI_HOST_HOME`, `HIFI_CONTAINER_HOME`, and
`HIFI_CONTAINER_CACHE_ROOT` rather than a fixed user home. GLIP assets can be
selected with `GLIP_REPO`, `GLIP_CONFIG`, and `GLIP_WEIGHT`.
