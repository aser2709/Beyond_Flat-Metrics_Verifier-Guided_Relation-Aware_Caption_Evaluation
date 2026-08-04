#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"

CONFIG="${1:-$SCRIPT_DIR/config/config_openimages_relations_450_reference.env}"

exec "$SCRIPT_DIR/run_stage.sh" "glip_with_sam" "$CONFIG"
