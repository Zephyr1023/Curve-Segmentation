#!/usr/bin/env bash
# Compatibility wrapper: call the v2 cluster entry.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/train_polystrokegraph_v2_cluster.sh" "$@"
