#!/usr/bin/env bash
set -euo pipefail
export BENCHMARK2_ALL_MODELS=1
export BENCHMARK2_RUN_ID="${BENCHMARK2_RUN_ID:-benchmark2_$(date +%Y%m%d_%H%M%S)_$$}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_extra_all.sh" "$@"
