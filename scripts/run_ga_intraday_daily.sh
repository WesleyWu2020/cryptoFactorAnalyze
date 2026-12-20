#!/usr/bin/env bash
set -euo pipefail
ga_path_repo="${GA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export GA_REPO="$ga_path_repo"
export GA_CONFIG="${GA_CONFIG:-$ga_path_repo/Genetic_Algorithm/configs/daily_5m_features_3d_regime_library.json}"
exec bash "$ga_path_repo/scripts/run_ga_factor_library.sh" "$@"
