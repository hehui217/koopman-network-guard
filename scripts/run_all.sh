#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python study.py --config configs/cic.yaml "$@"
python scripts/check_results.py outputs/cic
