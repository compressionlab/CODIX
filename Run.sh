#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
make
if (( $# == 0 )); then
    python3 -u benchmark/run.py all
    python3 benchmark/report.py --work work
else
    python3 -u benchmark/run.py "$@"
fi
