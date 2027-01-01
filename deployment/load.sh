#!/usr/bin/env bash
set -euo pipefail
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
k6 run --no-usage-report --quiet --duration 10s --no-thresholds deployment/load.js
k6 run --no-usage-report --quiet deployment/load.js
