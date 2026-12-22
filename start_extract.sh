#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src" EMOLABEL_SER_ENABLED=0 HF_HUB_OFFLINE=1
exec .venv-vad/bin/python -m emolabel2.extract "$@"
