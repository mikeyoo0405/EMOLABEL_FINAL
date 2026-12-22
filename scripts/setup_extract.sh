#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
device="${1:-auto}"
case "$device" in
    cpu) export CUDA_VISIBLE_DEVICES="" EMOLABEL_INSTALL_CUBLAS12=0 ;;
    auto) ;;
    *) exit 2 ;;
esac
phase=environment
trap 'rc=$?; echo "RESULT setup_failed_at=$phase line=$LINENO exit=$rc" >&2' ERR
test -x .venv-vad/bin/python
phase=local_model_hash
.venv-vad/bin/python -B scripts/prepare_turbo.py
phase=venv
if [[ ! -e .venv-extract ]]; then
    uv venv --python "$PWD/.venv-vad/bin/python" .venv-extract
fi
py=.venv-extract/bin/python
test -x "$py"
phase=dependencies
if ! "$py" -I -B - <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys
try:
    sys.exit(int(version("faster-whisper") != "1.2.1" or version("ctranslate2") != "4.8.2"))
except PackageNotFoundError:
    sys.exit(1)
PY
then
    echo "Installing missing CT2 dependencies in .venv-extract"
    uv pip install --python "$py" --index-url https://pypi.org/simple \
        faster-whisper==1.2.1 ctranslate2==4.8.2
fi
phase=import
"$py" -I -B - <<'PY'
from importlib.metadata import version
for package in ("faster-whisper", "ctranslate2", "av", "numpy", "tokenizers"):
    print(package, version(package), flush=True)
import ctranslate2
from faster_whisper import WhisperModel
print("RESULT imports=PASS")
PY
if [[ "${EMOLABEL_INSTALL_CUBLAS12:-0}" == 1 ]]; then
    phase=cublas12
    if "$py" -I -B -c 'import sysconfig,pathlib; raise SystemExit(not (pathlib.Path(sysconfig.get_path("purelib"))/"nvidia/cublas/lib/libcublas.so.12").is_file())'; then
        echo "RESULT cublas12=EXISTING"
    elif uv pip install --python "$py" --index-url https://pypi.org/simple --no-deps \
            --only-binary :all: --require-hashes -r scripts/requirements-cublas12.txt; then
        echo "RESULT cublas12=INSTALLED"
    else
        echo "RESULT cublas12=FAIL continuing with available runtime"
    fi
fi
phase=local_decode
bash start_extract.sh --check --device "$device"
# CPU verification must not activate automatic GPU inference for the website.
if [[ "$device" == auto ]]; then
    phase=activation
    touch .venv-extract/ready
fi
