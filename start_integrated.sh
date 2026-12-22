#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
root="$PWD"
export PATH="$root/.bootstrap/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHON_DOTENV_DISABLED=1
unset HF_TOKEN EMOLABEL_HF_TOKEN VIRTUAL_ENV PYTHONPATH UV_PROJECT_ENVIRONMENT
for tool in ffmpeg ffprobe uv; do
    command -v "$tool" >/dev/null || { echo "Missing: $tool"; exit 1; }
done
for py in .venv-vad/bin/python .venv-extract/bin/python; do
    [[ -x "$py" ]] || { echo "Missing: $py"; exit 1; }
done
cd integrated
"$root/.venv-vad/bin/python" -B prepare.py
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
if [[ ! -f .venv/.team-managed ]]; then
uv sync --offline --frozen --inexact --no-install-project --python "$root/.venv-vad/bin/python" || {
    echo "Offline environment incomplete. No network downloads were attempted."
    exit 1
}
fi
if [[ "${1:-}" == "--screen-check" ]]; then
    cd "$root"
    export PYTHONPATH="$root/src"
    exec .venv-vad/bin/python -B -u scripts/check_screen.py
fi
if [[ "${1:-}" == "--test" ]]; then
    export PYTHONPATH="$root/src:$PWD"
    .venv/bin/python -m unittest test_portability test_integration -v
    .venv/bin/python smoke.py
    exit
fi
port="${EMOLABEL_TEAM_PORT:-8770}"
echo "EmoLabel integrated: http://127.0.0.1:$port"
exec .venv/bin/python -m uvicorn bridge:app --host 127.0.0.1 --port "$port" --workers 1
