#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH="$PWD/.bootstrap/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHON_DOTENV_DISABLED=1
unset HF_TOKEN EMOLABEL_HF_TOKEN VIRTUAL_ENV PYTHONPATH UV_PROJECT_ENVIRONMENT
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Use Ubuntu x86_64 (WSL2)."; exit 1; }
[[ ! -L work ]] || exit 1
mkdir -p work
exec 9>work/install.lock
flock -n 9 || { echo "Installer already running"; exit 1; }
phase=bootstrap
trap 'echo "Installation stopped: $phase (line $LINENO). Retry: bash install.sh" >&2' ERR
packages=()
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then packages+=(ffmpeg); fi
if ! command -v uv >/dev/null; then packages+=(python3-venv); fi
if (( ${#packages[@]} )); then
    sudo apt-get update
    sudo apt-get install -y "${packages[@]}"
fi
if ! command -v uv >/dev/null; then
    python3 -m venv .bootstrap
    .bootstrap/bin/python -m pip install --index-url https://pypi.org/simple uv
fi
phase=assets
if ! uv python find 3.12 >/dev/null 2>&1; then uv python install 3.12; fi
"$(uv python find 3.12)" -B -m scripts.team_assets
if [[ "${1:-}" == "--with-emotion" ]]; then
    phase=emotion
    "$(uv python find 3.12)" -B scripts/setup_emotion.py
fi
for envdir in .venv-vad .venv-extract integrated/.venv; do
    if [[ -e "$envdir" && ! -f "$envdir/.team-managed" ]] || [[ -L "$envdir" ]]; then
        echo "Existing environment preserved: $envdir. Use a fresh team checkout."
        exit 1
    fi
    if [[ ! -e "$envdir" ]]; then
        uv venv --python 3.12 "$envdir"
        touch "$envdir/.team-managed"
    fi
done
mkdir -p data/inbox/batch data/candidates
phase=vad
# Silero's bundled .jit requires torch.jit.load. Keep both CPU environments in sync.
cpu_pair=(torch==2.11.0 torchaudio==2.11.0)
uv pip install --python .venv-vad/bin/python --torch-backend cpu \
    -r requirements-vad.txt -r requirements-scene.txt -r requirements-youtube.txt \
    "${cpu_pair[@]}"
uv pip check --python .venv-vad/bin/python
.venv-vad/bin/python scripts/smoke_test_silero.py
check_wav() {
    "$1" -I -B - <<'PY'
import tempfile
import wave
from pathlib import Path
import av
from faster_whisper.audio import decode_audio

with tempfile.TemporaryDirectory() as temp:
    source = Path(temp) / "test.wav"
    with wave.open(str(source), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"\x00\x00" * 16000)
    audio = decode_audio(str(source), sampling_rate=16000)
    if audio.shape != (16000,) or audio.any():
        raise RuntimeError("Unexpected decoded audio")
    print("WAV file decode PASS, PyAV", av.__version__)
PY
}
# PyAV 19.1 rejects metadata_errors used by faster-whisper. Avoid yanked 18.1.0.
asr=(faster-whisper==1.2.1 ctranslate2==4.8.2 av==18.1.1)
phase=extract-wav
uv pip install --python .venv-extract/bin/python "${asr[@]}"
uv pip check --python .venv-extract/bin/python
check_wav .venv-extract/bin/python
phase=turbo
bash scripts/setup_extract.sh cpu
phase=integrated
uv pip install --python integrated/.venv/bin/python --torch-backend cpu "${cpu_pair[@]}" "${asr[@]}" -r requirements-team.txt
uv pip check --python integrated/.venv/bin/python
phase=integrated-wav
check_wav integrated/.venv/bin/python
integrated/.venv/bin/python scripts/smoke_test_silero.py
phase=models
.venv-vad/bin/python integrated/prepare.py
PYTHONPATH=src:integrated integrated/.venv/bin/python scripts/check_team.py
phase=tests
PYTHONPATH=src .venv-vad/bin/python -B -m unittest discover -s tests
if command -v node >/dev/null; then node tests/test_integrated_ui.cjs; else echo "Node missing: UI test skipped"; fi
bash start_integrated.sh --test
echo "Ready. http://127.0.0.1:${EMOLABEL_TEAM_PORT:-8770}"
flock -u 9
exec 9>&-
exec bash start_integrated.sh
