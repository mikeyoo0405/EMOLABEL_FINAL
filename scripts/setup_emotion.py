"""Opt-in CPU setup. Pin two public snapshots, verify before enabling web inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "classifier/data"
CONFIG = DATA / "local-emotion.env"
WEIGHTS = DATA / "verified-models"
VENV = ROOT / ".venv-emotion"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODELS = {
    "text": ("LimYeri/HowRU-KoELECTRA-Emotion-Classifier", "072596063415c754b5661ab2bdda7afa10eca726"),
    "audio": ("emotion2vec/emotion2vec_plus_base", "b318240bfe67db81a8c572ecb37ce9c3759b81c9"),
}
FILES = {
    "text/model.safetensors": "615627405bdf0125152c5112ace08cb839a3dfff0f3c870685be1785ce149de9",
    "text/config.json": "1dda9176a5fe4a14cc20599e544ad33c19be824f6c7d8797c11f46b0f3f46953",
    "text/special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "text/tokenizer_config.json": "d3528e70a07ae1ac50275439972cd6bd3374134c58cfc82f1873db830dce0e1b",
    "text/tokenizer.json": "6234fb96e9031ec5e6a83b27ba1ade973e823d5e34a62a49c8d00a20f49e09eb",
    "text/vocab.txt": "6e886927dfcecd22029b1ba80c10a1374740259c1067fc3a28d964b7ae2d55a7",
    "audio/model.pt": "60710b5aae1dbe69bdac8920028fb05882d4314fd09031922b4b61ee9e7aadbd",
    "audio/config.yaml": "50674ec187406b4f1208925594ceaf1f28f16a22333b5f2ac5b3d0cbffdd670e",
    "audio/configuration.json": "8b6a745213025c7d4565f9f074cfef1b5cd5ef76e38e2a8f7f8a3db271e735b2",
    "audio/tokens.txt": "866121e470057b847d7a50e9923509141fb2924392f53385a186482a1ec0fb7f",
    "audio/example/test.wav": "a4839eaaa3d54bd2db6eb48aa3d40def1b5c5004df3fd163a8dcd045097f8a23",
}


def publish(staged, target):
    # Windows rename fails on an existing destination. POSIX rename would overwrite.
    if os.name == "nt":
        os.rename(staged, target)
    else:
        os.link(staged, target)


def verify_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}. Existing files preserved.")


def prepare(name, expected, bundle=None, verify_only=False):
    target = WEIGHTS / name
    if target.resolve() != target:
        raise ValueError("Unexpected symlink in model path")
    if target.exists() or verify_only:
        verify_file(target, expected)
        return
    kind, filename = name.split("/", 1)
    model, revision = MODELS[kind]
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Preparing", name, flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        if bundle:
            shutil.copyfile(bundle / name, staged)
        else:
            url = f"https://huggingface.co/{model}/resolve/{revision}/{filename}?download=true"
            with urllib.request.urlopen(url, timeout=120) as response, staged.open("xb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
        verify_file(staged, expected)
        publish(staged, target)


def install():
    if VENV.is_symlink():
        raise ValueError("Unsafe environment path")
    marker = VENV / ".team-emotion"
    if not VENV.exists():
        subprocess.run(["uv", "venv", "--python", "3.12", str(VENV)], check=True)
        marker.touch()
    if not marker.is_file() or not PYTHON.is_file():
        raise ValueError("Unmanaged or incomplete .venv-emotion preserved")
    pip = ["uv", "pip", "install", "--python", str(PYTHON), "--default-index", "https://pypi.org/simple"]
    subprocess.run(pip + ["--index", "https://download.pytorch.org/whl/cpu",
                          "torch==2.8.0+cpu", "torchaudio==2.8.0+cpu"], check=True)
    subprocess.run(pip + ["-r", str(ROOT / "requirements-emotion.txt")], check=True)
    subprocess.run(["uv", "pip", "check", "--python", str(PYTHON)], check=True)


def probe():
    """Executed by the dedicated model interpreter. Never source arbitrary shell configuration."""
    sys.path.insert(0, str(ROOT / "classifier"))
    from tools.configure_emotion import model_spec, env_fragment
    from tools.check_emotion_connection import check

    specs = {k: model_spec(k, WEIGHTS / k, sys.executable, rev, timeout=180)
             for k, (_, rev) in MODELS.items()}
    fragment = env_fragment(specs["text"], specs["audio"])
    if CONFIG.exists() and CONFIG.read_text(encoding="utf8") != fragment:
        raise ValueError("Different local-emotion.env preserved. See docs/TEAM_LINK.md.")
    for kind, spec in specs.items():
        os.environ["EMOLABEL_EMOTION_" + kind.upper()] = json.dumps(spec)
    os.environ["EMOLABEL_EMOTION_FUSION"] = "mean-v1"
    # Independent fixtures test the score contract, not agreement or accuracy.
    report = check(dict(clip_id="setup", input_tag="original_asr",
                        wav_path=str(WEIGHTS / "audio/example/test.wav"),
                        transcript="오늘 정말 기분이 좋아요."))
    for kind in ("text", "audio", "combined"):
        result = report["results"][kind]
        print(kind, result["status"], result.get("label"), result.get("diagnostic") or "")
    if report["connection"] != "VERIFIED":
        raise RuntimeError("Inference check failed. No settings written.")
    if not CONFIG.exists():
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            staged = Path(tmp) / "settings"
            staged.write_text(fragment, encoding="utf8")
            publish(staged, CONFIG)
    print("VERIFIED: text, audio, mean-v1. Accuracy not evaluated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--bundle", type=Path, help="Read model files from text/ and audio/ in this folder")
    options.add_argument("--verify-only", action="store_true", help="Offline check of the managed installation")
    args = parser.parse_args()
    if CONFIG.resolve() != CONFIG or VENV.is_symlink():
        raise ValueError("Unsafe settings or environment path")
    if CONFIG.exists() and not args.verify_only:
        if not (VENV / ".team-emotion").is_file():
            raise ValueError("External setup detected. Existing settings preserved.")
        args.verify_only = True
    if args.verify_only and not CONFIG.is_file():
        raise ValueError("Run setup first.")
    for name, expected in FILES.items():
        prepare(name, expected, args.bundle, args.verify_only)
    if not args.verify_only:
        install()
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYTHON_DOTENV_DISABLED="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for key in ("HF_TOKEN", "EMOLABEL_HF_TOKEN", "YOUTUBE_API_KEY", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    subprocess.run([str(PYTHON), "-B", "-c", "from setup_emotion import probe; probe()"],
                   env=env, cwd=ROOT / "scripts", timeout=450, check=True)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Setup stopped: {error}")
