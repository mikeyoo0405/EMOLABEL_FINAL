"""Offline startup guard. No path in the laboratory checkout is needed at runtime."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"


def check_original():
    files = json.loads((HERE / "original_sha256.json").read_text("utf8"))
    for rel, digest in files.items():
        if hashlib.sha256((HERE / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Copied source has changed: {rel}")
    return len(files)


def prepare():
    print("Original file checks:", check_original())
    for rel in ("data","data/downloads","data/output","data/models","data/automation",".venv"):
        if (HERE/rel).is_symlink():
            raise ValueError(f"Unexpected symlink: {rel}")
    if (HERE/".env").exists():
        raise RuntimeError("Keep local secrets outside the integrated application")
    sys.path.insert(0, str(ROOT/"scripts"))
    from prepare_turbo import FILES, verify
    src = ROOT/"models/faster-whisper/turbo"
    repo = HERE/"data/models/faster-whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
    if not repo.exists():
        verify(src)
        repo.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=repo.parent) as tmp:
            staged = Path(tmp)/"cache"
            directory = staged/"snapshots"/REV
            directory.mkdir(parents=True)
            for name in FILES:
                # Both paths belong to EmoLabel 2.0, never the lab installation.
                try:
                    os.link(src/name, directory/name)
                except OSError:
                    shutil.copyfile(src/name, directory/name)
            (staged/"refs").mkdir()
            (staged/"refs/main").write_text(REV)
            staged.rename(repo)
    verify(repo/"snapshots"/REV)
    if (repo/"refs/main").read_text().strip() != REV:
        raise RuntimeError("Unexpected ASR cache revision")
    for repo_name, required in (
        ("audeering--wav2vec2-large-robust-24-ft-age-gender", "model.safetensors"),
        ("speechbrain--spkrec-ecapa-voxceleb","embedding_model.ckpt")):
        folder = HERE/"data/models/huggingface/hub"/("models--" + repo_name)
        if not list(folder.glob("snapshots/*/" + required)):
            print("Offline model unavailable:", repo_name, file=sys.stderr)


if __name__ == "__main__":
    prepare()
