"""Offline copy of original CT2 cache revision 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf."""
import hashlib
from pathlib import Path
import shutil
import tempfile

MODEL_SHA = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
FILES = {
    "model.bin": (MODEL_SHA, MODEL_SHA),
    "config.json": ("0351d1d6870005e865747b781b5d7c23ea0459cd", "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
    "preprocessor_config.json": ("931c77a740890c46365c7ae0c9d350ba3cca908f", "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
    "tokenizer.json": ("17456db595adc78a973f97d69d8cb50bc87c0b1c", "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
    "vocabulary.json": ("0adcd01e7c237205d593b707e66dd5d7bc785d2d", "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
}
CACHE = Path.home() / "MAGO/emolabel-youtube/data/models/faster-whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/blobs"


def verify(directory):
    for name, (_, expected) in FILES.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked file: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")
        print("SHA-256 OK", name, path.stat().st_size, flush=True)


def prepare(root, cache=CACHE):
    target = root / "models/faster-whisper/turbo"
    for p in (target.parent.parent, target.parent, target):
        if p.is_symlink():
            raise ValueError(f"Linked model directory: {p}")
    if target.exists():
        verify(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "turbo"
        staged.mkdir()
        for name, (blob, _) in FILES.items():
            src = cache / blob
            if src.is_symlink() or not src.is_file():
                raise FileNotFoundError(src)
            with src.open("rb") as fi, (staged / name).open("xb") as fo:
                shutil.copyfileobj(fi, fo, 4 * 1024 * 1024)
        verify(staged)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        staged.rename(target)


if __name__ == "__main__":
    prepare(Path(__file__).absolute().parents[1])
