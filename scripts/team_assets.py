"""Stage only pinned files from a local lab installation or the private team archive."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import os
import tempfile
import zipfile

from scripts.prepare_turbo import FILES

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "EmoLabel-Assets.zip"
YUNET = "models/face_detection_yunet_2023mar.onnx"


def manifest(root):
    original = json.loads((root / "integrated/original_sha256.json").read_bytes())
    expected = {"integrated/" + name: sha for name, sha in original.items()}
    expected.update(json.loads((root / "scripts/model_hashes.json").read_bytes()))
    expected.update({"models/faster-whisper/turbo/" + name: sha for name, (_, sha) in FILES.items()})
    return expected


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_checked(stream, target, sha):
    target.parent.mkdir(exist_ok=True, parents=True)
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "verified"
        with tmp.open("xb") as out:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                out.write(chunk)
                h.update(chunk)
        if h.hexdigest() != sha:
            raise ValueError(f"SHA-256 mismatch: {target.name}")
        if os.name == "nt":
            os.rename(tmp, target)  # Windows rename refuses an existing target.
        else:
            os.link(tmp, target)


def install(root, lab, archive, expected):
    pending = []
    with ExitStack() as stack:
        bundle = None
        for key, sha in expected.items():
            dest = root / key
            if not dest.resolve().is_relative_to(root) or any(
                part.is_symlink() for part in [dest, *dest.parents] if part != root
            ):
                raise ValueError(f"Unsafe destination: {key}")
            if dest.exists():
                if digest(dest) != sha:
                    raise ValueError(f"Existing file differs, preserved: {key}")
                continue
            src = lab / key.removeprefix("integrated/")
            if key.startswith("models/faster-whisper/turbo/"):
                blob = FILES[dest.name][0]
                src = lab / "data/models/faster-whisper/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/blobs" / blob
            if archive and bundle is None:
                bundle = stack.enter_context(zipfile.ZipFile(archive))
            if bundle and key in bundle.namelist():
                pending.append((key, sha, None))
            elif src.is_file() and src.resolve().is_relative_to(lab.resolve()):
                pending.append((key, sha, src))
            else:
                raise SystemExit(f"Missing {key}. Put {ARCHIVE} next to install.sh and retry.")
        for key, sha, src in pending:
            with (src.open("rb") if src else bundle.open(key)) as stream:
                copy_checked(stream, root / key, sha)
    print(f"Verified {len(expected)} files, added {len(pending)}.")


def main():
    lab = Path(os.getenv("EMOLABEL_LAB", "~/MAGO/emolabel-youtube")).expanduser()
    locations = [ROOT, ROOT.parent, Path.home() / "Downloads", Path("/mnt/c/Users") / Path.home().name / "Downloads"]
    archive = next((d / ARCHIVE for d in locations if (d / ARCHIVE).is_file()), None)
    if os.getenv("EMOLABEL_ASSETS"):
        archive = Path(os.environ["EMOLABEL_ASSETS"]).expanduser()
    expected = manifest(ROOT)
    install(ROOT, lab, archive, expected)
    install(ROOT, ROOT / "integrated/app", None, {YUNET: expected["integrated/app/" + YUNET]})


if __name__ == "__main__":
    main()
