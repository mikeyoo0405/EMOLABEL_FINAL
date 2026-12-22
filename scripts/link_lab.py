"""Stage a verified, local-only snapshot without editing the existing checkout."""
import hashlib
import json
from pathlib import Path
import sys


def stage(source):
    root = Path(__file__).resolve().parents[1]
    dest = root / "integrated"
    manifest = json.loads((dest / "original_sha256.json").read_bytes())
    pending = []
    for name, digest in manifest.items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel.drive:
            raise ValueError(name)
        target = dest / rel
        if any(x.is_symlink() for x in (target, *target.parents) if x != root):
            raise ValueError(f"Symlink in destination: {name}")
        path = target if target.exists() else source / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or different lab file: {name}. Use the matching snapshot.")
        if path != target:
            pending.append((path, target, digest))
    for path, target, digest in pending:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(path.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(content)
    print(f"Verified {len(manifest)} lab files, added {len(pending)} locally.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 scripts/link_lab.py /path/to/matching/EmoLabel")
    stage(Path(sys.argv[1]).expanduser())
