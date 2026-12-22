from pathlib import Path
import hashlib
import tempfile
import unittest
from zipfile import ZipFile

from scripts.team_assets import install, manifest


class TeamAssetsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.expected = {"models/item": hashlib.sha256(b"ok").hexdigest()}
        self.bundle = self.root / "assets.zip"

    def test_install_and_repeat_without_archive(self):
        with ZipFile(self.bundle, "w") as z:
            z.writestr("models/item", b"ok")
            z.writestr("../extra", b"not installed")
        install(self.root, self.root, self.bundle, self.expected)
        target = self.root / "models/item"
        before = target.stat().st_mtime_ns
        install(self.root, self.root, None, self.expected)
        self.assertEqual(target.stat().st_mtime_ns, before)
        self.assertEqual(target.read_bytes(), b"ok")

    def test_wrong_hash_never_published(self):
        with ZipFile(self.bundle, "w") as z:
            z.writestr("models/item", b"invalid")
        with self.assertRaises(ValueError):
            install(self.root, self.root, self.bundle, self.expected)
        self.assertFalse((self.root / "models/item").exists())

    def test_preserve_conflict(self):
        target = self.root / "models/item"
        target.parent.mkdir()
        target.write_bytes(b"mine")
        with self.assertRaises(ValueError):
            install(self.root, self.root, None, self.expected)
        self.assertEqual(target.read_bytes(), b"mine")

    def test_required_files(self):
        keys = manifest(Path(__file__).resolve().parents[1])
        self.assertEqual(len(keys), 37)
        for name in ("embedding_model.ckpt", "model.bin", "model.safetensors", "face_detection_yunet_2023mar.onnx"):
            self.assertTrue(any(k.endswith("/" + name) for k in keys))
