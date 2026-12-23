"""Local fixtures only. No hub access or model execution."""
from pathlib import Path
import hashlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from scripts import setup_emotion as setup
finally:
    sys.path.pop(0)


class SetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.bundle = self.root / "source"
        self.name = "audio/model.pt"
        self.source = self.bundle / self.name
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"fixture")
        self.expected = hashlib.sha256(b"fixture").hexdigest()
        self.target = self.root / "verified" / self.name
        p = patch.object(setup, "WEIGHTS", self.root / "verified")
        p.start()
        self.addCleanup(p.stop)

    def test_bundle_then_offline_reuse(self):
        setup.prepare(self.name, self.expected, self.bundle)
        with patch.object(setup.urllib.request, "urlopen", side_effect=AssertionError):
            setup.prepare(self.name, self.expected)
            setup.prepare(self.name, self.expected, verify_only=True)
        self.assertEqual(self.target.read_bytes(), b"fixture")

    def test_corrupt_bundle_not_published(self):
        self.source.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            setup.prepare(self.name, self.expected, self.bundle)
        self.assertFalse(self.target.exists())

    def test_existing_file_never_replaced(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            setup.prepare(self.name, self.expected, self.bundle)
        with self.assertRaises(FileExistsError):
            setup.publish(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), b"existing")

    def test_existing_external_configuration_preserved(self):
        cfg = self.root / "local-emotion.env"
        cfg.write_bytes(b"external")
        with patch.object(setup, "CONFIG", cfg), patch.object(setup, "VENV", self.root / "unused"), \
                patch.object(sys, "argv", ["setup_emotion.py"]), patch.object(setup, "install") as install:
            with self.assertRaises(ValueError):
                setup.main()
            install.assert_not_called()
        self.assertEqual(cfg.read_bytes(), b"external")
