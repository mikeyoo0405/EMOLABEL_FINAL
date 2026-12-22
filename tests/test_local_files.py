import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from emolabel2.local_files import publish_file, try_lock


class LocalFilesTests(unittest.TestCase):
    def test_exclusive_publish_preserves_input_and_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            src,dst=Path(d)/'src',Path(d)/'clip'
            src.write_bytes(b'original')
            dst.write_bytes(b'different')
            with self.assertRaises(FileExistsError):
                publish_file(src,dst)
            self.assertEqual(src.read_bytes(),b'original')
            self.assertEqual(dst.read_bytes(),b'different')

    def test_publish_fallback_aborts_on_bad_copy(self):
        with tempfile.TemporaryDirectory() as d:
            src,dst=Path(d)/'source',Path(d)/'target'
            src.write_bytes(b'original')
            with patch('os.link',side_effect=PermissionError()), patch('shutil.copyfile',side_effect=lambda a,b:b.write_bytes(b'bad')):
                with self.assertRaises(OSError):
                    publish_file(src,dst)
            self.assertFalse(dst.exists())
            self.assertEqual(src.read_bytes(),b'original')

    def test_job_lock_cannot_be_reentered_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'job.lock'
            with path.open('a') as a,path.open('a') as b:
                with self.assertRaisesRegex(RuntimeError,'worker failure'):
                    with try_lock(a) as first,try_lock(b) as second:
                        self.assertTrue(first)
                        self.assertFalse(second)
                        raise RuntimeError('worker failure')
                with try_lock(b) as again:
                    self.assertTrue(again)
