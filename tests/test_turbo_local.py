from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import tempfile
import unittest
from unittest.mock import patch

from scripts import prepare_turbo, verify_video
from emolabel2.storage import initialize_schema, open_database


class LocalTurboTests(unittest.TestCase):
    def test_offline_reuse_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"synthetic weights"
            (root / "blob").write_bytes(data)
            with redirect_stdout(StringIO()), patch.object(prepare_turbo, "FILES", {"model.bin": ("blob", hashlib.sha256(data).hexdigest())}):
                prepare_turbo.prepare(root, root)
                prepare_turbo.prepare(root, root / "missing")
                target = root / "models/faster-whisper/turbo/model.bin"
                target.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    prepare_turbo.prepare(root, root)
                self.assertEqual(target.read_bytes(), b"changed")
                self.assertEqual((root / "blob").read_bytes(), data)

    def test_isolated_extraction_and_no_false_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/inbox").mkdir(parents=True)
            video = root / "data/inbox/example.mp4"
            video.write_bytes(b"fixture")
            dbpath = root / "data/emolabel2.sqlite3"
            db = open_database(dbpath)
            try:
                initialize_schema(db)
                with db:
                    db.execute("""INSERT INTO videos VALUES
                       ('original','data/inbox/example.mp4',?,'fixture','unknown','','',10,'now','')""",
                       (hashlib.sha256(video.read_bytes()).hexdigest(),))
            finally:
                db.close()
            before = dbpath.read_bytes()

            def fake(db, work, **kwargs):
                self.assertTrue(kwargs["extract_only"])
                self.assertEqual(kwargs["runtime_root"], root)
                self.assertNotEqual(root, work)
                self.assertEqual((work / "data/inbox/sample.mp4").read_bytes(), b"fixture")
                self.assertEqual(db.execute("SELECT video_id FROM videos").fetchone()[0], "sample")
                return {"files": {}}

            with patch.object(verify_video, "run_automatic_pipeline", fake), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "word timestamps"):
                    verify_video.verify(root)
            self.assertEqual(dbpath.read_bytes(), before)
            self.assertEqual(video.read_bytes(), b"fixture")
            self.assertEqual(list((root / "data/verification").iterdir()), [])

            def simulated(db, work, **kwargs):
                from emolabel2.analytics.runtime import create_run, record_stage, Stage
                create_run(db, run_id="trial", video_id="sample", test_case_id="fixture", workflow_mode="automated")
                from emolabel2.quality import setup
                setup(db)
                record_stage(db, run_id="trial", stage=Stage.STT, started_at="now", ended_at="now", elapsed_s=1,
                             success=True, model_version=f"faster-whisper-1.2.1:turbo;device={device};fallback=none")
                db.execute("""INSERT INTO stt_analyses VALUES
                    (1,'trial','sample','faster-whisper','1.2.1','turbo','test','test','ko',
                    'transcribe',1,1,0,'','now')""")
                folder = work / "data/team_mp4"
                folder.mkdir()
                (folder / "sample.mp4").write_bytes(b"simulated result")
                return {"files": {"sample": "sample.mp4"}, "run_id": device}

            for device in ("cpu", "cuda"):
                captured = StringIO()
                with patch.object(verify_video, "run_automatic_pipeline", side_effect=simulated) as pipeline, \
                        patch.object(verify_video, "perf_counter", side_effect=[11., 13.5]), redirect_stdout(captured):
                    mode = "cpu" if device == "cpu" else "auto"
                    verify_video.verify(root, requested_device=mode)
                    self.assertEqual(pipeline.call_args.kwargs["device"], mode)
                self.assertIn("RESULT processing_s=2.500 rtf=0.2500", captured.getvalue())
                self.assertIn("RESULT real_video_stt_device=" + device, captured.getvalue())
                self.assertIn("RESULT mp4_count=1 folder=", captured.getvalue())
            self.assertEqual(dbpath.read_bytes(), before)
