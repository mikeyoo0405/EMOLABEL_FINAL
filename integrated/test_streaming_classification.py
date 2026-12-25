"""TDD tests for Phase 2: StreamingClassifier + automation.py clip_ready streaming."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrated"))

import automation
import team_link


class StreamingClassificationTests(unittest.TestCase):
    def test_streaming_classifier_classifies_incrementally_and_closes_cleanly(self):
        """AC-003: StreamingClassifier processes clips as submitted via file IPC."""
        ready_order: list[str] = []

        def fake_spawn(directory: Path):
            # Simulate a background worker thread using the exact req_<seq>.json -> res_<seq>.json IPC
            def _worker():
                seq = 0
                while True:
                    req = directory / f"req_{seq}.json"
                    eof = directory / "req_eof"
                    if req.is_file():
                        row = json.loads(req.read_text(encoding="utf8"))
                        time.sleep(0.03)
                        res = {
                            "status": "ok",
                            "emotion": "happy",
                            "speech": row.get("speech", ""),
                            "analyzed_at": seq + 1,
                        }
                        tmp = directory / f".res_{seq}.tmp"
                        tmp.write_text(json.dumps(res), encoding="utf8")
                        tmp.replace(directory / f"res_{seq}.json")
                        seq += 1
                    elif eof.is_file():
                        break
                    else:
                        time.sleep(0.01)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            return t

        rows = [
            {"video_id": "Vid00000001", "start_ms": 0, "end_ms": 4000, "clip_hash": "a" * 64, "speech": "안녕"},
            {"video_id": "Vid00000002", "start_ms": 0, "end_ms": 4000, "clip_hash": "b" * 64, "speech": "반가워"},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(team_link, "_start_stream_worker", side_effect=fake_spawn):
                with team_link.StreamingClassifier(
                    base_dir=Path(tmp),
                    timeout=5.0,
                    on_result=lambda idx, row: ready_order.append(row["video_id"]),
                ) as clf:
                    clf.submit(rows[0])
                    # Wait briefly so clip 0 finishes BEFORE clip 1 is even submitted!
                    deadline = time.monotonic() + 2.0
                    while "Vid00000001" not in ready_order and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertEqual(ready_order, ["Vid00000001"])
                    clf.submit(rows[1])
                    clf.finish()

        self.assertEqual(ready_order, ["Vid00000001", "Vid00000002"])
        self.assertEqual(rows[0]["team_status"], "ok")
        self.assertEqual(rows[1]["team_status"], "ok")

    def test_automation_run_streams_clip_ready_without_reclassifying_on_complete(self):
        """AC-003: automation.run classifies clip_ready events while collect.py is still running."""
        clip1 = {
            "video_id": "Vid00000001", "title": "First", "start_ms": 0, "end_ms": 4000,
            "clip_hash": "1" * 64, "local_path": "data/inbox/batch/a.mp4", "file_hash": "a" * 64,
            "flags": [], "speech": "첫번째",
        }
        clip2 = {
            "video_id": "Vid00000002", "title": "Second", "start_ms": 0, "end_ms": 4000,
            "clip_hash": "2" * 64, "local_path": "data/inbox/batch/b.mp4", "file_hash": "b" * 64,
            "flags": [], "speech": "두번째",
        }
        submitted_hashes: list[str] = []
        written_states: list[dict] = []

        class FakeStreamClassifier:
            def __init__(self, *, on_result=None, **kwargs):
                self._on_result = on_result
                self._count = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, row):
                submitted_hashes.append(row["clip_hash"])
                row["team"] = {"status": "ok", "emotion": "happy", "speech": row.get("speech", "")}
                row["team_status"] = "ok"
                idx = self._count
                self._count += 1
                if self._on_result:
                    self._on_result(idx, row)
                return idx

            def finish(self, on_progress=None):
                if on_progress:
                    on_progress(self._count)

        class FakeProc:
            def __init__(self):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("".join([
                    json.dumps({"status": "download", "n": 0, "total": 2}) + "\n",
                    json.dumps({"status": "clip_ready", "clips": [clip1]}) + "\n",
                    json.dumps({"status": "clip_ready", "clips": [clip2]}) + "\n",
                    json.dumps({"status": "complete", "clips": [dict(clip1), dict(clip2)], "downloaded": 2, "reused": 0, "failed": 0}) + "\n",
                ]))

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

            def kill(self):
                pass

        batch = "integrated-" + "f" * 24
        automation.active.acquire()
        with tempfile.TemporaryDirectory() as tmp:
            orig_jobs = automation.JOBS
            orig_write = automation.write_job
            automation.JOBS = Path(tmp)

            def spy_write(b, status):
                written_states.append(json.loads(json.dumps(status)))
                orig_write(b, status)

            try:
                with patch.object(automation, "write_job", side_effect=spy_write), \
                     patch.object(automation.subprocess, "Popen", return_value=FakeProc()), \
                     patch.object(team_link, "StreamingClassifier", FakeStreamClassifier), \
                     patch.object(team_link, "enrich", side_effect=AssertionError("Should not re-enrich!")):
                    automation.run({"batch": batch, "kind": "urls", "input": "https://youtu.be/Vid00000001", "count": 2})
                final = automation.read_job(batch)
            finally:
                automation.JOBS = orig_jobs

        # Each clip was submitted exactly once (no duplicate classification on complete).
        self.assertEqual(submitted_hashes, ["1" * 64, "2" * 64])
        self.assertEqual(final["status"], "complete")
        self.assertEqual([c["team_status"] for c in final["clips"]], ["ok", "ok"])
        # At least one intermediate job write already contained ready clips before complete!
        intermediate_with_clips = [s for s in written_states if s.get("status") != "complete" and s.get("clips")]
        self.assertGreaterEqual(len(intermediate_with_clips), 1)


if __name__ == "__main__":
    unittest.main()
