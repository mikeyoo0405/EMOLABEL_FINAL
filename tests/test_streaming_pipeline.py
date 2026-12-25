"""TDD tests for Phase 1: concurrent prefetch download + incremental extraction pipeline."""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from emolabel2.storage import initialize_schema, open_database
from emolabel2.web.service import run_url_workflow
from emolabel2.youtube.download import download_registered_urls
from emolabel2.youtube.intake import register_urls, set_rights_status


class StreamingDownloadPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "data/inbox/batch").mkdir(parents=True)
        self.connection = open_database(":memory:")
        initialize_schema(self.connection)
        self.entries = [
            (f"VidTest000{i}", f"https://www.youtube.com/watch?v=VidTest000{i}")
            for i in range(6)
        ]
        register_urls(self.connection, self.entries)
        for vid, _ in self.entries:
            set_rights_status(self.connection, vid, "approved")

    def tearDown(self):
        self.connection.close()
        self.temp.cleanup()

    @staticmethod
    def probe(_path):
        return SimpleNamespace(duration_s=10.0)

    def test_download_overlaps_with_analysis_callback_when_concurrent(self):
        """AC-001: Video 2 downloads in background while Video 1 is being analyzed."""
        events: list[tuple[str, str, float]] = []
        lock = threading.Lock()
        t0 = time.monotonic()

        def record(kind: str, vid: str):
            with lock:
                events.append((kind, vid, time.monotonic() - t0))

        def slow_runner(command, **kwargs):
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0, stdout="2026.10.26\n", stderr="")
            vid = command[-1].split("v=")[-1]
            record("dl_start", vid)
            time.sleep(0.12)
            output_template = Path(command[command.index("-o") + 1])
            output_template.with_name("download.mp4").write_bytes(f"video-{vid}".encode())
            record("dl_end", vid)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def analyze_callback(item):
            if item["status"] == "completed":
                record("analyze_start", item["youtube_video_id"])
                time.sleep(0.12)
                record("analyze_end", item["youtube_video_id"])

        vids = [e[0] for e in self.entries[:3]]
        report = download_registered_urls(
            self.connection, self.root, vids,
            python_executable="python", runner=slow_runner, media_probe=self.probe,
            item_callback=analyze_callback, concurrency=2,
        )
        self.assertEqual(len(report["items"]), 3)
        self.assertTrue(all(i["status"] == "completed" for i in report["items"]))

        # Verify overlap: at least one dl_start for a later video happened BEFORE first analyze_end.
        first_analyze_end = min(ts for k, _, ts in events if k == "analyze_end")
        dl_starts_before_first_analyze_end = [
            vid for k, vid, ts in events if k == "dl_start" and ts < first_analyze_end
        ]
        self.assertGreaterEqual(
            len(dl_starts_before_first_analyze_end), 2,
            f"Expected >=2 downloads started before first analysis finished, events={events}",
        )

    def test_stop_when_halts_further_submissions_in_concurrent_mode(self):
        """AC-002: Once stop_when() becomes True, unsubmitted videos are not downloaded."""
        downloaded_vids: list[str] = []
        lock = threading.Lock()
        done_count = 0

        def runner(command, **kwargs):
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0, stdout="2026.10.26\n", stderr="")
            vid = command[-1].split("v=")[-1]
            with lock:
                downloaded_vids.append(vid)
            time.sleep(0.05)
            output_template = Path(command[command.index("-o") + 1])
            output_template.with_name("download.mp4").write_bytes(f"video-{vid}".encode())
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        def callback(item):
            nonlocal done_count
            if item["status"] == "completed":
                done_count += 1

        vids = [e[0] for e in self.entries]
        download_registered_urls(
            self.connection, self.root, vids,
            python_executable="python", runner=runner, media_probe=self.probe,
            item_callback=callback, stop_when=lambda: done_count >= 1, concurrency=2,
        )
        # At most 2 in-flight initially; videos 3..6 must never be submitted.
        self.assertLessEqual(len(downloaded_vids), 3, f"Downloaded too many: {downloaded_vids}")
        self.assertGreaterEqual(done_count, 1)

    def test_concurrent_failure_is_isolated_and_recorded(self):
        """One failing download in concurrent mode does not break other downloads or SQLite."""
        def runner(command, **kwargs):
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0, stdout="2026.10.26\n", stderr="")
            vid = command[-1].split("v=")[-1]
            if vid == "VidTest0001":
                return subprocess.CompletedProcess(command, 1, stdout="", stderr="video unavailable")
            output_template = Path(command[command.index("-o") + 1])
            output_template.with_name("download.mp4").write_bytes(f"ok-{vid}".encode())
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        vids = [e[0] for e in self.entries[:3]]
        report = download_registered_urls(
            self.connection, self.root, vids,
            python_executable="python", runner=runner, media_probe=self.probe,
            concurrency=2,
        )
        statuses = {item["youtube_video_id"]: item["status"] for item in report["items"]}
        self.assertEqual(statuses, {
            "VidTest0000": "completed",
            "VidTest0001": "failed",
            "VidTest0002": "completed",
        })
        db_count = self.connection.execute("SELECT count(*) FROM youtube_download_attempts").fetchone()[0]
        self.assertEqual(db_count, 3)

    def test_run_url_workflow_team_analyzes_incrementally_per_video(self):
        """AC-001: run_url_workflow(team=True) runs batch incrementally as each URL finishes."""
        analyzed_batches: list[list[str]] = []
        ready_hashes: list[str] = []

        def fake_download(conn, root, video_ids, *, public_access=False, item_callback=None, **kwargs):
            items = []
            for vid in video_ids:
                p = root / "data/inbox/batch" / f"youtube-{vid}-{'a'*12}.mp4"
                p.write_bytes(f"bytes-{vid}".encode())
                item = {
                    "youtube_video_id": vid,
                    "status": "completed",
                    "output_path": p.relative_to(root).as_posix(),
                    "file_hash": f"{vid.lower():0<64}"[:64],
                }
                items.append(item)
                if item_callback is not None:
                    item_callback(item)
            return {"schema": "emolabel2.youtube-download.v1", "yt_dlp_version": "test", "items": items}

        cumulative_items: list[dict] = []

        def fake_run_batch(conn, root, *, batch_id, config, source_paths=None, incremental=False, **kwargs):
            analyzed_batches.append(list(source_paths or []))
            for sp in (source_paths or []):
                cumulative_items.append({"status": "completed", "source_path": sp})
            return {"items": list(cumulative_items)}

        payload = {
            "batch_id": "integrated-" + "0" * 24,
            "urls": [self.entries[0][1], self.entries[1][1], self.entries[2][1]],
            "whisper_model": "turbo",
            "skip_emotion": True,
            "_video_ready_callback": lambda item: ready_hashes.append(item["file_hash"]),
        }
        with patch("emolabel2.web.service.download_registered_urls", side_effect=fake_download), \
             patch("emolabel2.web.service.run_batch", side_effect=fake_run_batch):
            result = run_url_workflow(self.connection, self.root, payload, team=True)

        # Each video must be analyzed individually (incremental=True) rather than one bulk call of 3!
        self.assertEqual(len(analyzed_batches), 3, f"Expected 3 incremental batch calls, got {analyzed_batches}")
        self.assertTrue(all(len(b) == 1 for b in analyzed_batches))
        self.assertEqual(len(ready_hashes), 3)
        self.assertEqual(len(result["batch"]["items"]), 3)


if __name__ == "__main__":
    unittest.main()
