import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from emolabel2.storage import initialize_schema, open_database
from emolabel2.youtube.download import download_registered_urls
from emolabel2.youtube.intake import register_urls, set_rights_status


class YouTubeDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "data/inbox/batch").mkdir(parents=True)
        self.connection = open_database(":memory:")
        initialize_schema(self.connection)
        self.entries = [
            ("AbCdEf123_-", "https://www.youtube.com/watch?v=AbCdEf123_-"),
            ("ZyXwVu987_-", "https://www.youtube.com/watch?v=ZyXwVu987_-"),
        ]
        register_urls(self.connection, self.entries)
        for video_id, _url in self.entries:
            set_rights_status(self.connection, video_id, "approved")
        self.commands = []

    def tearDown(self):
        self.connection.close()
        self.temp.cleanup()

    def runner(self, command, **kwargs):
        self.commands.append(command)
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, stdout="2026.10.26\n", stderr="")
        output_template = Path(command[command.index("-o") + 1])
        output_template.with_name("download.mp4").write_bytes(b"synthetic-" + command[-1].encode())
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    @staticmethod
    def probe(_path):
        return SimpleNamespace(duration_s=10.0)

    def test_downloads_multiple_urls_to_batch_and_records_attempts(self):
        report = download_registered_urls(
            self.connection, self.root, [item[0] for item in self.entries],
            python_executable="python", runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual([item["status"] for item in report["items"]], ["completed", "completed"])
        self.assertEqual(len(list((self.root / "data/inbox/batch").glob("*.mp4"))), 2)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM youtube_download_attempts").fetchone()[0], 2)
        command = self.commands[1]
        self.assertIn("--ignore-config", command)
        self.assertIn("--no-playlist", command)
        self.assertNotIn("--cookies", command)
        self.assertNotIn("--cookies-from-browser", command)

    def test_existing_verified_file_is_not_downloaded_again(self):
        first = download_registered_urls(
            self.connection, self.root, [self.entries[0][0]],
            python_executable="python", runner=self.runner, media_probe=self.probe,
        )
        command_count = len(self.commands)
        second = download_registered_urls(
            self.connection, self.root, [self.entries[0][0]],
            python_executable="python", runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual(first["items"][0]["status"], "completed")
        self.assertEqual(second["items"][0]["status"], "skipped_existing")
        self.assertEqual(len(self.commands), command_count + 1)

    def test_concurrent_conflicting_destination_is_never_overwritten(self):
        from unittest.mock import patch
        def concurrent_link(source, destination):
            Path(destination).write_bytes(b'other writer')
            raise FileExistsError('concurrent publication')
        with patch('emolabel2.youtube.download.os.link', side_effect=concurrent_link):
            result = download_registered_urls(
                self.connection, self.root, [self.entries[0][0]],
                runner=self.runner, media_probe=self.probe,
            )
        self.assertEqual(result['items'][0]['status'], 'failed')
        self.assertEqual(next((self.root/'data/inbox/batch').glob('*.mp4')).read_bytes(), b'other writer')
        self.assertNotEqual(self.connection.execute(
            'SELECT file_status FROM youtube_sources WHERE youtube_video_id=?', (self.entries[0][0],)
        ).fetchone()[0], 'staged')

    def test_one_download_failure_does_not_stop_next_url(self):
        def runner(command, **kwargs):
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0, stdout="test\n", stderr="")
            if command[-1].endswith("AbCdEf123_-"):
                return subprocess.CompletedProcess(command, 1, stdout="", stderr="not available")
            output_template = Path(command[command.index("-o") + 1])
            output_template.with_name("download.mp4").write_bytes(b"second")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        report = download_registered_urls(
            self.connection, self.root, [item[0] for item in self.entries],
            python_executable="python", runner=runner, media_probe=self.probe,
        )
        self.assertEqual([item["status"] for item in report["items"]], ["failed", "completed"])
        self.assertIn("not available", report["items"][0]["error_message"])

    def test_unapproved_url_is_not_sent_to_yt_dlp(self):
        set_rights_status(self.connection, self.entries[0][0], "unknown")
        report = download_registered_urls(
            self.connection, self.root, [self.entries[0][0]],
            python_executable="python", runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual(report["items"][0]["status"], "failed")
        self.assertEqual(report["items"][0]["error_type"], "PermissionError")
        self.assertEqual(len(self.commands), 1)

    def test_public_download_does_not_assert_rights(self):
        video_id = self.entries[0][0]
        set_rights_status(self.connection, video_id, 'unknown')
        report = download_registered_urls(
            self.connection, self.root, [video_id], public_access=True,
            runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual(report['items'][0]['status'], 'completed')
        self.assertEqual(self.connection.execute(
            'SELECT rights_status FROM youtube_sources WHERE youtube_video_id=?', (video_id,)
        ).fetchone()[0], 'unknown')

    def test_public_download_preserves_explicit_block(self):
        video_id = self.entries[0][0]
        set_rights_status(self.connection, video_id, 'blocked')
        report = download_registered_urls(
            self.connection, self.root, [video_id], public_access=True,
            runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual(report['items'][0]['status'], 'failed')
        self.assertEqual(len(self.commands), 1)

    def test_missing_yt_dlp_is_reported_for_every_url(self):
        def missing(command, **kwargs):
            raise FileNotFoundError("yt-dlp missing")

        report = download_registered_urls(
            self.connection, self.root, [item[0] for item in self.entries],
            python_executable="python", runner=missing, media_probe=self.probe,
        )
        self.assertEqual([item["status"] for item in report["items"]], ["failed", "failed"])
        self.assertTrue(all("unavailable" in item["error_message"] for item in report["items"]))

    def test_target_counts_only_new_successes_and_reports_progress(self):
        third = ("QwErTy456_-", "https://www.youtube.com/watch?v=QwErTy456_-")
        register_urls(self.connection, [third])
        set_rights_status(self.connection, third[0], "approved")
        progress = []

        first = download_registered_urls(
            self.connection, self.root, [self.entries[0][0]],
            python_executable="python", runner=self.runner, media_probe=self.probe,
        )
        self.assertEqual(first["items"][0]["status"], "completed")
        report = download_registered_urls(
            self.connection, self.root,
            [self.entries[0][0], self.entries[1][0], third[0]],
            python_executable="python", runner=self.runner, media_probe=self.probe,
            max_new_successes=1,
            progress=lambda completed, target: progress.append((completed, target)),
        )

        self.assertEqual([item["status"] for item in report["items"]],
                         ["skipped_existing", "completed"])
        self.assertEqual(progress, [(0, 1), (1, 1)])
        self.assertEqual(
            self.connection.execute(
                "SELECT file_status FROM youtube_sources WHERE youtube_video_id=?", (third[0],)
            ).fetchone()[0],
            "missing",
        )

    def test_download_format_respects_profile_and_height_override(self):
        import os
        from unittest.mock import patch
        from emolabel2.youtube.download import _download_format
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EMOLABEL_YT_MAX_HEIGHT", None)
            os.environ.pop("EMOLABEL_PERF_PROFILE", None)
            self.assertEqual(_download_format(), "bv*+ba/b")
        with patch.dict(os.environ, {"EMOLABEL_PERF_PROFILE": "fast"}, clear=False):
            os.environ.pop("EMOLABEL_YT_MAX_HEIGHT", None)
            fmt = _download_format()
            self.assertIn("height<=720", fmt)
            self.assertIn("width<=720", fmt)
            self.assertIn("avc1", fmt)
        with patch.dict(os.environ, {"EMOLABEL_YT_MAX_HEIGHT": "480"}, clear=False):
            self.assertIn("height<=480", _download_format())
        with patch.dict(os.environ, {"EMOLABEL_YT_MAX_HEIGHT": "99999"}, clear=False):
            self.assertEqual(_download_format(), "bv*+ba/b")


if __name__ == "__main__":
    unittest.main()
