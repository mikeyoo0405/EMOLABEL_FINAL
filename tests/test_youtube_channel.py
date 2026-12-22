import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from emolabel2.storage import initialize_schema, open_database
from emolabel2.youtube.channel import (
    discover_channel_videos, normalize_channel_reference, parse_iso_duration,
)
from emolabel2.web.service import run_channel_workflow


CHANNEL_ID = "UC" + "A" * 22


class YouTubeChannelTests(unittest.TestCase):
    def setUp(self):
        self.connection = open_database(":memory:")
        initialize_schema(self.connection)
        self.calls = []

    def tearDown(self):
        self.connection.close()

    def requester(self, resource, params, api_key):
        self.calls.append((resource, params, api_key))
        if resource == "channels":
            return {"items": [{"id": CHANNEL_ID, "snippet": {"title": "Synthetic Channel",
                    "customUrl": "@synthetic"}, "contentDetails": {
                    "relatedPlaylists": {"uploads": "UU" + "A" * 22}}}]}
        if resource == "playlistItems":
            return {"items": [
                {"snippet": {"title": "short"}, "contentDetails": {
                    "videoId": "AbCdEf123_-", "videoPublishedAt": "2026-01-01T00:00:00Z"}},
                {"snippet": {"title": "long"}, "contentDetails": {
                    "videoId": "ZyXwVu987_-", "videoPublishedAt": "2026-01-02T00:00:00Z"}},
            ]}
        if resource == "videos":
            return {"items": [
                {"id": "AbCdEf123_-", "contentDetails": {"duration": "PT59S"}, "snippet": {}},
                {"id": "ZyXwVu987_-", "contentDetails": {"duration": "PT3M1S"}, "snippet": {}},
            ]}
        raise AssertionError(resource)

    def test_channel_reference_supports_handle_and_channel_url(self):
        self.assertEqual(normalize_channel_reference("@synthetic"), ("handle", "@synthetic"))
        self.assertEqual(normalize_channel_reference(
            f"https://www.youtube.com/channel/{CHANNEL_ID}"
        ), ("id", CHANNEL_ID))

    def test_iso_duration_parser(self):
        self.assertEqual(parse_iso_duration("PT1H2M3.5S"), 3723.5)
        self.assertEqual(parse_iso_duration("P1DT1S"), 86401)

    def test_tab_urls_reuse_resolved_channel_id(self):
        discover_channel_videos(self.connection,'https://youtube.com/@synthetic/shorts','secret',requester=self.requester)
        discover_channel_videos(self.connection,'https://youtube.com/@SYNTHETIC/videos?view=0','secret',requester=self.requester)
        self.assertEqual(self.connection.execute('SELECT count(*) FROM youtube_channels').fetchone()[0],1)
        channel_calls=[call for call in self.calls if call[0]=='channels']
        self.assertEqual([call[1]['forHandle'] for call in channel_calls],['@synthetic','@synthetic'])

    def test_discovers_duration_candidates_and_only_returns_new_on_rerun(self):
        first = discover_channel_videos(
            self.connection, "@synthetic", "secret", requester=self.requester,
        )
        second = discover_channel_videos(
            self.connection, "@synthetic", "secret", requester=self.requester,
        )
        self.assertEqual([item["youtube_video_id"] for item in first["new_short_candidates"]],
                         ["AbCdEf123_-"])
        self.assertEqual(second["new_short_candidates"], [])
        self.assertEqual(len(first["items"]), 2)
        self.assertTrue(first["items"][0]["is_short_candidate"])
        self.assertFalse(first["items"][1]["is_short_candidate"])
        self.assertTrue(all(call[2] == "secret" for call in self.calls))

    def test_video_detail_failure_is_recorded_without_inserting_unknown_duration(self):
        def requester(resource, params, api_key):
            if resource == "videos":
                raise OSError("quota or network failure")
            return self.requester(resource, params, api_key)

        report = discover_channel_videos(
            self.connection, "@synthetic", "secret", requester=requester,
        )
        self.assertEqual(len(report["failures"]), 2)
        self.assertEqual(report["items"], [])

    def test_channel_target_counts_only_successful_new_downloads(self):
        ids = ["AbCdEf123_-", "ZyXwVu987_-", "QwErTy456_-", "MnBvCx654_-"]
        discovery = {"channel_title": "Synthetic", "items": [], "failures": [],
                     "new_short_candidates": [], "short_candidates": [
                         {"youtube_video_id": value, "title": value} for value in ids
                     ]}
        statuses = iter(("completed", "failed", "completed", "completed"))
        calls = []

        def download(connection, root, video_ids, *, max_new_successes=None, progress=None, public_access=False, item_callback=None):
            items = []
            completed = 0
            for video_id in video_ids:
                if max_new_successes is not None and completed >= max_new_successes:
                    break
                calls.append(video_id)
                status = next(statuses)
                item = {"youtube_video_id": video_id, "status": status}
                if status == "completed":
                    completed += 1
                    item["output_path"] = f"data/inbox/batch/{video_id}.mp4"
                items.append(item)
                if progress is not None:
                    progress(completed, max_new_successes)
            return {"items": items}

        payload = {"channel": "@synthetic", "target_count": 3, "max_videos": 100,
                   "short_max_seconds": 180, "batch_id": "target-three",
                   "rights_basis": "test", "allowed_use": "test"}
        with patch("emolabel2.web.service.discover_channel_videos", return_value=discovery), \
             patch("emolabel2.web.service.download_registered_urls", side_effect=download), \
             patch("emolabel2.web.service._run_downloaded_batch", return_value={"ok": True}):
            run_channel_workflow(self.connection, Path("."), payload, "secret")
        self.assertEqual(calls, ids)


if __name__ == "__main__":
    unittest.main()
