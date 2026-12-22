from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from emolabel2.storage import open_database, initialize_schema
from emolabel2.youtube.intake import register_urls
from emolabel2.youtube.preview import preview_channel
from emolabel2.intake.hashing import sha256_file


class ChannelPreviewTests(unittest.TestCase):
    def test_preview_repeated_channel_and_shortage_without_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);clip=root/'existing.mp4';clip.write_bytes(b'synthetic')
            db=open_database(':memory:')
            try:
                initialize_schema(db)
                vid='AbCdEf123_-'
                register_urls(db,[(vid,'https://www.youtube.com/watch?v='+vid)])
                with db:
                    db.execute("UPDATE youtube_sources SET file_status='staged',local_path=?,file_hash=? WHERE youtube_video_id=?",('existing.mp4',sha256_file(clip),vid))
                before=list(db.iterdump())
                result={'items':[{},{}],'short_candidates':[{'youtube_video_id':vid},{'youtube_video_id':'ZyXwVu987_-'}]}
                discover=Mock(return_value=result)
                for _ in range(2):
                    report=preview_channel(db,root,'@synthetic','test-key',50,discover=discover)
                    self.assertEqual(report['new_candidates'],1)
                    self.assertEqual(report['downloaded_verified'],1)
                    self.assertEqual(report['requested'],50)
                self.assertEqual(before,list(db.iterdump()))
                clip.write_bytes(b'changed')
                report=preview_channel(db,root,'@synthetic','test-key',50,discover=discover)
                self.assertEqual(report['local_file_needs_attention'],1)
            finally:db.close()

    def test_invalid_input_never_calls_discovery(self):
        discover=Mock()
        with self.assertRaises(ValueError):
            preview_channel(None,Path('.'),'not a channel','test',10,discover=discover)
        discover.assert_not_called()
