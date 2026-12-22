import shutil
import subprocess
import unittest
from unittest.mock import patch

import test_stt_selector_emotion as fixtures
from emolabel2.domain import CandidateRecord
from emolabel2.intake.hashing import sha256_file
from emolabel2.pipeline import run_automatic_pipeline
from emolabel2.selector.boundaries import align
from emolabel2.scene.policy import SceneDecision, SceneTransition
from emolabel2.storage import insert_candidate
from emolabel2.stt.whisper_local import SttResult, SttSegment, SttWord
from emolabel2.vad.segments import SpeechSegment


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.initial = SceneDecision(8200, 11400, "accepted")
        self.speech = [SpeechSegment(8300, 11200)]
        self.words = [(7900, 8600), (9200, 11300)]

    def test_video_end_and_start_extension(self):
        d = align(self.initial, self.words, self.speech, [], 11400)
        self.assertEqual((d.start_ms, d.end_ms), (7900, 11400))
        self.assertEqual(d.reason, "word_boundary_adjusted")

    def test_both_sides_and_three_seconds(self):
        d = align(SceneDecision(1000, 4000, "accepted"), [(750, 1200), (3700, 4300)], [], [], 5000)
        self.assertEqual((d.start_ms, d.end_ms), (750, 4300))

    def test_never_cross_transition_or_touch_rejected(self):
        for kind in ("hard_cut", "fade"):
            d = align(self.initial, self.words, self.speech, [SceneTransition(8000, kind, "test")], 11400)
            self.assertEqual(d.start_ms, 8200)
            self.assertEqual(d.reason, "word_boundary_blocked_scene")
        rejected = SceneDecision(8200, 11400, "rejected", "scene_cut_inside_speech")
        self.assertIs(align(rejected, self.words, self.speech, [], 11400), rejected)

    def test_cannot_merge_neighbor_or_overrun_source(self):
        d = align(self.initial, self.words, self.speech+[SpeechSegment(7100, 8100)], [], 11400)
        self.assertEqual(d.reason, "word_boundary_blocked_adjacent_speech")
        d = align(self.initial, [(11000, 11600)], self.speech, [], 11400)
        self.assertEqual(d.reason, "word_boundary_blocked_video")

    def test_twelve_seconds_trim_only_unused_padding(self):
        d = SceneDecision(1000, 13000, "accepted")
        words = [(800, 1200), (12400, 12800)]
        result = align(d, words, [SpeechSegment(1000, 12700)], [], 14000)
        self.assertEqual((result.start_ms, result.end_ms), (800, 12800))
        blocked = align(d, words, [SpeechSegment(1000, 13000)], [], 14000)
        self.assertEqual(blocked.reason, "word_boundary_blocked_duration")

    def test_no_cut_preserves_original(self):
        self.assertIs(align(self.initial, [(8150, 8900)], self.speech, [], 11400), self.initial)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.SttSelectorEmotionTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.db, self.root = fixture.connection, fixture.root
        (self.root / "data/candidates").mkdir()
        (self.root / "data/work").mkdir()
        self.old = self.root / "data/candidates/c1.mp4"
        self.old.write_bytes(b"prior candidate")
        with self.db:
            self.db.execute("UPDATE candidates SET file_hash=?,transcript='human' WHERE candidate_id='c1'",
                            (sha256_file(self.old),))

    def run_case(self, transitions=()):
        stt = SttResult((SttSegment(800, 5200, "테스트 발화.",
            (SttWord(800, 1200, "테스트"), SttWord(4700, 5200, "발화."))),))
        with patch("emolabel2.vad.pipeline.detect_speech", return_value=[SpeechSegment(1000,5000)]), \
             patch("emolabel2.vad.pipeline.detect_scene_transitions", return_value=list(transitions)), \
             patch("emolabel2.stt.faster.identity", return_value="mock"), \
             patch("emolabel2.stt.whisper_local.transcribe_with_whisper", return_value=stt) as transcriber, \
             patch("emolabel2.quality.assess_video"):
            result = run_automatic_pipeline(self.db, self.root, video_id="v1", extract_only=True, device="cpu")
            transcriber.assert_called_once()
            return result

    def test_corrected_interval_reaches_extractor_and_preserves_old(self):
        def extract(db, root, *, candidate_id, video_id, start_s, end_s, run_id, **kwargs):
            self.assertEqual((start_s, end_s), (.8, 5.2))
            self.assertEqual(db.execute("SELECT count(*) FROM stt_words").fetchone()[0], 2)
            path = "data/candidates/new.mp4"
            (root / path).write_bytes(b"new synthetic candidate")
            insert_candidate(db, CandidateRecord(candidate_id, video_id, 800, 5200),
                             clip_path=path, file_hash=sha256_file(root / path))
            with db:
                db.execute("INSERT INTO candidate_run_links(run_id,candidate_id) VALUES (?,?)",
                           (run_id,candidate_id))
        with patch("emolabel2.vad.pipeline.extract_registered_clip", side_effect=extract) as cutter, \
             patch("emolabel2.handoff.verify") as verify:
            result = self.run_case()
            cutter.assert_called_once()
            self.assertEqual(verify.call_args.args[1],4400)
            self.assertEqual(len(result["files"]),1)
        self.assertEqual(tuple(self.db.execute("SELECT start_ms,end_ms,transcript FROM candidates WHERE candidate_id='c1'").fetchone()),(1000,5000,"human"))
        self.assertEqual(self.old.read_bytes(),b"prior candidate")

    def test_scene_block_stays_deferred(self):
        result = self.run_case([SceneTransition(900,"fade","test")])
        self.assertFalse(result["files"])
        self.assertEqual(self.db.execute("SELECT reason FROM clip_selection_decisions").fetchone()[0],"word_boundary_cut")
        self.assertEqual(self.db.execute("SELECT reason FROM scene_candidate_decisions").fetchone()[0],"word_boundary_blocked_scene")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_adjusted_real_mp4_and_repeat(self):
        path = self.root / "data/inbox/source.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=s=64x64:r=25",
                        "-f","lavfi","-i","sine=frequency=440","-t","10","-c:v","mpeg4",
                        "-c:a","aac",str(path)], check=True, timeout=45)
        with self.db:
            self.db.execute("UPDATE videos SET local_path=?,file_hash=?",("data/inbox/source.mp4",sha256_file(path)))
        first = self.run_case()
        self.assertEqual(len(first["files"]),1)
        self.assertEqual(first["files"],self.run_case()["files"])
        self.assertEqual(len(list((self.root/"data/team_mp4").glob("*.mp4"))),1)
