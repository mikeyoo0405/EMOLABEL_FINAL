import unittest
from unittest.mock import patch
from pathlib import Path
import shutil
import subprocess

import test_stt_selector_emotion as fixtures
from emolabel2.domain import CandidateRecord
from emolabel2.storage import insert_candidate
from emolabel2.intake.hashing import sha256_file
from emolabel2.pipeline import run_automatic_pipeline
from emolabel2.selector.recovery import Utterance, windows
from emolabel2.selector.boundaries import align
from emolabel2.scene.policy import SceneDecision
from emolabel2.vad.segments import SpeechSegment
from emolabel2.stt.whisper_local import SttResult, SttSegment, SttWord
from emolabel2.handoff import deliver


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.words=((7000,8000),(8000,9250))
        self.seg=Utterance(7000,9250,True,self.words)
        self.voice=[(7000,9250)]

    def test_short_at_end_uses_available_silence(self):
        self.assertEqual(windows([self.seg],self.voice,[],9300),[(6300,9300)])

    def test_scene_other_voice_and_review_block_padding(self):
        for speech,cuts,protected in [(self.voice,[6500],[]),
            (self.voice+[(6200,6600)],[],[]),(self.voice,[],[(6400,9500)])]:
            self.assertEqual(windows([self.seg],speech,cuts,9300,protected),[])

    def test_weak_or_cut_speech_never_forced(self):
        for speech,cuts in [([],[]), ([(7200,8100)],[]), (self.voice,[8200]),
                             ([(6900,7900),(8300,9400)],[])]:
            self.assertFalse(windows([self.seg],speech,cuts,10000))
        self.assertFalse(windows([Utterance(7000,9250,False,self.words)],self.voice,[],10000))

    def test_never_stitch_short_turns(self):
        other=Utterance(9500,10400,True,((9500,9800),(9800,10400)))
        self.assertEqual(windows([self.seg,other],self.voice+[(9500,10400)],[],12000),
                         [(6500,9500)])

    def test_never_expand_into_previous_turn_to_reach_three_seconds(self):
        d=align(SceneDecision(1000,4000,"accepted"),[(720,1150),(1310,3900)],
                [SpeechSegment(1300,3980)],[],6000)
        self.assertEqual(d.reason,"word_boundary_blocked_adjacent_speech")
        self.assertEqual((d.start_ms,d.end_ms),(1000,4000))

    def test_trim_neighboring_word_in_silent_padding(self):
        d=align(SceneDecision(1000,4200,"accepted"),[(720,1150),(1310,4050)],
                [SpeechSegment(1300,4080)],[],6000)
        self.assertEqual((d.start_ms,d.end_ms),(1150,4200))


class PipelineRecoveryTests(unittest.TestCase):
    def setUp(self):
        f=fixtures.SttSelectorEmotionTests()
        f.setUp()
        self.addCleanup(f.tearDown)
        self.db,self.root=f.connection,f.root
        (self.root/"data/candidates").mkdir()
        (self.root/"data/work").mkdir()
        self.stt=SttResult((SttSegment(7000,9250,"오늘 날씨예요.",
            (SttWord(7000,8000,"오늘"),SttWord(8000,9250,"날씨예요."))),))
        for name,value in [("vad.pipeline.detect_speech",[SpeechSegment(7000,9250)]),
            ("vad.pipeline.detect_scene_transitions",[]),("stt.faster.identity","fixture"),
            ("stt.whisper_local.transcribe_with_whisper",self.stt),("quality.assess_video",None)]:
            mock=patch("emolabel2."+name,return_value=value)
            obj=mock.start()
            self.addCleanup(mock.stop)
            if name.endswith("whisper"):
                self.transcriber=obj

    def run_extract(self):
        return run_automatic_pipeline(self.db,self.root,video_id="v1",device="cpu",extract_only=True)

    def test_recovered_once_through_selector_and_handoff(self):
        def extract(db,root,*,candidate_id,video_id,start_s,end_s,run_id,**kwargs):
            self.assertEqual((start_s,end_s),(6.625,9.625))
            path=Path("data/candidates/recovered.mp4")
            (root/path).write_bytes(b"fixture")
            insert_candidate(db,CandidateRecord(candidate_id,video_id,6625,9625),
                             clip_path=path.as_posix(),file_hash=sha256_file(root/path))
            with db:
                db.execute("INSERT INTO candidate_run_links VALUES (?,?)",(run_id,candidate_id))
        with patch("emolabel2.vad.pipeline.extract_registered_clip",side_effect=extract) as cut, \
             patch("emolabel2.handoff.verify"):
            result=self.run_extract()
        self.transcriber.assert_called_once()
        cut.assert_called_once()
        self.assertEqual(len(result["files"]),1)
        self.assertEqual(self.db.execute("SELECT reason FROM clip_selection_decisions").fetchone()[0],
                         "stt_vad_recovered")
        self.assertEqual(self.db.execute("SELECT reason FROM vad_padding_decisions").fetchone()[0],
                         "padding_limit_exceeded")

    def test_segment_tail_in_padding_does_not_pull_in_previous_dialogue(self):
        from emolabel2.stt.whisper_local import run_stt_analysis,WhisperConfig
        from emolabel2.stt.faster import DIRECTORY
        from emolabel2.selector.smart import select_candidates
        prev=SttSegment(0,1100,"앞 대사",(SttWord(0,890,"앞 대사"),))
        current=SttSegment(1200,4900,"현재 대사",(SttWord(1200,4900,"현재 대사"),))
        sid=run_stt_analysis(self.db,self.root,run_id="r1",video_id="v1",
            config=WhisperConfig("turbo",DIRECTORY,"cpu"),
            transcriber=lambda *_:SttResult((prev,current)))
        self.assertEqual(select_candidates(self.db,run_id="r1",stt_analysis_id=sid),["c1"])
        self.assertEqual(self.db.execute("SELECT transcript FROM candidates WHERE candidate_id='c1'").fetchone()[0],
                         "현재 대사")

    def test_protect_human_review(self):
        with self.db:
            self.db.execute("UPDATE candidates SET start_ms=6600,end_ms=9600,transcript='검수 대사'")
            self.db.execute("INSERT INTO reviews VALUES ('c1','accepted','sad',1,'now','')")
        with patch("emolabel2.vad.pipeline.extract_registered_clip") as cut:
            self.assertFalse(self.run_extract()["files"])
            cut.assert_not_called()
        self.assertEqual(tuple(self.db.execute("SELECT transcript,gold_emotion FROM candidates JOIN reviews USING(candidate_id)").fetchone()),
                         ("검수 대사","sad"))

    def test_partial_handoff_keeps_verified_result(self):
        failed={}
        with patch("emolabel2.handoff.publish",side_effect=[Path("first.mp4"),ValueError("bad")]):
            insert_candidate(self.db,CandidateRecord("c2","v1",6000,9000),
                             clip_path="data/candidates/c2.mp4",file_hash="d"*64)
            files=deliver(self.db,self.root,"v1",["c1","c2"],failed=failed)
        self.assertEqual(files,{"c1":"first.mp4"})
        self.assertEqual(failed,{"c2":"ValueError"})

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg required")
    def test_real_recovery_mp4_and_repeat(self):
        path=self.root/"data/inbox/synthetic.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=s=96x96:r=25",
                        "-f","lavfi","-i","sine=frequency=240","-t","10","-c:v","mpeg4",
                        "-c:a","aac",str(path)],check=True,timeout=45)
        with self.db:
            self.db.execute("UPDATE videos SET local_path=?,file_hash=?",
                            ("data/inbox/synthetic.mp4",sha256_file(path)))
        first=self.run_extract()
        self.assertEqual(len(first["files"]),1)
        self.assertEqual(first["files"],self.run_extract()["files"])
