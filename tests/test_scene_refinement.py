"""Offline scene and word-boundary regressions. No research data or downloads."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from emolabel2.scene.detect import SceneConfig, _camera_motion, _consistent_motion, detect_scene_transitions
from emolabel2.scene.policy import SceneTransition, ScenePolicyMode, evaluate_scene_policy
from emolabel2.vad.segments import CandidateProposal, SpeechSegment


def decide(interval, speech, cuts, words=(), padded=False, end=12000):
    return evaluate_scene_policy(
        CandidateProposal(*interval, True, "short_speech_padded" if padded else ""),
        [SpeechSegment(*s) for s in speech],
        [SceneTransition(t, "hard_cut", "synthetic") for t in cuts],
        mode=ScenePolicyMode.STRICT, words=words, video_end_ms=end)


class RefinementTests(unittest.TestCase):
    def test_separate_intact_utterance_survives(self):
        items = decide((0,9000), [(0,3500),(4300,9000)], [1500,4000,4000])
        self.assertEqual([(d.start_ms,d.end_ms,d.status) for d in items],
                         [(0,4000,"rejected"),(4000,9000,"accepted")])

    def test_word_bridges_vad_gap(self):
        items = decide((0,8000), [(0,3900),(4100,8000)], [4000], [(3800,4200)])
        self.assertEqual([d.reason for d in items], ["scene_cut_inside_speech"])

    def test_split_guard_uses_only_silence(self):
        a,b=decide((0,8000), [(0,3800),(4200,8000)], [4000], [(3800,3980),(4170,4400)])
        self.assertEqual((a.end_ms,b.start_ms),(3980,4060))

    def test_no_margin_at_three_seconds(self):
        a,b=decide((0,6000), [(0,2850),(3150,6000)], [3000], [(0,2800),(3200,6000)])
        self.assertEqual((a.end_ms,b.start_ms),(3000,3000))

    def test_shift_padding_at_left_and_right(self):
        for cut, expected in [(1250,(1250,4250)),(3950,(950,3950))]:
            kept=[d for d in decide((1000,4200),[(1300,3900)],[cut],padded=True)
                  if d.status=="accepted"]
            self.assertEqual([(d.start_ms,d.end_ms) for d in kept],[expected])
            self.assertEqual(kept[0].reason,"scene_padding_rebalanced")

    def test_padding_respects_adjacent_word_speech_cut_and_video_end(self):
        for speech,words,cuts,end in [
            ([],[(4230,5100)],[1250],6000),
            ([(4230,5100)],[],[1250],6000),
            ([],[],[1250,4230],6000),
            ([],[],[1250],4240)]:
            items=decide((1000,4200),[(1300,3900)]+speech,cuts,words,True,end)
            self.assertTrue(all(d.status=="rejected" for d in items))

    def test_ambiguous_motion_keeps_cut(self):
        self.assertTrue(_consistent_motion(35,[6]*9,[23]*9,True))
        for residuals,contrast,moved in [([6]*9,[3]*9,True),([6]*8+[29],[23]*9,True),
                                         ([6]*9,[23]*9,False),([15]*9,[23]*9,True)]:
            self.assertFalse(_consistent_motion(35,residuals,contrast,moved))

    def test_single_pass_records_final_fade_and_close_cut_after_motion(self):
        class Frame(int):
            seconds=property(lambda self: int(self)/25)
            frame_num=property(int)
            def __sub__(self,other):
                return Frame(int(self)-int(other))

        class Hard:
            def __init__(self,**kwargs): pass
            def process_frame(self,t,img):
                return [Frame(t-2)] if t in (22,26) else []

        class Fade:
            def __init__(self,**kwargs): pass
            def process_frame(self,t,img): return [Frame(50)] if t==50 else []
            def post_process(self,t): return [Frame(80)]

        calls=[]
        class Manager:
            def __init__(self): self.detectors=[]
            def add_detector(self,d): self.detectors.append(d)
            def detect_scenes(self,video,show_progress):
                calls.append(video)
                for i in range(100):
                    for d in self.detectors:
                        d.process_frame(Frame(i),i)
                self.detectors[1].post_process(Frame(99))
                return 100

        fake=SimpleNamespace(AdaptiveDetector=Hard,ThresholdDetector=Fade,
                             SceneManager=Manager,open_video=nullcontext)
        with patch.dict(sys.modules,scenedetect=fake,cv2=SimpleNamespace(error=RuntimeError)), \
             patch("emolabel2.scene.detect._camera_motion",side_effect=[True,False]) as check:
            found=detect_scene_transitions(Path("fake.mp4"),SceneConfig())
        self.assertEqual(calls,["fake.mp4"])
        self.assertEqual([x.args[:2] for x in check.call_args_list],[(19,20),(23,24)])
        self.assertEqual([(t.time_ms,t.transition_type) for t in found],
                         [(960,"hard_cut"),(2000,"fade"),(3200,"fade")])

    def test_warning_penalty_scoped_to_current_run(self):
        from test_stt_selector_emotion import SttSelectorEmotionTests
        from emolabel2.analytics.runtime import create_run
        from emolabel2.selector.smart import select_candidates
        from emolabel2.stt.whisper_local import run_stt_analysis, WhisperConfig
        f = SttSelectorEmotionTests()
        f.setUp()
        self.addCleanup(f.tearDown)
        db = f.connection
        create_run(db,run_id="other",video_id="v1",test_case_id="old",
                   workflow_mode="automated",started_at="now")
        db.executescript("""
            INSERT INTO vad_proposals(analysis_id,sequence_no,start_ms,end_ms,accepted)
                VALUES (1,0,1000,5000,1);
            INSERT INTO scene_analyses(run_id,video_id,vad_analysis_id,library_version,policy_mode,
                config_json,hard_cut_count,fade_count,transition_count,pre_candidate_count,
                post_candidate_count,scene_rejected_count,created_at)
                VALUES ('r1','v1',1,'test','warn','{}',1,0,1,1,1,0,'now');
            INSERT INTO scene_candidate_decisions(scene_analysis_id,vad_proposal_id,sequence_no,
                original_start_ms,original_end_ms,adjusted_start_ms,adjusted_end_ms,decision_status,
                transition_count,candidate_id) VALUES(1,1,0,1000,5000,1000,5000,'warning',1,'c1');
            INSERT INTO candidate_run_links(run_id,candidate_id) VALUES('other','c1');
        """)
        for run,expected in (("r1",.9),("other",1.0)):
            analysis=run_stt_analysis(db,f.root,run_id=run,video_id="v1",
                                      config=WhisperConfig(),transcriber=f.mock_transcriber)
            select_candidates(db,run_id=run,stt_analysis_id=analysis)
            score=db.execute("SELECT score FROM clip_selection_decisions WHERE run_id=?",(run,)).fetchone()
            self.assertAlmostEqual(score[0],expected)

    def test_real_opencv_pan_zoom_and_unrelated_frames(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV and NumPy required")
        rng=np.random.default_rng(43)
        source=rng.integers(0,256,(120,160,3),dtype=np.uint8)
        self.assertTrue(_camera_motion(source,np.roll(source,10,axis=1),cv2))
        zoom=cv2.resize(source,(173,130))[5:125,6:166]
        self.assertTrue(_camera_motion(source,zoom,cv2))
        self.assertFalse(_camera_motion(source,rng.permutation(source),cv2))
        self.assertFalse(_camera_motion(source,np.zeros_like(source),cv2))
