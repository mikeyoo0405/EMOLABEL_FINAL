from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from emolabel2.selector.shot_retry import Evidence, proposals, verify_window
from emolabel2.stt.whisper_local import SttResult, SttSegment, SttWord
from emolabel2.pipeline import run_automatic_pipeline
from emolabel2.vad.segments import SpeechSegment
from emolabel2.storage import insert_candidate
from emolabel2.domain import CandidateRecord
from emolabel2.intake.hashing import sha256_file
import test_stt_selector_emotion as fixtures


def result(offset=0, text='오늘 날씨예요', uncertain=False):
    return SttResult((SttSegment(offset+200,offset+2800,text,
        (SttWord(offset+200,offset+1200,'오늘',.9),SttWord(offset+1200,offset+2800,'날씨예요',.9)),
        uncertain=uncertain),))


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.data=Evidence(((2000,4600),),(),8000,(),())
        self.win=(1800,4800,'오늘날씨예요',2600)

    def check(self,first,second):
        with patch('emolabel2.selector.shot_retry.transcribe',side_effect=[first,second]):
            return verify_window(None,None,None,None,self.data,self.win)

    def test_two_different_contexts_agree(self):
        self.assertEqual(self.check(result(800),result())[0],'verified')

    def test_mismatch_and_uncertainty(self):
        self.assertEqual(self.check(result(800),result(text='다른 대사'))[0],'transcript_mismatch')
        self.assertEqual(self.check(result(800),result(uncertain=True))[0],'weak_asr')

    def test_never_cut_word_at_context_edge(self):
        self.assertEqual(self.check(result(400),result())[0],'context_word_cut')

    def test_two_turns(self):
        self.assertEqual(self.check(result(800),SttResult(result().segments*2))[0],'ambiguous_turn')

    def test_protection_and_scene(self):
        self.assertEqual(proposals(self.data)[0][0][:2],(1800,4800))
        for cuts,protected in [((3000,),()),((),((1700,2100),))]:
            info=Evidence(self.data.voice,cuts,8000,(),protected)
            self.assertFalse(proposals(info)[0])

    def test_do_not_join_across_long_pause(self):
        self.assertFalse(proposals(Evidence(((1000,2350),(2800,4100)),(),6000,(),()))[0])

    def test_one_failed_video_keeps_diagnostic(self):
        self.run_pipeline(fail=True)

    def test_transfer_verified_audio_only(self):
        self.run_pipeline(fail=False)

    def run_pipeline(self,fail):
        f=fixtures.SttSelectorEmotionTests()
        f.setUp()
        self.addCleanup(f.tearDown)
        db=f.connection
        (f.root/'data/candidates').mkdir()
        (f.root/'data/work').mkdir()
        # Simulate a segment missed before extraction to exercise the retry only.
        def cut(db,root,*,candidate_id,video_id,start_s,end_s,run_id,**kwargs):
            self.assertEqual((start_s,end_s),(1.8,4.8))
            target=Path('data/candidates/new.mp4')
            (root/target).write_bytes(b'synthetic')
            insert_candidate(db,CandidateRecord(candidate_id,video_id,1800,4800),
                clip_path=target.as_posix(),file_hash=sha256_file(root/target))
            with db:
                db.execute('INSERT INTO candidate_run_links VALUES(?,?)',(run_id,candidate_id))
        with (patch('emolabel2.vad.pipeline.detect_speech',return_value=[SpeechSegment(2000,4600)]),
              patch('emolabel2.vad.pipeline.build_proposals',return_value=[]),
              patch('emolabel2.vad.pipeline.detect_scene_transitions',return_value=[]),
              patch('emolabel2.stt.faster.identity',return_value='mock'),
              patch('emolabel2.stt.whisper_local.transcribe_with_whisper',return_value=SttResult(())),
              patch('emolabel2.selector.shot_retry.transcribe',
                    side_effect=RuntimeError('offline') if fail else [result(800),result()]),
              patch('emolabel2.vad.pipeline.extract_registered_clip',side_effect=cut) as cutter,
              patch('emolabel2.quality.assess_video'),patch('emolabel2.handoff.verify')):
            final=run_automatic_pipeline(db,f.root,video_id='v1',device='cpu',extract_only=True)
        row=db.execute('SELECT reason FROM shot_retry_log').fetchone()
        self.assertEqual(row[0],'retry_error:RuntimeError' if fail else 'verified')
        self.assertEqual(len(final['files']),int(not fail))
        if not fail:
            self.assertEqual(tuple(db.execute("SELECT transcript,reason FROM clip_selection_decisions WHERE decision_status='selected'").fetchone()),
                             ('오늘 날씨예요','shot_asr_verified'))
        self.assertEqual(db.execute('SELECT count(*) FROM reviews').fetchone()[0],0)
