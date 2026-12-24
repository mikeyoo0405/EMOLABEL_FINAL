import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from emolabel2.domain import CandidateRecord, VideoRecord, RightsStatus, ReviewRecord, ReviewStatus, Emotion
from emolabel2.storage import open_database, initialize_schema, insert_video, insert_candidate
from emolabel2.intake.hashing import sha256_file
from emolabel2.quality import same_utterance, speech_coverage, face_summary, assess_video
from emolabel2.web.service import list_candidates
from emolabel2.review.service import record_review


class QualityRulesTests(unittest.TestCase):
    def test_identical_and_complete_padded_duplicates(self):
        self.assertTrue(same_utterance((0,3000),(0,3000),[]))
        self.assertTrue(same_utterance((0,3200),(100,3200),[(200,3000)]))

    def test_partial_overlap_or_cut_speech_is_kept(self):
        self.assertFalse(same_utterance((0,4000),(2500,6500),[(200,3500),(4000,6200)]))
        self.assertFalse(same_utterance((0,4000),(200,4200),[(100,4100)]))

    def test_adjacent_utterances_are_not_merged_or_called_same_speaker(self):
        # The second utterance may belong to a different speaker; no diarization claim.
        self.assertFalse(same_utterance((0,3000),(3100,6100),[(0,2800),(3200,6000)]))

    def test_three_and_twelve_second_boundaries(self):
        self.assertTrue(same_utterance((0,3000),(0,3000),[(100,2900)]))
        self.assertTrue(same_utterance((0,12000),(0,12000),[(100,11900)]))
        self.assertEqual(speech_coverage((0,3000),[(0,2000),(1000,3000)]),3000)

    def test_multiple_frames_not_one_false_positive(self):
        self.assertEqual(face_summary([0]*8)['status'],'none')
        self.assertEqual(face_summary([1]+[0]*7)['status'],'intermittent')
        self.assertEqual(face_summary([1]*8)['status'],'stable')
        result=face_summary([2]*8)
        self.assertEqual(result['multiple_frames'],8)
        self.assertFalse(result['speaker_verified'])
        self.assertEqual(face_summary([1])['status'],'unavailable')

    def test_long_speech_prefers_existing_silence_without_merging(self):
        from emolabel2.vad.segments import SpeechSegment, build_proposals
        proposals=build_proposals([SpeechSegment(0,18000)],speech_segments=[SpeechSegment(0,10000),SpeechSegment(10200,18000)])
        self.assertEqual(proposals[0].end_ms,10100)
        self.assertEqual(proposals[1].start_ms,10100)
        self.assertTrue(all(3000<=p.end_ms-p.start_ms<=12000 for p in proposals))


class QualityPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'data/candidates').mkdir(parents=True)
        (self.root/'data/inbox').mkdir(parents=True)
        source=self.root/'data/inbox/source.mp4';source.write_bytes(b'synthetic source')
        self.model=self.root/'synthetic.onnx';self.model.write_bytes(b'mocked model')
        self.env=patch.dict(os.environ,{'EMOLABEL_YUNET_MODEL':str(self.model)});self.env.start();self.addCleanup(self.env.stop)
        self.db=open_database(':memory:');self.addCleanup(self.db.close);initialize_schema(self.db)
        insert_video(self.db,VideoRecord('v','data/inbox/source.mp4',sha256_file(source),'synthetic',RightsStatus.APPROVED_RESEARCH,'test','test',12,'now'))
        for cid,start,end in [('a',0,3000),('b',3000,6000)]:
            clip=self.root/f'data/candidates/{cid}.mp4';clip.write_bytes(cid.encode())
            insert_candidate(self.db,CandidateRecord(cid,'v',start,end,transcript='합성 대사'),clip_path=str(clip.relative_to(self.root)),file_hash=sha256_file(clip))

    def test_analysis_cached_and_labels_preserved(self):
        record_review(self.db,ReviewRecord('a',ReviewStatus.ACCEPTED,Emotion.SAD,0,'now'))
        before=[tuple(r) for r in self.db.execute('SELECT * FROM reviews')]
        detector=Mock(return_value=face_summary([1]*8))
        assess_video(self.db,self.root,'v',detector=detector)
        assess_video(self.db,self.root,'v',detector=detector)
        self.assertEqual(detector.call_count,2)
        self.assertEqual(before,[tuple(r) for r in self.db.execute('SELECT * FROM reviews')])
        self.assertEqual(self.db.execute('SELECT count(*) FROM candidate_quality').fetchone()[0],2)

    def test_text_failure_is_recorded_without_fabricated_prediction(self):
        from emolabel2.emotion.ollama import prelabel_candidates, OllamaUnavailableError
        from emolabel2.analytics.runtime import RunTimer
        classifier=Mock(side_effect=OllamaUnavailableError('synthetic connection failure'))
        with RunTimer(self.db,run_id='text-failed',video_id='v',test_case_id='synthetic',workflow_mode='automated'):
            with self.assertRaises(OllamaUnavailableError):
                prelabel_candidates(self.db,run_id='text-failed',candidate_ids=['a'],model='mock',classifier=classifier)
        row=list_candidates(self.db)[0]
        self.assertEqual(row['text_emotion_attempt_status'],'failed')
        self.assertIsNone(row['predicted_emotion'])
        self.assertIsNone(row['gold_emotion'])
        self.assertEqual(classifier.call_count,2)

    def test_face_failure_does_not_remove_candidates(self):
        assess_video(self.db,self.root,'v',detector=Mock(side_effect=RuntimeError('synthetic decode failure')))
        self.assertEqual(self.db.execute("SELECT count(*) FROM candidate_quality WHERE face_status='failed'").fetchone()[0],2)
        self.assertEqual(self.db.execute('SELECT count(*) FROM candidates').fetchone()[0],2)

    def test_face_failure_can_be_retried_without_recomputing_success(self):
        assess_video(self.db,self.root,'v',detector=Mock(side_effect=RuntimeError('decode')))
        detector=Mock(return_value=face_summary([1]*8))
        assess_video(self.db,self.root,'v',detector=detector,retry_failed=True)
        assess_video(self.db,self.root,'v',detector=detector,retry_failed=True)
        self.assertEqual(detector.call_count,2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM candidate_quality WHERE face_status='stable'").fetchone()[0],2)

    def test_zero_vad_evidence_is_distinct_from_missing_analysis(self):
        detector=Mock(return_value=face_summary([1]*8))
        assess_video(self.db,self.root,'v',detector=detector)
        self.assertIsNone(json.loads(self.db.execute("SELECT evidence_json FROM candidate_quality WHERE candidate_id='a'").fetchone()[0])['speech_ms'])
        from emolabel2.analytics.runtime import RunTimer
        with RunTimer(self.db,run_id='zero-vad',video_id='v',test_case_id='synthetic',workflow_mode='automated'):
            with self.db:
                self.db.execute("""INSERT INTO vad_analyses(run_id,video_id,model_name,model_version,config_json,raw_segment_count,merged_segment_count,candidate_count,created_at)
                  VALUES('zero-vad','v','test','test','{}',0,0,0,'now')""")
        assess_video(self.db,self.root,'v',detector=detector)
        evidence=json.loads(self.db.execute("SELECT evidence_json FROM candidate_quality WHERE candidate_id='a'").fetchone()[0])
        self.assertEqual(evidence['speech_ms'],0)
        self.assertIn('low_speech_ratio',evidence['review_risks']['reasons'])

    def test_quality_sort_and_original_sort(self):
        detector=Mock(side_effect=[face_summary([0]*8),face_summary([1]*8)])
        assess_video(self.db,self.root,'v',detector=detector)
        self.assertEqual([r['candidate_id'] for r in list_candidates(self.db,sort='original')],['a','b'])
        self.assertEqual([r['candidate_id'] for r in list_candidates(self.db,sort='quality')],['b','a'])
        self.assertEqual(list_candidates(self.db,sort='face',limit=1)[0]['candidate_id'],'b')

    def test_saved_rule_scores_sort_all_pages_and_leave_missing_last(self):
        for i in range(103):
            cid=f'extra{i:03d}';clip=self.root/f'data/candidates/{cid}.mp4';clip.write_bytes(cid.encode())
            insert_candidate(self.db,CandidateRecord(cid,'v',i+1,i+3001,transcript='합성'),
                             clip_path=str(clip.relative_to(self.root)),file_hash=sha256_file(clip))
        detector=lambda path,model:face_summary([1]*8 if path.stem.endswith('2') else [0]*8)
        assess_video(self.db,self.root,'v',detector=detector)
        stored=list_candidates(self.db,sort='original')
        expected=sorted(stored,key=lambda r:(r['quality_score'] is None,-(r['quality_score'] or 0),r['video_id'],r['start_ms'],r['candidate_id']))
        pages=[]
        for offset in (0,40,80):
            pages.extend(list_candidates(self.db,sort='quality',limit=40,offset=offset))
        self.assertEqual([r['candidate_id'] for r in pages],[r['candidate_id'] for r in expected])
        self.assertGreater(len(set(r['quality_score'] for r in pages)),1)
        # Legacy candidate added after analysis has no fabricated score.
        clip=self.root/'data/candidates/legacy.mp4';clip.write_bytes(b'legacy')
        insert_candidate(self.db,CandidateRecord('legacy','v',8000,11000),clip_path=str(clip.relative_to(self.root)),file_hash=sha256_file(clip))
        last=list_candidates(self.db,sort='quality',limit=40,offset=80)[-1]
        self.assertEqual(last['candidate_id'],'legacy')
        self.assertIsNone(last['quality_score'])

    def test_additive_schema_preserves_existing_candidates(self):
        before=[tuple(r) for r in self.db.execute('SELECT * FROM candidates')]
        initialize_schema(self.db)
        self.assertEqual(before,[tuple(r) for r in self.db.execute('SELECT * FROM candidates')])
        self.assertEqual(self.db.execute('PRAGMA foreign_key_check').fetchall(),[])

    def test_pre_extraction_reuses_complete_clip_but_not_across_cut(self):
        from emolabel2.analytics.runtime import RunTimer
        from emolabel2.vad.pipeline import _extract_scene_decision
        from emolabel2.scene.policy import SceneDecision
        with RunTimer(self.db,run_id='qrun',video_id='v',test_case_id='synthetic',workflow_mode='automated'):
            with self.db:
                aid=self.db.execute("""INSERT INTO vad_analyses(run_id,video_id,model_name,model_version,config_json,
                    raw_segment_count,merged_segment_count,candidate_count,created_at)
                    VALUES('qrun','v','test','test','{}',1,1,0,'now')""").lastrowid
                self.db.execute("INSERT INTO vad_segments(analysis_id,segment_kind,sequence_no,start_ms,end_ms) VALUES(?,'raw',0,200,2800)",(aid,))
            with patch('emolabel2.vad.pipeline.extract_registered_clip') as extract:
                _,cid=_extract_scene_decision(self.db,self.root,run_id='qrun',video_id='v',decision=SceneDecision(100,3100,'accepted'),ffmpeg=None,ffprobe=None)
                self.assertEqual(cid,'a');extract.assert_not_called()
            with self.db:
                sid=self.db.execute("""INSERT INTO scene_analyses(run_id,video_id,vad_analysis_id,library_version,
                    policy_mode,config_json,hard_cut_count,fade_count,transition_count,pre_candidate_count,
                    post_candidate_count,scene_rejected_count,created_at)
                    VALUES('qrun','v',?,'test','strict','{}',1,0,1,1,0,0,'now')""",(aid,)).lastrowid
                self.db.execute("INSERT INTO scene_transitions(scene_analysis_id,sequence_no,time_ms,transition_type,detector_name) VALUES(?,0,50,'hard_cut','test')",(sid,))
            with patch('emolabel2.vad.pipeline.extract_registered_clip') as extract:
                _extract_scene_decision(self.db,self.root,run_id='qrun',video_id='v',decision=SceneDecision(100,3100,'accepted'),ffmpeg=None,ffprobe=None)
                extract.assert_called_once()


class LocalYuNetSmokeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('EMOLABEL_YUNET_MODEL'), 'local YuNet model is not configured; no download')
    def test_real_detector_on_synthetic_black_video(self):
        import shutil
        import subprocess
        from emolabel2.quality import detect_faces
        if not shutil.which('ffmpeg'):
            self.skipTest('FFmpeg unavailable')
        with tempfile.TemporaryDirectory() as directory:
            clip=Path(directory)/'black.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=320x240:r=10:d=3',
                            '-c:v','libx264',str(clip)],check=True,capture_output=True,timeout=30)
            result=detect_faces(clip,Path(os.environ['EMOLABEL_YUNET_MODEL']))
            self.assertEqual(result['status'],'none')
            self.assertEqual(len(result['counts']),8)


class ResidentFaceWorkerTests(unittest.TestCase):
    def test_detect_faces_reuses_resident_process(self):
        import io
        from emolabel2 import quality
        proc = Mock()
        proc.poll.return_value = None
        proc.stdin = io.StringIO()
        reply = 'FACE_RESULT {"ok": true, "result": {"status": "stable", "counts": [1,1,1]}}\n'
        proc.stdout = io.StringIO(reply + reply)
        with patch.object(quality, '_face_proc', None), \
                patch.object(quality.subprocess, 'Popen', return_value=proc) as popen:
            try:
                r1 = quality.detect_faces(Path('a.mp4'), Path('m.onnx'))
                r2 = quality.detect_faces(Path('b.mp4'), Path('m.onnx'))
                popen.assert_called_once()
                self.assertEqual(r1['status'], 'stable')
                self.assertEqual(r2['status'], 'stable')
                self.assertEqual(len(proc.stdin.getvalue().splitlines()), 2)
            finally:
                quality.stop_face_worker()

    def test_detect_faces_stops_worker_on_malformed_reply(self):
        import io
        from emolabel2 import quality
        proc = Mock()
        proc.poll.return_value = None
        proc.stdin = io.StringIO()
        proc.stdout = io.StringIO('FACE_RESULT {corrupt-json\n')
        with patch.object(quality, '_face_proc', None), \
                patch.object(quality.subprocess, 'Popen', return_value=proc):
            with self.assertRaises(ValueError):
                quality.detect_faces(Path('a.mp4'), Path('m.onnx'))
            self.assertIsNone(quality._face_proc)
            proc.kill.assert_called_once()
