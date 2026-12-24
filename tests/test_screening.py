import json
import os
from pathlib import Path
import random
import unittest
from unittest.mock import patch,Mock

from emolabel2 import screening as sc
from emolabel2.av_worker import synchrony,compare_vectors
from emolabel2.web import service
from emolabel2.intake.hashing import sha256_file
from emolabel2.handoff import deliver
import test_stt_selector_emotion as fixture


class ScreeningTests(unittest.TestCase):
    def test_promo_titles_and_dialogue(self):
        for title in ['[12회 예고] 다음 이야기','공식 티저','OFFICIAL TRAILER','[예고편] drama']:
            self.assertEqual(sc.promo(title),'explicit_promo')
        self.assertFalse(sc.promo('예고 없이 찾아온 손님'))
        self.assertFalse(sc.promo('예고생의 하루'))
        self.assertEqual(sc.promo('장면',text='다음 주 예고'),'promo_hint')

    def test_mouth_lag_and_still_listener(self):
        rng=random.Random(168)
        audio=[rng.randrange(1,10) for _ in range(70)]
        self.assertEqual(synchrony(list(zip(audio,audio))),'motion_support')
        self.assertEqual(synchrony(list(zip([0]*70,audio))),'little_mouth_motion')
        self.assertEqual(synchrony(list(zip([None]*70,audio))),'visibility_unclear')
        self.assertEqual(synchrony(list(zip(audio[5:]+audio[:5],audio))),'sync_unclear')

    def test_voice_change_and_insufficient(self):
        self.assertEqual(compare_vectors([(500,[1.,0]),(1500,[0.,1])]),('multiple',[1000]))
        self.assertEqual(compare_vectors([(0,[1.,0]),(1000,[1.,0])]),('consistent',[]))
        self.assertEqual(compare_vectors([(0,[1.,0])]),('insufficient',[]))

    def test_split_requires_real_pause_and_words(self):
        speech=[(0,3800),(4200,8000)]
        words=[(50,1800),(2000,3650),(4300,5300),(5400,7500)]
        test=lambda spans,ws,cuts: sc.turn_pieces(0,8000,[3900],spans,ws,cuts)
        self.assertEqual(test(speech,words,[]),[(0,4000),(4000,8000)])
        self.assertFalse(test([(0,8000)],words,[]))
        self.assertFalse(test(speech,words+[(3800,4150)],[]))
        self.assertEqual(test(speech,words,[1500]),[(4000,8000)])

    def test_speech_vs_background(self):
        from emolabel2.av_worker import background
        self.assertEqual(background([.20]*20+ [.15]*10,[(0,1000)]),'high')
        self.assertEqual(background([.20]*20+ [.001]*10,[(0,1000)]),'normal')
        self.assertEqual(background([.20]*20,[(0,1000)]),'unmeasured')

    def test_unknown_cannot_pass(self):
        self.assertTrue(sc.reasons({},1,'테스트','','off'))
        av={'vision':'motion_support','voice':'consistent'}
        self.assertFalse(sc.reasons(av,.8,'테스트','','off'))
        self.assertTrue(sc.reasons(av,.8,'테스트','','promo'))
        self.assertTrue(sc.reasons(dict(av,voice='overlap'),.8,'테스트','','off'))

    def test_local_llm_cpu_and_failure(self):
        with patch.object(sc.http.client,'HTTPConnection') as conn:
            response=conn.return_value.getresponse.return_value
            response.status=200
            response.read.return_value=b'{"response":"{\\"label\\":\\"promo\\"}"}'
            self.assertEqual(sc.local_promo('t','d','s'),'promo')
            self.assertEqual(conn.call_args.args[0],'127.0.0.1')
            self.assertEqual(json.loads(conn.return_value.request.call_args.args[2])['options']['num_gpu'],0)
            conn.return_value.request.side_effect=TimeoutError()
            self.assertEqual(sc.local_promo('t','d','s'),'unavailable')


class ScreenIntegrationTests(unittest.TestCase):
    def setUp(self):
        f=fixture.SttSelectorEmotionTests()
        f.setUp()
        self.addCleanup(f.tearDown)
        self.root,self.db=f.root,f.connection
        self.path=self.root/'data/candidates/c1.mp4'
        self.path.parent.mkdir()
        self.path.write_bytes(b'synthetic')
        with self.db:
            self.db.execute("UPDATE candidates SET file_hash=?, transcript='수동 대사'",(sha256_file(self.path),))
            self.db.execute("""INSERT INTO clip_selection_decisions(run_id,candidate_id,decision_status,
                score,reason,transcript,created_at) VALUES ('r1','c1','selected',1,'pass','자동 대사','now')""")

    def test_promo_does_not_consume_download_target(self):
        info={'short_candidates':[dict(youtube_video_id='abcdefghijk',title='[티저] 드라마'),
                 dict(youtube_video_id='ABCDEFGHIJK',title='드라마 장면')]}
        with (patch.object(service,'discover_channel_videos',return_value=info),
              patch.object(service,'download_registered_urls',return_value={'items':[]}) as download,
              patch.object(service,'_run_downloaded_batch')):
            service.run_channel_workflow(self.db,self.root,dict(channel='@a',batch_id='test',
                target_count=1),'secret',team=True)
        self.assertEqual(download.call_args.args[2],['ABCDEFGHIJK'])
        self.assertEqual(download.call_args.kwargs['max_new_successes'],1)
        self.assertEqual(info['promo_excluded'],['abcdefghijk'])

    def test_one_source_two_verified_speech_turns(self):
        from emolabel2.stt.whisper_local import WhisperConfig,SttResult,SttSegment,SttWord,run_stt_analysis
        from emolabel2.domain import CandidateRecord
        from emolabel2.storage import insert_candidate
        with self.db:
            self.db.execute("UPDATE candidates SET start_ms=0,end_ms=8000")
            self.db.execute("UPDATE vad_segments SET start_ms=0,end_ms=3800")
            self.db.execute("""INSERT INTO vad_segments(analysis_id,segment_kind,sequence_no,start_ms,end_ms)
                            VALUES(1,'raw',1,4200,8000)""")
        fake=SttResult(tuple(SttSegment(a,b,"테스트 대사.",(SttWord(a,a+1000,"테스트"),
                            SttWord(a+1000,b,"대사."))) for a,b in [(100,3700),(4300,7900)]))
        sid=run_stt_analysis(self.db,self.root,run_id="r1",video_id="v1",config=WhisperConfig(),
                             transcriber=lambda *_:fake)
        def cut(db,root,*,candidate_id,video_id,start_s,end_s,run_id,**opts):
            path="data/candidates/"+candidate_id+".mp4"
            (root/path).write_bytes(candidate_id.encode())
            insert_candidate(db,CandidateRecord(candidate_id,video_id,int(start_s*1000),int(end_s*1000)),
                             clip_path=path,file_hash=sha256_file(root/path))
            with db:
                db.execute("INSERT INTO candidate_run_links VALUES (?,?)",(run_id,candidate_id))
        with patch("emolabel2.vad.pipeline.extract_registered_clip",side_effect=cut):
            children=sc.split_turns(self.db,self.root,'v1','r1',sid,{'c1':dict(
                av=dict(voice='multiple',turns=[4050]),advert='',llm='off')})
        self.assertEqual(len(children),2)
        self.assertEqual([tuple(r) for r in self.db.execute("""SELECT start_ms,end_ms FROM candidates
                WHERE candidate_id!='c1' ORDER BY start_ms""")],[(0,4000),(4000,8000)])
        self.assertEqual(self.path.read_bytes(),b'synthetic')
        parent_decision=self.db.execute("""SELECT decision_status,reason FROM clip_selection_decisions
                WHERE run_id='r1' AND candidate_id='c1'""").fetchone()
        self.assertEqual(tuple(parent_decision),('deferred','replaced_by_speaker_split'))
        from emolabel2.pipeline import _resolve_overlapping_selected
        final_selected=_resolve_overlapping_selected(self.db,'r1',['c1',*children])
        self.assertEqual(set(final_selected),set(children))
        self.assertNotIn('c1',final_selected)

    def test_overlap_guard_drops_container_and_keeps_sub_intervals(self):
        from emolabel2.domain import CandidateRecord
        from emolabel2.storage import insert_candidate
        from emolabel2.pipeline import _resolve_overlapping_selected
        with self.db:
            self.db.execute("UPDATE candidates SET start_ms=0,end_ms=8000 WHERE candidate_id='c1'")
        for cid,a,b in [('child1',0,4000),('child2',4000,8000)]:
            p=self.root/f'data/candidates/{cid}.mp4'
            p.write_bytes(cid.encode())
            insert_candidate(self.db,CandidateRecord(cid,'v1',a,b),clip_path=f'data/candidates/{cid}.mp4',file_hash=sha256_file(p))
            with self.db:
                self.db.execute("""INSERT INTO clip_selection_decisions(run_id,candidate_id,decision_status,
                    score,reason,transcript,created_at) VALUES ('r1',?,'selected',0.9,'pass','대사','now')""",(cid,))
        kept=_resolve_overlapping_selected(self.db,'r1',['c1','child1','child2'])
        self.assertEqual(kept,['child1','child2'])
        self.assertEqual(tuple(self.db.execute("""SELECT decision_status,reason FROM clip_selection_decisions
                WHERE run_id='r1' AND candidate_id='c1'""").fetchone()),('deferred','overlap_superseded'))

    def test_overlap_guard_respects_reviews_and_prefers_sub_intervals_over_clean_container(self):
        from emolabel2.domain import CandidateRecord
        from emolabel2.storage import insert_candidate
        from emolabel2.pipeline import _resolve_overlapping_selected
        with self.db:
            self.db.execute("UPDATE candidates SET start_ms=0,end_ms=8000 WHERE candidate_id='c1'")
        for cid,a,b in [('child1',0,4000),('child2',4000,8000)]:
            p=self.root/f'data/candidates/{cid}.mp4'
            p.write_bytes(cid.encode())
            insert_candidate(self.db,CandidateRecord(cid,'v1',a,b),clip_path=f'data/candidates/{cid}.mp4',file_hash=sha256_file(p))
            with self.db:
                self.db.execute("""INSERT INTO clip_selection_decisions(run_id,candidate_id,decision_status,
                    score,reason,transcript,created_at) VALUES ('r1',?,'selected',0.9,'pass','대사','now')""",(cid,))
        # Even if container has 0 flags and children have a flag, sub-intervals win over container.
        reports={'c1':{'flags':[]},'child1':{'flags':['배경음 확인']},'child2':{'flags':['배경음 확인']}}
        kept=_resolve_overlapping_selected(self.db,'r1',['c1','child1','child2'],reports)
        self.assertEqual(kept,['child1','child2'])

        # Reset decisions: if c1 is already accepted, protect c1 over new overlapping children.
        with self.db:
            self.db.execute("UPDATE clip_selection_decisions SET decision_status='selected', reason='pass' WHERE run_id='r1'")
            self.db.execute("INSERT INTO reviews VALUES ('c1','accepted','happy',1.0,'now','')")
        kept_accepted=_resolve_overlapping_selected(self.db,'r1',['c1','child1','child2'],reports)
        self.assertEqual(kept_accepted,['c1'])

        # If c1 is rejected, it must not block valid overlapping children.
        with self.db:
            self.db.execute("UPDATE clip_selection_decisions SET decision_status='selected', reason='pass' WHERE run_id='r1'")
            self.db.execute("UPDATE reviews SET review_status='rejected', gold_emotion=NULL, reject_reason='noise' WHERE candidate_id='c1'")
        kept_after_reject=_resolve_overlapping_selected(self.db,'r1',['c1','child1','child2'],reports)
        self.assertEqual(kept_after_reject,['child1','child2'])

    def test_worker_failure_review_and_preserve(self):
        with (patch.dict(os.environ,EMOLABEL_PROMO_LLM='0'),
              patch.object(sc,'inspect_clip',side_effect=TimeoutError()),
              patch('emolabel2.handoff.verify')):
            result=sc.screen(self.db,self.root,'v1','r1',['c1'])
            self.assertTrue(result['c1']['flags'])
            paths=deliver(self.db,self.root,'v1',['c1'],review_ids={'c1'})
            self.assertEqual(Path(paths['c1']).parent.name,'review_mp4')
            self.assertEqual(Path(paths['c1']).read_bytes(),self.path.read_bytes())
            self.assertFalse((self.root/'data/team_mp4').exists())
            self.assertEqual(self.db.execute("SELECT transcript FROM candidates").fetchone()[0],'수동 대사')
            self.assertEqual(self.db.execute("SELECT count(*) FROM reviews").fetchone()[0],0)
