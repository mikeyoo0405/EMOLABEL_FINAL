import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

import automation
import prepare
import collect


class IntegrationTests(unittest.TestCase):
    def test_preserved_source(self):
        self.assertEqual(prepare.check_original(), 21)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.downloads = self.root/"integrated/data/downloads"
        self.downloads.mkdir(parents=True)
        self.source = self.root/"data/inbox/test.mp4"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"fixture source")
        self.clip = self.root/"data/team_mp4/abcdefghijk_000002000_000006000.mp4"
        self.clip.parent.mkdir()
        self.clip.write_bytes(b"fixture clip")
        self.row = dict(video_id="abcdefghijk", local_path="data/inbox/test.mp4",
                        file_hash=automation.digest(self.source),clip_hash=automation.digest(self.clip),
                        title="합성 자료",channel="테스트",url="https://youtu.be/abcdefghijk",
                        start_ms=2000,end_ms=6000,downloaded_at=None)
        self.media = SimpleNamespace(probe=lambda _: dict(video_codec="h264", audio_codec="aac",
                                    duration_s=12, width=64,height=64,fps=25))

    def stage(self):
        return automation.stage_source(self.root,self.downloads,self.row,self.media)

    def test_manual_cache_only_reused_for_matching_media(self):
        path = self.downloads/"abcdefghijk.mp4"
        path.write_bytes(self.source.read_bytes())
        meta = dict(video_id="abcdefghijk", duration_s=12)
        path.with_suffix(".info.json").write_text(json.dumps(meta))
        self.assertEqual(self.stage(),meta)
        path.write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            self.stage()
        self.assertEqual(path.read_bytes(), b"unrelated")

    def test_cache_reuse_and_tamper(self):
        self.assertEqual(self.stage(),self.stage())
        target = self.downloads/"abcdefghijk.mp4"
        target.write_bytes(b"conflict")
        with self.assertRaises(ValueError):
            self.stage()
        self.assertEqual(target.read_bytes(),b"conflict")
        self.assertEqual(self.source.read_bytes(),b"fixture source")

    def test_bad_clip_not_imported(self):
        self.clip.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            self.stage()
        self.assertFalse(list(self.downloads.iterdir()))

    def test_no_secret_paths_or_hashes(self):
        public = automation.public(dict(batch="b",status="complete",clips=[self.row],token="secret"))
        self.assertEqual(set(public["clips"][0]), {"video_id","start_ms","end_ms","title"})
        self.assertNotIn("secret",json.dumps(public))
        with self.assertRaises(ValueError):
            automation.job_file("../../file")

    def test_preserved_store_roundtrip(self):
        with patch.dict(sys.modules, dotenv=SimpleNamespace(load_dotenv=lambda *args:None)):
            from app import store
        with patch.object(store.config,"OUTPUT_DIR",self.root/"output"):
            cid = store.make_clip_id(self.row["video_id"],2,6)
            self.assertEqual(cid,"abcdefghijk_0002000_0006000")
            store.clip_dir(cid).mkdir(parents=True)
            store.clip_video_path(cid).write_bytes(b"video fixture")
            store.clip_wav_path(cid).write_bytes(b"audio fixture")
            store.write_prelabels(cid,{"asr":{"text":"초안"},"gender":{"label":"male"},"qc":{}})
            labels=dict(emotion="sad",gender="female",actor="배우",transcript="수정",notes="메모",valence=4,arousal=4)
            store.save_annotation(cid,labels,"tester",self.stage(),{})
            record=store.read_annotation(cid)
            self.assertEqual(record["labels"],labels)
            self.assertEqual(record["source"]["video_id"],"abcdefghijk")
            self.assertEqual(record["source"]["source_duration_s"],12)
            self.assertEqual(record["segment"],dict(start_s=2,end_s=6,duration_s=4))
            self.assertEqual(record["prelabels"]["gender"]["label"],"male")
            self.assertEqual({p.name for p in store.clip_dir(cid).iterdir()},
                             {"clip.mp4","audio_16k.wav","prelabels.json","annotation.json"})

    def test_automatic_url_uses_extraction_only(self):
        from emolabel2.web import service
        request = dict(batch="integrated-" + "1"*24, kind="urls",
                       input="https://youtu.be/abcdefghijk", count=1)
        download = dict(status="skipped_existing", output_path="data/inbox/test.mp4")
        phases = []
        with (patch.object(collect,"ROOT",self.root),
              patch.object(collect.faster,"identity",return_value="offline"),
              patch.object(service,"download_registered_urls",return_value={"items":[download]}) as fetch,
              patch.object(service,"run_batch",return_value={"items":[]}) as batch):
            result=collect.collect(request, phases.append)
        self.assertEqual(fetch.call_args.args[2],["abcdefghijk"])
        options=batch.call_args.kwargs
        self.assertTrue(options["config"].extract_only and options["config"].skip_emotion)
        self.assertEqual(options["config"].device,"cpu")
        self.assertEqual(options["source_paths"],[download["output_path"]])
        self.assertEqual(phases,["download","analysis"])
        self.assertEqual(result["reused"],1)
        self.assertEqual(result["downloaded"],0)

    def test_real_schema_query(self):
        from emolabel2.storage import open_database, initialize_schema
        db=open_database(":memory:")
        self.addCleanup(db.close)
        initialize_schema(db)
        self.assertEqual(collect.selected(db,"missing"),[])

    def test_selected_scoped_to_successful_batch(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.row_factory=sqlite3.Row
        db.executescript("""
          CREATE TABLE videos(video_id,local_path,file_hash);
          CREATE TABLE candidates(candidate_id,video_id,start_ms,end_ms,file_hash);
          CREATE TABLE batch_items(batch_id,video_id,item_id,run_id,status);
          CREATE TABLE clip_selection_decisions(run_id,candidate_id,decision_status);
          CREATE TABLE youtube_sources(youtube_video_id,file_hash,canonical_url,title,channel_name,created_at,rights_status);
          CREATE TABLE youtube_download_attempts(youtube_video_id,file_hash,completed_at,status);
          CREATE TABLE reviews(candidate_id,review_status);
          INSERT INTO videos VALUES ('v','data/inbox/test.mp4','file');
          INSERT INTO youtube_sources VALUES ('abcdefghijk','file','url','title','channel','now','unknown');
          INSERT INTO batch_items VALUES ('one','v',1,'run1','completed'), ('two','v',2,'run2','completed');
          INSERT INTO candidates VALUES ('a','v',2000,6000,'a'),('b','v',3000,7000,'b');
          INSERT INTO clip_selection_decisions VALUES ('run1','a','selected'),('run2','b','selected');
        """)
        self.assertEqual([c["candidate_id"] for c in collect.selected(db,"one")],["a"])
        db.execute("INSERT INTO reviews VALUES ('a','rejected')")
        self.assertFalse(collect.selected(db,"one"))
        db.execute("UPDATE youtube_sources SET rights_status='blocked'")
        self.assertFalse(collect.selected(db,"two"))

    def test_saved_missing_and_changed_handoffs_are_not_counted(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE reviews(candidate_id,review_status)")
        row=dict(self.row,candidate_id="test",flags=[])
        with patch.object(collect,"selected",return_value=[row,row]):
            def count():
                return len(collect.reviewable(db,"batch",self.root,row["file_hash"]))
            self.assertEqual(count(),1)
            ann=self.root/"integrated/data/output/abcdefghijk_0002000_0006000/annotation.json"
            ann.parent.mkdir(parents=True)
            ann.write_text("{}")
            self.assertEqual(count(),0)
            ann.unlink()
            self.clip.write_bytes(b"changed")
            self.assertEqual(count(),0)
            self.clip.unlink()
            self.assertEqual(count(),0)
            review=self.root/"data/review_mp4"/self.clip.name
            review.parent.mkdir()
            review.write_bytes(b"fixture clip")
            row["flags"]=["화자 확인 필요"]
            self.assertEqual(count(),1)
            db.execute("INSERT INTO reviews VALUES ('test','accepted')")
            self.assertEqual(count(),0)

    def channel_fixture(self,counts,target):
        from emolabel2.web import service
        from emolabel2.analytics.runtime import create_run
        from emolabel2.batch.pipeline import run_batch
        from emolabel2.youtube.download import download_registered_urls
        import os
        (self.root/"data/inbox/batch").mkdir()
        ids=[f"source{n:05d}" for n in range(len(counts))]
        discovery={"short_candidates":[dict(youtube_video_id=k,title="test") for k in ids]}
        called=[]
        analyzed=[]
        def runner(cmd,**kwargs):
            if "--version" in cmd:
                return SimpleNamespace(stdout="1.0")
            vid=cmd[-1][-11:]
            called.append(vid)
            n=ids.index(vid)
            if counts[n]=="download_failed":
                return SimpleNamespace(returncode=1,stderr="synthetic failure")
            payload=ids[0] if counts[n]=="duplicate" else vid
            Path(cmd[cmd.index("-o")+1]).with_name("download.mp4").write_bytes(payload.encode())
            return SimpleNamespace(returncode=0,stdout="")
        def process(db,root,*,video_id,run_id,**kw):
            vid=db.execute("SELECT youtube_video_id FROM youtube_sources JOIN videos USING(file_hash) WHERE video_id=?",(video_id,)).fetchone()[0]
            analyzed.append(vid)
            count=counts[ids.index(vid)]
            if count=="failed":
                raise RuntimeError("test")
            create_run(db,run_id=run_id,video_id=video_id,test_case_id="test",workflow_mode="automated")
            generated=[]
            for i in range(count):
                cid=f"{vid}-{i}"
                a=i*3100
                dest=root/"data/team_mp4"/f"{vid}_{a:09d}_{a+3000:09d}.mp4"
                dest.write_bytes(cid.encode())
                db.execute("INSERT INTO candidates(candidate_id,video_id,start_ms,end_ms,status,file_hash) VALUES(?,?,?,?,'generated',?)",
                           (cid,video_id,a,a+3000,automation.digest(dest)))
                db.execute("INSERT INTO clip_selection_decisions(run_id,candidate_id,decision_status,score,reason,created_at) VALUES(?,?,'selected',1,'test','now')",(run_id,cid))
                generated.append(cid)
            return dict(selected_candidate_ids=generated)
        events=[]
        probe=lambda _:SimpleNamespace(duration_s=120.)
        with (patch.object(collect,"ROOT",self.root),
              patch.dict(os.environ,YOUTUBE_API_KEY="fixture"),
              patch.object(collect.faster,"identity",return_value="offline"),
              patch.object(service,"discover_channel_videos",return_value=discovery),
              patch.object(service,"download_registered_urls",side_effect=lambda *a,**kw:download_registered_urls(*a,runner=runner,media_probe=probe,**kw)),
              patch.object(service,"run_batch",side_effect=lambda *a,**kw:run_batch(*a,media_probe=probe,pipeline_runner=process,**kw))):
            result=collect.collect(dict(batch="integrated-"+"a"*24,kind="channel",input="@channel",count=target),
                                   lambda *args: events.append(args))
        return result,called,analyzed,events

    def test_goal_counts_clips_and_stops_at_ten(self):
        result,calls,analyzed,events=self.channel_fixture([0,"duplicate","failed","download_failed"]+[1]*12,10)
        self.assertEqual(len(calls),14)
        self.assertEqual(len(analyzed),12)
        self.assertEqual(len(result["clips"]),10)
        self.assertEqual(result["failed"],2)
        self.assertEqual(result["reused"],1)
        self.assertIn(("download",10,10),events)

    def test_last_source_can_have_extra_clips(self):
        result,calls,_,_=self.channel_fixture([4,7,1],10)
        self.assertEqual(len(result["clips"]),11)
        self.assertEqual(len(calls),2)

    def test_shortage_keeps_partial_result(self):
        result,_,_,_=self.channel_fixture([0,2],10)
        self.assertEqual(result["shortfall_reason"],"exhausted")
        self.assertEqual(len(result["clips"]),2)

    def test_empty_channel_has_bounded_downloads(self):
        result,calls,_,_=self.channel_fixture([0]*15,1)
        self.assertEqual(len(calls),10)
        self.assertEqual(result["shortfall_reason"],"limit")
        self.assertEqual(result["clips"],[])
