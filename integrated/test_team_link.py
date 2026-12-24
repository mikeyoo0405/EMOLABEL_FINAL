"""No actual downloads, inference or production data."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import automation
import team_link as link


class LinkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        data = self.root/"data"
        (data/"team_mp4").mkdir(parents=True)
        self.path = data/"team_mp4/abcdefghijk_000001000_000004000.mp4"
        self.path.write_bytes(b"fixture")
        self.row = dict(video_id="abcdefghijk", start_ms=1000, end_ms=4000,
                        clip_hash=hashlib.sha256(b"fixture").hexdigest(), speech="오늘",
                        team={"gender":{"label":"female"}, "emotion":"happy",
                              "review_reasons":["model_disagreement"]})
        self.dest = data/"clip"
        store = SimpleNamespace(
            make_clip_id=lambda *args:"clip", clip_dir=lambda k:self.dest,
            clip_video_path=lambda k:self.dest/"clip.mp4", clip_wav_path=lambda k:self.dest/"audio_16k.wav",
            read_annotation=lambda k:{} if (self.dest/"annotation.json").exists() else None,
            read_prelabels=lambda k:json.loads((self.dest/"prelabels.json").read_bytes()))
        self.app = SimpleNamespace(store=store, qc=SimpleNamespace(run=lambda *args:{}),
                                   media=SimpleNamespace(extract_wav16k=lambda src,dst,a,d:dst.write_bytes(b"wav")))

    def test_matching_clip_and_human_save_protected(self):
        r = link.review(self.app,self.row,self.root)
        self.assertEqual((r["gender"],r["emotion"],r["transcript"]),("female","happy","오늘"))
        self.assertTrue(r["disagreement"])
        self.assertEqual(r,link.review(self.app,self.row,self.root))
        self.assertEqual({p.name for p in self.dest.iterdir()}, {"clip.mp4","audio_16k.wav","prelabels.json"})
        annotation = self.dest/"annotation.json"
        annotation.write_bytes(b'{"emotion":"sad"}')
        with self.assertRaises(ValueError):
            link.review(self.app,self.row,self.root)
        self.assertEqual(annotation.read_bytes(),b'{"emotion":"sad"}')

    def test_public_model_states_hide_private_settings(self):
        result = dict(text=dict(status="failed", diagnostic={"code":"model_not_configured"}),
                      audio=dict(status="ok",label="angry",command="/private"),
                      combined=dict(status="abstained",label="neutral"))
        view = link.display(result)
        self.assertEqual(view["text"]["status"],"missing")
        self.assertEqual(view["audio"],dict(status="ok",label="angry"))
        self.assertIsNone(view["combined"]["label"])
        self.assertNotIn("/private",json.dumps(view))

    def test_outside_four_shows_native_without_assigning_human_label(self):
        other = dict(status='abstained', label=None, reason='unsupported_emotion')
        view = link.display(dict(text=dict(other,native_scores={'두려움':.7,'슬픔':.3}),
                                 audio=dict(other,native_scores={'恐惧/fearful':.9,'中立/neutral':.1}),
                                 combined=other))
        self.assertEqual(view["text"]["native"],"두려움")
        self.assertEqual(view["audio"]["native"],"두려움")
        self.assertEqual(view["combined"]["reason"],"unsupported_emotion")
        self.assertTrue(all(v["label"] is None for v in view.values()))

    def test_setup_validates_actual_files(self):
        with patch.object(link, "ROOT", self.root), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(link.model_status(), {"text":"missing","audio":"missing"})
            os.environ["EMOLABEL_EMOTION_TEXT"] = json.dumps(dict(
                command=[sys.executable,"-m","tools.scored_emotion","text","--model",str(self.root)]))
            self.assertEqual(link.model_status()["text"],"invalid")
            for name in ["config.json","model.safetensors"]:
                (self.root/name).touch()
            self.assertEqual(link.model_status()["text"],"configured")

    def test_wrong_hash_rejected(self):
        self.path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            link.review(self.app,self.row,self.root)
        self.assertFalse(self.dest.exists())

    def test_failed_audio_can_retry(self):
        with patch.object(self.app.media,"extract_wav16k",side_effect=OSError):
            with self.assertRaises(OSError):
                link.review(self.app,self.row,self.root)
        self.assertFalse(self.dest.exists())
        link.review(self.app,self.row,self.root)

    def test_unavailable_manual_and_private(self):
        self.row.pop("team")
        job = dict(clips=[self.row])
        with patch.object(link,"classify",side_effect=TimeoutError):
            link.enrich(job,lambda n:None)
        public = automation.public(job)["clips"][0]
        self.assertNotIn("team",public)
        self.assertNotIn("speech",public)
        self.assertEqual(public["team_status"],"error")
        r = link.review(self.app,self.row,self.root)
        self.assertEqual((r["gender"],r["emotion"]),("unknown",None))

    def test_real_classifier_contract_mock_models(self):
        # Exercise the teammate's actual predict + mean_fusion in a separate interpreter.
        (self.root/"input").write_text(json.dumps([dict(self.row,clip_hash="bad"), self.row]))
        script = """
import sys, types
from pathlib import Path
sys.path.append(sys.argv[1])
sys.modules['dotenv']=types.SimpleNamespace(load_dotenv=lambda *a:None)
sys.modules['numpy']=types.ModuleType('numpy')
import team_link
from test_classify_clips import ClipTests
test = ClipTests()
test.setUp()
team_link.ROOT = Path(sys.argv[2])
team_link.worker(team_link.ROOT)
test.asr.assert_not_called()
test.g.assert_called_once()
test.e.assert_called_once()
key = 'abcdefghijk_0001000_0004000'
wav = team_link.ROOT/'integrated/data/output'/key/'audio_16k.wav'
wav.parent.mkdir(parents=True)
wav.write_bytes(b'test')
import hashlib
manual = team_link.manual_result(dict(manual=key,wav_hash=hashlib.sha256(b'test').hexdigest(),speech='오늘'),None)
view = team_link.display(manual)
assert [view[k]['label'] for k in ['text','audio','combined']]==['neutral','happy','happy']
test.g.assert_called_once()
"""
        subprocess.run([sys.executable,"-B","-c",script,str(link.ROOT/"integrated"),str(self.root)],
                       cwd=link.ROOT/"classifier",check=True,timeout=30,env=dict(os.environ,PYTHONPATH=""))
        self.assertEqual(json.loads((self.root/"0").read_bytes())["status"],"error")
        r = json.loads((self.root/"1").read_bytes())
        self.assertEqual((r["emotion"],r["gender"]["label"],r["speech"]),("happy","female","오늘"))
        self.assertFalse(r["auto_accept"])
        self.assertIn("model_disagreement",r["review_reasons"])

    def test_reanalysis_updates_transcript_gender_and_emotion_consistently(self):
        first = dict(self.row, speech="초기 대사",
                     team={"status":"review", "speech":"초기 대사", "analyzed_at":100,
                           "gender":{"label":"male","probs":{"male":0.9,"female":0.05,"child":0.05}},
                           "emotion":"sad", "review_reasons":["model_disagreement"]})
        r1 = link.review(self.app, first, self.root, batch_id="integrated-" + "a"*24)
        self.assertEqual((r1["transcript"], r1["gender"], r1["emotion"]), ("초기 대사", "male", "sad"))

        # Same clip, different transcript
        second = dict(self.row, speech="수정된 대사",
                      team={"status":"ok", "speech":"수정된 대사", "analyzed_at":200,
                            "gender":{"label":"male","probs":{"male":0.9,"female":0.05,"child":0.05}},
                            "emotion":"sad", "review_reasons":[]})
        r2 = link.review(self.app, second, self.root, batch_id="integrated-" + "b"*24)
        self.assertEqual((r2["transcript"], r2["gender"], r2["emotion"]), ("수정된 대사", "male", "sad"))
        stored2 = json.loads((self.dest/"prelabels.json").read_text(encoding="utf8"))
        self.assertEqual(stored2["asr"]["text"], "수정된 대사")

        # Same clip, different gender and emotion
        third = dict(self.row, speech="최신 대사",
                     team={"status":"ok", "speech":"최신 대사", "analyzed_at":300,
                           "gender":{"label":"female","probs":{"female":0.92,"male":0.05,"child":0.03}},
                           "emotion":"happy", "review_reasons":[]})
        r3 = link.review(self.app, third, self.root, batch_id="integrated-" + "c"*24)
        self.assertEqual((r3["transcript"], r3["gender"], r3["emotion"]), ("최신 대사", "female", "happy"))
        stored3 = json.loads((self.dest/"prelabels.json").read_text(encoding="utf8"))
        self.assertEqual((stored3["asr"]["text"], stored3["gender"]["label"]), ("최신 대사", "female"))

        # Reopening an older batch must not downgrade prelabels.json on disk,
        # yet still returns the older batch's own consistent values without mixing.
        r_old = link.review(self.app, first, self.root, batch_id="integrated-" + "a"*24)
        self.assertEqual((r_old["transcript"], r_old["gender"], r_old["emotion"]), ("초기 대사", "male", "sad"))
        stored_after = json.loads((self.dest/"prelabels.json").read_text(encoding="utf8"))
        self.assertEqual((stored_after["asr"]["text"], stored_after["gender"]["label"]), ("최신 대사", "female"))

    def test_manual_prelabels_preserved_without_mixing_review_response(self):
        self.dest.mkdir(parents=True)
        (self.dest/"clip.mp4").write_bytes(b"fixture")
        (self.dest/"audio_16k.wav").write_bytes(b"wav")
        manual_pre = {"asr":{"engine":"faster-whisper","text":"수동 대사","segments":[{"start":0,"end":1,"text":"수동 대사"}]},
                      "gender":{"label":"male","probs":None}, "qc":{"ok":True}}
        (self.dest/"prelabels.json").write_text(json.dumps(manual_pre, ensure_ascii=False), encoding="utf8")
        r = link.review(self.app, self.row, self.root, batch_id="integrated-" + "d"*24)
        self.assertEqual((r["transcript"], r["gender"], r["emotion"]), ("오늘", "female", "happy"))
        self.assertEqual(json.loads((self.dest/"prelabels.json").read_text(encoding="utf8")), manual_pre)

    def test_incomplete_existing_folder_rejected(self):
        self.dest.mkdir(parents=True)
        (self.dest/"clip.mp4").write_bytes(b"fixture")
        with self.assertRaises(ValueError):
            link.review(self.app, self.row, self.root)
        (self.dest/"audio_16k.wav").write_bytes(b"wav")
        with patch.object(self.app.store, "read_prelabels", return_value=None):
            with self.assertRaises(ValueError):
                link.review(self.app, self.row, self.root)

    def test_concurrent_review_and_save_serialized(self):
        import threading
        errors = []
        results = []
        def open_one(i):
            row = dict(self.row, speech=f"대사{i}",
                       team={"status":"ok", "speech":f"대사{i}", "analyzed_at":100 + i,
                             "gender":{"label":"female"}, "emotion":"happy", "review_reasons":[]})
            try:
                results.append(link.review(self.app, row, self.root, batch_id="integrated-" + f"{i:024x}"))
            except Exception as exc:
                errors.append(exc)
        threads = [threading.Thread(target=open_one, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        pre = json.loads((self.dest/"prelabels.json").read_text(encoding="utf8"))
        self.assertIn(pre["asr"]["text"], {f"대사{i}" for i in range(6)})
        # Concurrent save protection
        (self.dest/"annotation.json").write_bytes(b'{"labels":{"emotion":"neutral"}}')
        with self.assertRaises(ValueError):
            link.review(self.app, self.row, self.root)

    def test_public_reasons_whitelist_and_single_modality_reference(self):
        result = {
            "status": "review",
            "review_reasons": [
                "asr_failed:RuntimeError",
                "no_transcript",
                "model_disagreement",
                "no_transcript",
                "secret:/etc/passwd",
                "CustomPrivateException",
            ],
            "text": {"status": "failed", "reason": "timeout"},
            "audio": {"status": "ok", "label": "angry"},
            "combined": {"status": "abstained", "label": None, "reason": "missing_valid_scores"},
        }
        self.assertEqual(link.public_reasons(result), ["asr_failed", "no_transcript", "model_disagreement"])
        view = link.display(result)
        self.assertEqual(view["combined"]["status"], "abstained")
        self.assertIsNone(view["combined"]["label"])
        self.assertEqual(view["combined"]["reference"], {"modality": "audio", "label": "angry"})

    def test_worker_single_wav_and_asr_failure_reasons(self):
        row_fail = dict(self.row, speech="")
        row_empty = dict(self.row, speech="")
        (self.root/"input").write_text(json.dumps([row_fail, row_empty]))
        script = """
import sys, types
from pathlib import Path
sys.path.append(sys.argv[1])
sys.modules['dotenv']=types.SimpleNamespace(load_dotenv=lambda *a:None)
sys.modules['numpy']=types.ModuleType('numpy')
import team_link
from tools import classify_clips as c
from test_classify_clips import ClipTests
test = ClipTests()
test.setUp()
test.asr.side_effect = [RuntimeError("whisper boom"), {"text": "   "}]
team_link.ROOT = Path(sys.argv[2])
team_link.worker(team_link.ROOT)
assert c.media.extract_wav16k.call_count == 2, f"expected 1 wav extraction per clip, got {c.media.extract_wav16k.call_count}"
assert test.asr.call_count == 2
assert test.g.call_count == 2
assert test.e.call_count == 2
"""
        subprocess.run([sys.executable,"-B","-c",script,str(link.ROOT/"integrated"),str(self.root)],
                       cwd=link.ROOT/"classifier",check=True,timeout=30,env=dict(os.environ,PYTHONPATH=""))
        r_fail = json.loads((self.root/"0").read_bytes())
        self.assertEqual(r_fail["speech"], "")
        self.assertEqual(r_fail["gender"]["label"], "female")
        self.assertIn("asr_failed", link.public_reasons(r_fail))
        self.assertIn("no_transcript", link.public_reasons(r_fail))
        r_empty = json.loads((self.root/"1").read_bytes())
        self.assertEqual(r_empty["speech"], "")
        self.assertEqual(r_empty["gender"]["label"], "female")
        self.assertIn("asr_empty", link.public_reasons(r_empty))
        self.assertIn("no_transcript", link.public_reasons(r_empty))

    def test_classify_retains_results_on_exit_wait_timeout(self):
        class FakeProc:
            pid = 99999
            def __init__(self, directory):
                (directory/"0").write_text(json.dumps({"status":"ok","emotion":"happy"}), encoding="utf8")
                self._done = False
            def poll(self):
                return 0 if self._done else None
            def wait(self, timeout=None):
                if not self._done:
                    raise subprocess.TimeoutExpired(["python"], timeout)
                return 0
            def kill(self):
                self._done = True

        rows = [dict(self.row)]
        with (patch.object(link, "ROOT", self.root),
              patch.object(link, "_stop_process") as stopper,
              patch.object(link.subprocess, "Popen", side_effect=lambda cmd, **kw: FakeProc(Path(cmd[-1])))):
            (self.root/"integrated/data").mkdir(parents=True)
            link.classify(rows, lambda n: None)
        self.assertEqual(rows[0]["team"]["emotion"], "happy")
        stopper.assert_called_once()

    def test_write_job_atomic_no_stray_temp(self):
        batch = "integrated-" + "f"*24
        with patch.object(automation, "JOBS", self.root/"jobs"):
            (self.root/"jobs").mkdir()
            automation.write_job(batch, {"status": "complete", "clips": []})
            self.assertEqual(automation.read_job(batch)["status"], "complete")
            self.assertEqual([p.name for p in (self.root/"jobs").iterdir()], [batch + ".json"])

    def test_classify_threads_bounds_and_override(self):
        with patch.dict(os.environ, {"EMOLABEL_CLASSIFY_THREADS": "6"}):
            self.assertEqual(link._classify_threads(), "6")
        with patch.dict(os.environ, {"EMOLABEL_CLASSIFY_THREADS": "99"}):
            self.assertEqual(link._classify_threads(), "16")
        with patch.dict(os.environ, {"EMOLABEL_CLASSIFY_THREADS": "0"}):
            self.assertEqual(link._classify_threads(), "1")


if __name__ == "__main__":
    unittest.main()
