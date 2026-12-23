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


if __name__ == "__main__":
    unittest.main()
