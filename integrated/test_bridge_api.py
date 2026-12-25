"""Sandbox-mode FastAPI route regression tests for integrated/bridge.py (no assets/DB/models needed)."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from pydantic import BaseModel
from starlette.testclient import TestClient


class _LoadRequest(BaseModel):
    url: str


def _make_original_stub(root: Path):
    annotations = {}
    prelabels = {}
    clips_dir = root / "output"
    downloads_dir = root / "downloads"
    static_dir = root / "integrated_here/static"
    clips_dir.mkdir(parents=True, exist_ok=True)
    downloads_dir.mkdir(parents=True, exist_ok=True)
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "app.js").write_text("// original lab app.js", encoding="utf8")

    class StoreError(RuntimeError):
        pass

    class MediaError(RuntimeError):
        pass

    class YouTubeError(RuntimeError):
        pass

    def make_clip_id(vid, start_s, end_s):
        return f"{vid}_{round(start_s * 1000):07d}_{round(end_s * 1000):07d}"

    store = SimpleNamespace(
        StoreError=StoreError,
        make_clip_id=make_clip_id,
        clip_dir=lambda cid: clips_dir / cid,
        clip_video_path=lambda cid: clips_dir / cid / "clip.mp4",
        clip_wav_path=lambda cid: clips_dir / cid / "audio_16k.wav",
        read_annotation=lambda cid: annotations.get(cid),
        read_prelabels=lambda cid: prelabels.get(cid) or (
            json.loads((clips_dir / cid / "prelabels.json").read_text(encoding="utf8"))
            if (clips_dir / cid / "prelabels.json").is_file() else None
        ),
        list_clips=lambda vid: [],
    )
    media = SimpleNamespace(
        MediaError=MediaError,
        extract_wav16k=lambda src, dst, s, d: dst.write_bytes(b"wav16k"),
        probe=lambda p: {"video_codec": "h264", "audio_codec": "aac", "duration_s": 10.0},
    )
    youtube = SimpleNamespace(
        YouTubeError=YouTubeError,
        get_meta=lambda vid: {"video_id": vid, "duration_s": 10.0},
    )
    qc = SimpleNamespace(run=lambda v, w: {"vad_ratio": 0.9})
    config = SimpleNamespace(DOWNLOADS_DIR=downloads_dir)
    schemas = SimpleNamespace(LoadRequest=_LoadRequest)

    sub_app = FastAPI()

    @sub_app.get("/api/ping")
    def _ping():
        return {"ok": True}

    main_mod = ModuleType("app.main")
    main_mod.app = sub_app
    main_mod.store = store
    main_mod.media = media
    main_mod.youtube = youtube
    main_mod.qc = qc
    main_mod.config = config
    main_mod.schemas = schemas
    main_mod.load_video = lambda req: {"video_id": "manualvideo1", "url": req.url}

    pkg_mod = ModuleType("app")
    pkg_mod.main = main_mod
    return pkg_mod, main_mod, annotations, prelabels


class BridgeApiSandboxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "data/team_mp4").mkdir(parents=True)
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True)

        pkg_mod, main_mod, self.annotations, self.prelabels = _make_original_stub(self.root)
        self._saved_app = sys.modules.get("app")
        self._saved_app_main = sys.modules.get("app.main")
        sys.modules["app"] = pkg_mod
        sys.modules["app.main"] = main_mod

        def _restore():
            sys.modules.pop("bridge", None)
            if self._saved_app is None:
                sys.modules.pop("app", None)
            else:
                sys.modules["app"] = self._saved_app
            if self._saved_app_main is None:
                sys.modules.pop("app.main", None)
            else:
                sys.modules["app.main"] = self._saved_app_main

        self.addCleanup(_restore)

        import automation
        import team_link
        self.p_jobs = patch.object(automation, "JOBS", self.jobs_dir)
        self.p_here = patch.object(automation, "HERE", self.root / "integrated_here")
        self.p_root = patch.object(automation, "ROOT", self.root)
        self.p_troot = patch.object(team_link, "ROOT", self.root)
        for p in (self.p_jobs, self.p_here, self.p_root, self.p_troot):
            p.start()
            self.addCleanup(p.stop)

        sys.modules.pop("bridge", None)
        self.bridge = importlib.import_module("bridge")
        self.client = TestClient(self.bridge.app, base_url="http://127.0.0.1:8770")

    def test_security_middlewares_host_and_origin_csrf(self):
        bad_host = TestClient(self.bridge.app, base_url="http://evil.example.com")
        self.assertEqual(bad_host.get("/team/models").status_code, 400)

        res_csrf = self.client.post(
            "/automation",
            json={"kind": "urls", "value": "https://youtu.be/abcdefghijk", "count": 1},
            headers={"Origin": "http://evil.example.com"},
        )
        self.assertEqual(res_csrf.status_code, 403)

        res_fetch_site = self.client.post(
            "/automation",
            json={"kind": "urls", "value": "https://youtu.be/abcdefghijk", "count": 1},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(res_fetch_site.status_code, 403)

        models_res = self.client.get("/team/models")
        self.assertEqual(models_res.headers.get("x-frame-options"), "DENY")
        self.assertEqual(models_res.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(models_res.headers.get("cache-control"), "no-store")

    def test_static_script_and_css_served_without_cache(self):
        css = self.client.get("/integrated/automation.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("text/css", css.headers["content-type"])
        self.assertEqual(css.headers.get("cache-control"), "no-store")

        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("// original lab app.js", js.text)
        self.assertIn("REASON_LABELS", js.text)

    def test_discard_and_reload(self):
        import automation
        batch = "integrated-" + "a" * 24
        clip_bytes = b"verified-mp4"
        clip_file = self.root / "data/team_mp4/abcdefghijk_000001000_000004000.mp4"
        clip_file.write_bytes(clip_bytes)
        clip_hash = hashlib.sha256(clip_bytes).hexdigest()
        probs = {"happy": 0.7, "angry": 0.05, "sad": 0.05, "neutral": 0.15, "other": 0.05}

        automation.write_job(batch, {
            "status": "complete",
            "downloaded": 1,
            "reused": 0,
            "failed": 0,
            "classify_elapsed_s": 4.2,
            "clips": [{
                "video_id": "abcdefghijk",
                "title": "샘플",
                "start_ms": 1000,
                "end_ms": 4000,
                "clip_hash": clip_hash,
                "speech": "안녕",
                "flags": [],
                "team_status": "review",
                "team": {
                    "status": "review",
                    "speech": "안녕",
                    "analyzed_at": 777,
                    "emotion": "happy",
                    "gender": {"label": "female", "probs": {"female": 0.91, "male": 0.06, "child": 0.03}},
                    "text": {"status": "ok", "label": "sad", "probabilities": {"happy": 0.2, "angry": 0.05, "sad": 0.6, "neutral": 0.1, "other": 0.05}},
                    "audio": {"status": "ok", "label": "happy", "probabilities": probs},
                    "combined": {"status": "ok", "label": "happy", "probabilities": {"happy": 0.45, "angry": 0.05, "sad": 0.325, "neutral": 0.125, "other": 0.05}},
                    "review_reasons": ["model_disagreement", "asr_failed:PrivateError", "/secret/path"],
                    "transcript_source": "provided",
                    "timings_s": {"total": 2.0, "decode": 0.2, "gender": 0.6, "emotion": 1.2},
                },
            }],
        })


        base = f"/automation/{batch}"
        key = "abcdefghijk_0001000_0004000"
        url = f"{base}/discard/0/{key}"
        self.assertEqual(self.client.post(base+"/review/0").status_code,200)
        self.annotations[key] = {"labels":{"emotion":"sad"}}
        self.assertEqual(self.client.post(url).status_code,409)
        self.annotations.clear()
        self.assertEqual(self.client.post(url+"0").status_code,409)
        for _ in range(2):
            self.assertEqual(self.client.post(url).status_code,200)
        self.assertEqual(clip_file.read_bytes(),clip_bytes)
        self.assertEqual((self.jobs_dir/"discarded"/batch/key/"clip.mp4").read_bytes(),clip_bytes)
        self.assertTrue(self.client.get(base).json()["clips"][0]["discarded"])
        self.assertEqual(self.client.get(base+"/stats").json()["basic"]["unsaved_count"],0)
        self.assertEqual(self.client.post(base+"/review/0").status_code,409)

    def test_report_stats_and_review_contract_parity(self):
        import automation
        batch = "integrated-" + "a" * 24
        clip_bytes = b"verified-mp4"
        clip_file = self.root / "data/team_mp4/abcdefghijk_000001000_000004000.mp4"
        clip_file.write_bytes(clip_bytes)
        clip_hash = hashlib.sha256(clip_bytes).hexdigest()
        probs = {"happy": 0.7, "angry": 0.05, "sad": 0.05, "neutral": 0.15, "other": 0.05}

        automation.write_job(batch, {
            "status": "complete",
            "downloaded": 1,
            "reused": 0,
            "failed": 0,
            "classify_elapsed_s": 4.2,
            "clips": [{
                "video_id": "abcdefghijk",
                "title": "샘플",
                "start_ms": 1000,
                "end_ms": 4000,
                "clip_hash": clip_hash,
                "speech": "안녕",
                "flags": [],
                "team_status": "review",
                "team": {
                    "status": "review",
                    "speech": "안녕",
                    "analyzed_at": 777,
                    "emotion": "happy",
                    "gender": {"label": "female", "probs": {"female": 0.91, "male": 0.06, "child": 0.03}},
                    "text": {"status": "ok", "label": "sad", "probabilities": {"happy": 0.2, "angry": 0.05, "sad": 0.6, "neutral": 0.1, "other": 0.05}},
                    "audio": {"status": "ok", "label": "happy", "probabilities": probs},
                    "combined": {"status": "ok", "label": "happy", "probabilities": {"happy": 0.45, "angry": 0.05, "sad": 0.325, "neutral": 0.125, "other": 0.05}},
                    "review_reasons": ["model_disagreement", "asr_failed:PrivateError", "/secret/path"],
                    "transcript_source": "provided",
                    "timings_s": {"total": 2.0, "decode": 0.2, "gender": 0.6, "emotion": 1.2},
                },
            }],
        })

        rep = self.client.get(f"/automation/{batch}")
        self.assertEqual(rep.status_code, 200)
        body = rep.json()
        c0 = body["clips"][0]
        self.assertEqual(c0["clip_id"], "abcdefghijk_0001000_0004000")
        self.assertEqual(c0["review_reasons"], ["model_disagreement", "asr_failed"])
        self.assertNotIn("PrivateError", json.dumps(body))
        self.assertNotIn("/secret/path", json.dumps(body))
        self.assertEqual(c0["gender_probs"]["female"], 0.91)
        self.assertIn("stats", body)
        self.assertEqual(body["stats"]["basic"]["total_clips"], 1)

        # Open clip for review -> records provenance
        rev = self.client.post(f"/automation/{batch}/review/0", json={})
        self.assertEqual(rev.status_code, 200)
        rev_data = rev.json()
        self.assertEqual((rev_data["transcript"], rev_data["gender"], rev_data["emotion"]), ("안녕", "female", "happy"))
        self.assertEqual(rev_data["review_reasons"], ["model_disagreement", "asr_failed"])

        # Simulate human saving confirmed label "happy"
        self.annotations["abcdefghijk_0001000_0004000"] = {"labels": {"emotion": "happy"}}
        st = self.client.get(f"/automation/{batch}/stats")
        self.assertEqual(st.status_code, 200)
        st_data = st.json()
        self.assertEqual(st_data["basic"]["saved_count"], 1)
        # Verify provenance wired seamlessly via auto.JOBS / "review_events"!
        self.assertEqual(st_data["comparison"]["tracked_saved_count"], 1)
        self.assertEqual(st_data["comparison"]["combined"]["match_rate_pct"], 100.0)
        # Verify /review on already-saved clip now returns 409
        rev_again = self.client.post(f"/automation/{batch}/review/0", json={})
        self.assertEqual(rev_again.status_code, 409)

        # Incomplete batch must return 409 on /stats
        running_batch = "integrated-" + "b" * 24
        automation.write_job(running_batch, {"status": "download"})
        self.assertEqual(self.client.get(f"/automation/{running_batch}/stats").status_code, 409)

    def test_manual_models_concurrency_locks_return_409_immediately(self):
        import automation
        import team_link
        cid = "abcdefghijk_0001000_0004000"

        automation.active.acquire()
        try:
            r1 = self.client.post(f"/team/manual/{cid}", json={})
            self.assertEqual(r1.status_code, 409)
            self.assertIn("자동 수집", r1.json()["detail"])
        finally:
            automation.active.release()

        team_link.CLASSIFY_LOCK.acquire()
        try:
            r2 = self.client.post(f"/team/manual/{cid}", json={})
            self.assertEqual(r2.status_code, 409)
            self.assertIn("다른 감정 분석", r2.json()["detail"])
        finally:
            team_link.CLASSIFY_LOCK.release()


if __name__ == "__main__":
    unittest.main()
