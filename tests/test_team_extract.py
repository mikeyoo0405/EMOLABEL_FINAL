import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import test_stt_selector_emotion as fixtures
from emolabel2 import handoff
from emolabel2.batch.pipeline import BatchConfig
from emolabel2.intake.hashing import sha256_file
from emolabel2.pipeline import run_automatic_pipeline
from emolabel2.selector.smart import select_candidates
from emolabel2.stt import faster, faster_worker, whisper_local as stt
from emolabel2.web.service import run_url_workflow


class TeamTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.SttSelectorEmotionTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.root, self.db = fixture.root, fixture.connection
        self.clip = self.root / "data/candidates/c1.mp4"
        self.clip.parent.mkdir()
        self.config = stt.WhisperConfig("turbo", faster.DIRECTORY)

    def test_korean_word_timing_without_second_vad(self):
        word = NS(start=1.23, end=2.1, word="발화", probability=.9)
        segment = NS(start=1., end=5., text="발화", words=[word], no_speech_prob=.1,
                     compression_ratio=1., avg_logprob=-.5)
        model = Mock()
        model.transcribe.return_value = (iter([segment]), NS(language="ko"))
        samples = object()
        with patch.object(faster_worker, "read_audio", return_value=samples) as reader:
            raw = faster_worker.decode(model, "file.mp4")
        reader.assert_called_once_with("file.mp4")
        self.assertIs(model.transcribe.call_args.args[0], samples)
        kwargs = model.transcribe.call_args.kwargs
        self.assertFalse(kwargs["vad_filter"])
        self.assertTrue(kwargs["word_timestamps"])
        self.assertFalse(kwargs["condition_on_previous_text"])
        self.assertEqual(kwargs["language"], "ko")
        with patch.object(faster, "identity", return_value="test"), patch.object(
                faster, "infer", return_value=(raw, "cpu", None)):
            aid = stt.run_stt_analysis(self.db, self.root, run_id="r1", video_id="v1", config=self.config)
        self.assertEqual(self.db.execute("SELECT engine_name FROM stt_analyses").fetchone()[0], "faster-whisper")
        self.assertEqual(tuple(self.db.execute("SELECT text,start_ms FROM stt_words").fetchone()), ("발화", 1230))
        self.assertEqual(select_candidates(self.db, run_id="r1", stt_analysis_id=aid), ["c1"])

    def test_bad_audio_never_enters_transcription(self):
        import sys
        model = Mock()
        with patch.dict(sys.modules, numpy=Mock()), patch.object(faster_worker.subprocess, "run") as run:
            for code, data in [(1, b""), (0, b""), (0, b"abc")]:
                run.return_value = NS(returncode=code, stdout=data, stderr=b"bad track")
                with self.assertRaises((RuntimeError, ValueError)):
                    faster_worker.decode(model, "bad.mp4")
        model.transcribe.assert_not_called()

    def test_first_track_mono_float32_16k(self):
        import sys
        import struct
        np = Mock()
        np.isfinite.return_value.all.return_value = True
        data = struct.pack("<ff", -.25, .5)
        with patch.dict(sys.modules, numpy=np), patch.object(faster_worker.subprocess, "run") as run:
            run.return_value = NS(returncode=0, stdout=data)
            self.assertIs(faster_worker.read_audio("input file.mp4"), np.frombuffer.return_value)
            np.frombuffer.assert_called_once_with(data, dtype="<f4")
            command = run.call_args.args[0]
            for key, value in [("-map","0:a:0"), ("-ac","1"), ("-ar","16000"), ("-f","f32le")]:
                self.assertEqual(command[command.index(key)+1], value)

    def test_cut_word_deferred(self):
        segment = stt.SttSegment(800, 5000, "발화", (stt.SttWord(800, 1250, "발화"),))
        aid = stt.run_stt_analysis(self.db, self.root, run_id="r1", video_id="v1",
            config=self.config, transcriber=lambda *_: stt.SttResult((segment,)))
        self.assertFalse(select_candidates(self.db, run_id="r1", stt_analysis_id=aid))
        self.assertEqual(self.db.execute("SELECT reason FROM clip_selection_decisions").fetchone()[0], "word_boundary_cut")

    def test_vad_resets_state_without_reloading(self):
        from emolabel2.vad import silero
        import sys
        library = Mock()
        library.get_speech_timestamps.return_value = []
        self.addCleanup(silero._model.cache_clear)
        (self.root / "data/work").mkdir()
        with patch.dict(sys.modules, silero_vad=library), patch.object(silero, "convert_to_pcm16k_mono"), \
                patch.object(silero, "_load_audio_tensor"):
            for _ in range(2):
                silero.detect_speech(self.db, self.root, self.clip, run_id="r1")
        library.load_silero_vad.assert_called_once()
        self.assertEqual(library.load_silero_vad.return_value.reset_states.call_count, 2)

    def test_worker_reuses_process_for_two_videos(self):
        import io
        process = Mock()
        process.poll.return_value = None
        process.stdin = io.StringIO()
        process.stdout = io.StringIO('{}\n{}\n')
        with patch.object(faster, "_process", None), patch.object(faster, "_key", None), \
                patch.object(faster.subprocess, "Popen", return_value=process) as start:
            try:
                for source in ("first.mp4", "second.mp4"):
                    faster._request(self.root, "hash", "cpu", source)
                start.assert_called_once()
                self.assertEqual(len(process.stdin.getvalue().splitlines()), 2)
            finally:
                faster.close()

    def test_rejected_never_delivered(self):
        with self.db:
            self.db.execute("INSERT INTO reviews VALUES ('c1','rejected',NULL,0,'now','noise')")
        with patch.object(handoff, "publish") as publish:
            self.assertEqual(handoff.deliver(self.db, self.root, "v1", ["c1"]), {})
            publish.assert_not_called()

    def test_cpu_worker_uses_int8_without_gpu_probe(self):
        import sys
        import io
        ct = Mock()
        ct.get_supported_compute_types.return_value = {"int8"}
        fw = Mock()
        backend = fw.WhisperModel.return_value.model
        backend.device = "cpu"
        backend.compute_type = "int8_float32"
        (self.root / "tokenizer.json").write_text("{}")
        with patch.dict(sys.modules, ctranslate2=ct, faster_whisper=fw), \
                patch.object(sys, "stdin", io.StringIO("")), \
                patch.object(faster_worker, "version", side_effect=["1.2.1", "4.8.2"]):
            faster_worker.main(str(self.root), "cpu")
        ct.get_supported_compute_types.assert_called_once_with("cpu")
        ct.get_cuda_device_count.assert_not_called()
        self.assertEqual(fw.WhisperModel.call_args.kwargs["compute_type"], "int8")
        self.assertEqual(fw.WhisperModel.call_args.kwargs["device"], "cpu")

    def test_cpu_mode_does_not_launch_gpu_even_once(self):
        with patch.object(faster, "identity", return_value="x"), \
                patch.object(faster, "_request", return_value={}) as request:
            self.assertEqual(faster.infer(self.root, self.clip, "cpu"), ({}, "cpu", None))
        request.assert_called_once_with(self.root, "x", "cpu", self.clip)

    def test_cuda_failure_stays_cpu(self):
        with patch.object(faster, "_cpu_reason", None), patch.object(faster, "identity", return_value="x"), \
                patch.object(faster, "_request", side_effect=[RuntimeError("oom"), {}, {}]) as request:
            for _ in range(2):
                self.assertEqual(faster.infer(self.root, self.clip, "auto")[1:], ("cpu", "oom"))
            self.assertEqual([call.args[2] for call in request.call_args_list], ["cuda", "cpu", "cpu"])

    def test_worker_serializes_numeric_scalars_without_guessing(self):
        import json
        scalar = NS(item=lambda: 0.875)
        self.assertEqual(json.dumps({"probability": scalar}, default=faster_worker._scalar),
                         '{"probability": 0.875}')
        with self.assertRaises(TypeError):
            faster_worker._scalar(object())

    def test_cuda_error_preserved_if_cpu_also_fails(self):
        from contextlib import redirect_stdout
        import io
        log = io.StringIO()
        with patch.dict(os.environ, EMOLABEL_TURBO_DIAGNOSTICS="1"), \
                patch.object(faster, "_cpu_reason", None), patch.object(faster, "identity", return_value="x"), \
                patch.object(faster, "_request", side_effect=[OSError("missing cuda library"), RuntimeError("cpu failed")]), \
                redirect_stdout(log):
            with self.assertRaisesRegex(RuntimeError, "cpu failed"):
                faster.infer(self.root, self.clip, "auto")
        self.assertIn("cuda=FAIL fallback=cpu reason=missing cuda library", log.getvalue())

    def test_extract_never_runs_classifiers(self):
        with patch.dict(os.environ, EMOLABEL_SER_ENABLED="1"), \
                patch("emolabel2.pipeline.run_vad_pipeline", return_value=1), \
                patch("emolabel2.pipeline.run_stt_analysis", return_value=1) as asr, \
                patch("emolabel2.pipeline.select_candidates", return_value=["c1"]), \
                patch("emolabel2.quality.assess_video") as qc, patch.object(handoff, "deliver", return_value={"c1":"file"}), \
                patch("emolabel2.pipeline.prelabel_candidates") as emotion, \
                patch("emolabel2.supplement.repair") as gender, patch("emolabel2.emotion.ser.backfill") as ser:
            result = run_automatic_pipeline(self.db, self.root, video_id="v1", extract_only=True)
            self.assertEqual(result["selected_candidate_ids"], ["c1"])
            self.assertEqual(asr.call_args.kwargs["config"], self.config)
            qc.assert_called_once()
            for func in (emotion, gender, ser):
                func.assert_not_called()

    def test_reuse_download_only_in_explicit_team_url_mode(self):
        downloads = {"items":[{"output_path":"data/inbox/batch/a.mp4","status":"skipped_existing"}]}
        with patch("emolabel2.web.service.download_registered_urls", return_value=downloads), \
                patch("emolabel2.web.service.run_batch") as batch:
            for team in (True, False):
                run_url_workflow(self.db, self.root, {"urls":["https://youtu.be/abcdefghijk"], "batch_id":"test"}, team=team)
                self.assertEqual(batch.call_args.kwargs["config"].extract_only, team)
                self.assertEqual(bool(batch.call_args.kwargs["source_paths"]), team)
        self.assertNotIn("extract_only", BatchConfig("", "").to_json())

    def prepare(self):
        with self.db:
            self.db.execute("UPDATE candidates SET file_hash=?", (sha256_file(self.clip),))

    def test_no_overwrite_or_duplicate(self):
        self.clip.write_bytes(b"synthetic")
        self.prepare()
        with patch.object(handoff, "verify"):
            for _ in range(2):
                path = Path(handoff.deliver(self.db, self.root, "v1", ["c1"])["c1"])
            self.assertEqual(path.name, "v1_000001000_000005000.mp4")
            self.assertEqual(list(path.parent.iterdir()), [path])
            path.write_bytes(b"conflict")
            with self.assertRaisesRegex(RuntimeError, "conflicting"):
                handoff.deliver(self.db, self.root, "v1", ["c1"])
            self.assertEqual(self.clip.read_bytes(), b"synthetic")
            self.assertEqual(path.read_bytes(), b"conflict")

    def test_failed_decode_leaves_no_delivery(self):
        self.clip.write_bytes(b"corrupt")
        self.prepare()
        with patch.object(handoff, "verify", side_effect=ValueError("bad stream")):
            with self.assertRaisesRegex(RuntimeError, "bad stream"):
                handoff.deliver(self.db, self.root, "v1", ["c1"])
        self.assertFalse(list((self.root / "data/team_mp4").iterdir()))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_real_decode_and_missing_audio(self):
        cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=25"]
        subprocess.run(cmd + ["-t", "4", "-c:v", "mpeg4", str(self.clip)], check=True)
        with self.assertRaisesRegex(ValueError, "audio"):
            handoff.verify(self.clip, 4000)
        good = self.clip.with_name("audio.mp4")
        subprocess.run(cmd + ["-f", "lavfi", "-i", "sine=frequency=440", "-t", "4",
                              "-c:v", "mpeg4", "-c:a", "aac", str(good)], check=True)
        handoff.verify(good, 4000)

    def test_stt_thread_bounds_and_override(self):
        with patch.dict(os.environ, {"EMOLABEL_STT_THREADS": "6"}):
            self.assertEqual(faster._stt_threads(), 6)
            self.assertEqual(faster_worker._cpu_threads(), 6)
        with patch.dict(os.environ, {"EMOLABEL_STT_THREADS": "999"}):
            self.assertEqual(faster._stt_threads(), 16)
            self.assertEqual(faster_worker._cpu_threads(), 16)
        with patch.dict(os.environ, {"EMOLABEL_STT_THREADS": "0"}):
            self.assertEqual(faster._stt_threads(), 1)
            self.assertEqual(faster_worker._cpu_threads(), 1)
