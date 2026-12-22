import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from app.emotion_scores import AUDIO_CLASSES, AUDIO_MODEL, TEXT_CLASSES, TEXT_MODEL, scored_reply
from tools import classify_clips as c


def make_wav(src, dest, start, duration):
    with wave.open(str(dest), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x00" * 16000)


def prediction(kind, **values):
    classes = TEXT_CLASSES if kind == "text" else AUDIO_CLASSES
    native = dict.fromkeys(classes, 0.0) | values
    result = scored_reply(kind, native, "a" * 40)
    label = result["label"]
    return dict(result, model_id=TEXT_MODEL if kind == "text" else AUDIO_MODEL,
                version="a" * 40, status="abstained" if label == "abstain" else "ok",
                label=None if label == "abstain" else label)


class ClipTests(unittest.TestCase):
    def setUp(self):
        def mock(mod, method, **opts):
            p = patch.object(mod, method, **opts)
            self.addCleanup(p.stop)
            return p.start()
        self.probe = mock(c.media, "probe", return_value={"audio_codec": "aac", "duration_s": 1})
        mock(c.media, "extract_wav16k", side_effect=make_wav)
        self.g = mock(c.gender, "predict", return_value=dict(
            engine="audeering/wav2vec2-large-robust-24-ft-age-gender",
            label="female", probs={"female": 0.96, "male": 0.03, "child": 0.01}, age_estimate=33))
        self.asr = mock(c.asr, "transcribe", return_value={"text": "자동 전사"})
        self.e = mock(c.emotion, "classify", return_value=dict(
            audio=prediction("audio", happy=0.7, neutral=0.3),
            text=prediction("text", happy=0.4, neutral=0.6)))

    def test_no_text(self):
        row = c.predict(Path("a.mp4"), "a", auto_asr=False)
        self.assertEqual((row["source"], row["status"]), ("audio", "review"))
        self.assertNotIn("age_estimate", row["gender"])
        self.asr.assert_not_called()

    def test_conflict_and_mean(self):
        row = c.predict(Path("a.mp4"), "a", "대사")
        self.assertEqual((row["source"], row["emotion"]), ("combined", "happy"))
        self.assertIn("model_disagreement", row["review_reasons"])
        self.assertAlmostEqual(row["combined"]["probabilities"]["happy"], 0.55)
        self.assertEqual(row["combined"]["weights"], {"text": 0.5, "audio": 0.5})
        self.assertEqual(self.e.call_args.kwargs["fusion_mode"], "mean-v1")
        self.asr.assert_not_called()
        self.assertEqual(row["transcript_source"], "provided")
        self.assertNotIn("대사", json.dumps(row, ensure_ascii=False))

    def test_automatic_asr(self):
        row = c.predict(Path("a.mp4"), "a", "  ")
        self.asr.assert_called_once()
        self.assertEqual(self.e.call_args.args[0]["transcript"], "자동 전사")
        self.assertEqual(row["transcript_source"], "whisper")
        self.assertEqual(row["source"], "combined")

    def test_asr_empty_or_failed(self):
        for failure in (False, True):
            self.asr.return_value = {"text": ""}
            self.asr.side_effect = RuntimeError("private path") if failure else None
            row = c.predict(Path("a.mp4"), "a")
            self.assertEqual((row["source"], row["status"]), ("audio", "review"))
            self.assertIn("asr_failed:RuntimeError" if failure else "asr_empty", row["review_reasons"])
            self.assertNotIn("private path", json.dumps(row))

    def test_failure(self):
        self.e.side_effect = RuntimeError()
        row = c.predict(Path("a.mp4"), "a", "provided")
        self.assertEqual(row["gender"]["label"], "female")
        self.assertEqual(row["status"], "review")

    def test_fallback_and_child(self):
        self.g.return_value = dict(engine="f0-heuristic", label="male", probs=None)
        self.assertEqual(c.predict(Path("a.mp4"), "a")["gender"]["label"], "unknown")
        self.g.return_value = dict(engine="model", label="unknown",
                                   probs={"female": 0.1, "male": 0.1, "child": 0.8})
        row = c.predict(Path("a.mp4"), "a")
        self.assertEqual(row["gender"]["label"], "unknown")
        self.assertIn("gender_uncertain", row["review_reasons"])

    def test_invalid_gender_does_not_break_json(self):
        self.g.return_value["probs"]["female"] = float("nan")
        row = c.predict(Path("a.mp4"), "a")
        self.assertIsNone(row["gender"])
        json.dumps(row, allow_nan=False)

    def test_failed_or_legacy_model_cannot_be_combined(self):
        for record in ({"status": "failed", "reason": "timeout"},
                       {"status": "ok", "label": "happy", "model_id": TEXT_MODEL}):
            self.e.return_value["text"] = record
            row = c.predict(Path("a.mp4"), "a", "provided")
            self.assertIsNone(row["emotion"])
            self.assertEqual(row["combined"]["reason"], "missing_valid_scores")
            self.assertEqual(row["status"], "review")

    def test_other_and_tied_scores(self):
        for audio, text, reason in (
            (prediction("audio", fearful=1), prediction("text", fear=1), "unsupported_emotion"),
            (prediction("audio", happy=1), prediction("text", sad=1), "tied_scores"),
        ):
            self.e.return_value = dict(audio=audio, text=text)
            row = c.predict(Path("a.mp4"), "a", "provided")
            self.assertEqual(row["combined"]["reason"], reason)
            self.assertIsNone(row["emotion"])
            self.assertIn("combined:" + reason, row["review_reasons"])

    def test_all_models_failed(self):
        self.g.side_effect = RuntimeError()
        self.e.return_value = dict(audio={"status": "failed"}, text={"status": "failed"})
        self.assertEqual(c.predict(Path("a.mp4"), "a", "provided")["status"], "error")

    def test_check_only_never_infers(self):
        row = c.predict(Path("a.mp4"), "a", check_only=True)
        self.assertEqual(row["status"], "checked")
        self.g.assert_not_called()
        self.e.assert_not_called()
        self.asr.assert_not_called()
        self.probe.return_value["audio_codec"] = None
        self.assertEqual(c.predict(Path("a.mp4"), "a", check_only=True)["review_reasons"], ["no_audio"])

    def test_digital_silence_and_decode_failure(self):
        def silent_wav(src, dest, start, duration):
            with wave.open(str(dest), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(b"\x00\x00" * 16000)
        c.media.extract_wav16k.side_effect = silent_wav
        row = c.predict(Path("silent.mp4"), "silent.mp4")
        self.assertEqual((row["status"], row["review_reasons"]), ("review", ["digital_silence"]))
        self.probe.side_effect = RuntimeError("private absolute path")
        row = c.predict(Path("bad.mp4"), "bad.mp4")
        self.assertEqual((row["status"], row["review_reasons"]), ("error", ["decode_failed:RuntimeError"]))
        self.asr.assert_not_called()
        self.e.assert_not_called()

    def test_relative_paths_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            for name in ("a", "b"):
                (clips / name).mkdir(parents=True)
                (clips / name / "same.mp4").write_bytes(b"keep")
            transcript = root / "texts.json"
            transcript.write_text(json.dumps({"b/same.mp4": "provided"}), encoding="utf-8")
            output = root / "output"
            args = ["--input", str(clips), "--output", str(output), "--transcripts", str(transcript)]
            self.assertEqual(c.main(args), 0)
            rows = json.loads((output / "prelabels.json").read_text(encoding="utf-8"))
            self.assertEqual([r["clip_path"] for r in rows], ["a/same.mp4", "b/same.mp4"])
            self.assertEqual([r["transcript_source"] for r in rows], ["whisper", "provided"])
            with (output / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual([r["clip_path"] for r in csv.DictReader(stream)], [r["clip_path"] for r in rows])
            self.assertEqual((clips / "a/same.mp4").read_bytes(), b"keep")
            with self.assertRaises(SystemExit):
                c.main(args)
            with self.assertRaises(SystemExit):
                c.main(["--input", str(clips), "--output", str(clips / "results")])
            transcript.write_text('{"same.mp4":"wrong path"}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                c.main(["--input", str(clips), "--output", str(root / "new"),
                        "--transcripts", str(transcript)])
            self.assertFalse((root / "new").exists())

    def test_public_record_strips_failed_fields_and_sanitizes_reason(self):
        bad = {
            "model_id": TEXT_MODEL, "version": "a" * 40, "status": "failed",
            "label": "happy", "reason": ["unhashable"],
            "probabilities": {"happy": 1.0}, "scores": {"happy": 1.0},
            "label_map_version": "v1", "elapsed_s": float("nan"),
            "timings_s": {"model_load": 0.1, "inference": 0.2}, "weights": {"text": 0.5},
        }
        pub = c._public_record(bad, "text")
        self.assertIsNone(pub["label"])
        self.assertIsNone(pub["probabilities"])
        self.assertIsNone(pub["native_scores"])
        self.assertIsNone(pub["label_map_version"])
        self.assertIsNone(pub["elapsed_s"])
        self.assertIsNone(pub["timings_s"])
        self.assertEqual(pub["reason"], "inference_failed")

    def test_combined_elapsed_short_duration_and_csv_guard(self):
        self.e.return_value = dict(
            audio=prediction("audio", happy=0.7, neutral=0.3) | {"elapsed_s": 0.25},
            text=prediction("text", happy=0.8, neutral=0.2) | {"elapsed_s": 0.15},
        )
        row = c.predict(Path("a.mp4"), "a", "대사")
        self.assertAlmostEqual(row["combined"]["elapsed_s"], 0.4)
        self.probe.return_value = {"audio_codec": "aac", "duration_s": 0.0001}
        short = c.predict(Path("s.mp4"), "s")
        self.assertEqual((short["status"], short["review_reasons"]), ("review", ["audio_too_short"]))
        for dangerous in ("=cmd", "+1", "-1", "@sum", " =x", "\tfoo.mp4", "\rfoo.mp4", "\nfoo.mp4"):
            self.assertEqual(c._csv_path(dangerous), "'" + dangerous)
        self.assertEqual(c._csv_path("normal/clip.mp4"), "normal/clip.mp4")

    def test_surrogate_transcript_rejected_and_error_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = root / "clips"
            clips.mkdir()
            (clips / "a.mp4").write_bytes(b"keep")
            bad_json = root / "bad.json"
            bad_json.write_text('{"a.mp4": "\\ud800"}', encoding="utf-8")
            with self.assertRaises(SystemExit):
                c.main(["--input", str(clips), "--output", str(root / "out1"), "--transcripts", str(bad_json)])
            self.probe.side_effect = RuntimeError("corrupt")
            self.assertEqual(c.main(["--input", str(clips), "--output", str(root / "out2")]), 1)


if __name__ == "__main__":
    unittest.main()
