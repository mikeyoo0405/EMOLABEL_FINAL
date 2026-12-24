"""Regression tests for Phase 2-C: probabilities, review provenance, batch stats, and human comparison."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import analytics
import team_link as link


def _clip_id(vid, start_s, end_s):
    return f"{vid}_{round(start_s * 1000):07d}_{round(end_s * 1000):07d}"


def _probs(happy=0.1, angry=0.1, sad=0.1, neutral=0.6, other=0.1):
    return {"happy": happy, "angry": angry, "sad": sad, "neutral": neutral, "other": other}


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.events_dir = self.root / "integrated/data/automation/review_events"

    def test_probability_mapping_and_invalid_or_failed_omitted(self):
        valid_p = _probs(happy=0.62, angry=0.08, sad=0.10, neutral=0.15, other=0.05)
        result = {
            "text": {"status": "ok", "label": "happy", "probabilities": valid_p},
            "audio": {"status": "failed", "label": None, "probabilities": valid_p},
            "combined": {"status": "abstained", "label": None, "reason": "missing_valid_scores"},
        }
        view = link.display(result)
        self.assertEqual(view["text"]["probabilities"], valid_p)
        # Failed model must never expose probabilities (no 0% fabrication)
        self.assertNotIn("probabilities", view["audio"])
        self.assertNotIn("probabilities", view["combined"])
        self.assertEqual(view["combined"]["reference"], {"modality": "text", "label": "happy"})

        # Invalid probabilities (NaN, bad sum, missing key) must be omitted
        for bad in (
            {"happy": float("nan"), "angry": 0.2, "sad": 0.2, "neutral": 0.2, "other": 0.2},
            {"happy": 0.9, "angry": 0.9, "sad": 0.0, "neutral": 0.0, "other": 0.0},
            {"happy": 0.5, "angry": 0.5},
        ):
            v = link.display({"text": {"status": "ok", "label": "happy", "probabilities": bad}})
            self.assertNotIn("probabilities", v["text"])

    def test_other_and_tied_abstention_preserve_valid_probabilities(self):
        other_p = _probs(happy=0.1, angry=0.1, sad=0.1, neutral=0.1, other=0.6)
        tied_p = _probs(happy=0.4, angry=0.4, sad=0.1, neutral=0.05, other=0.05)
        view = link.display({
            "text": {"status": "abstained", "label": None, "reason": "unsupported_emotion", "probabilities": other_p},
            "audio": {"status": "abstained", "label": None, "reason": "tied_scores", "probabilities": tied_p},
            "combined": {"status": "abstained", "label": None, "reason": "tied_scores", "probabilities": tied_p},
        })
        self.assertEqual(view["text"]["probabilities"], other_p)
        self.assertEqual(view["text"]["reason"], "unsupported_emotion")
        self.assertIsNone(view["text"]["label"])
        self.assertEqual(view["audio"]["probabilities"], tied_p)
        self.assertEqual(view["audio"]["reason"], "tied_scores")
        self.assertEqual(view["combined"]["probabilities"], tied_p)

    def test_empty_batch_zero_denominators_return_none(self):
        stats = analytics.compute_batch_stats(
            "integrated-" + "0" * 24,
            {"clips": []},
            {},
            {},
            clip_id_fn=_clip_id,
            display_fn=link.display,
            reasons_fn=link.public_reasons,
        )
        self.assertEqual(stats["basic"]["total_clips"], 0)
        self.assertIsNone(stats["basic"]["review_progress_pct"])
        self.assertIsNone(stats["ai"]["unresolved_emotion_rate_pct"])
        self.assertIsNone(stats["ai"]["model_agreement"]["agreement_rate_pct"])
        self.assertIsNone(stats["ai"]["transcript"]["reuse_rate_pct"])
        self.assertIsNone(stats["performance"]["avg_total_s"])
        self.assertIsNone(stats["performance"]["wall_elapsed_s"])
        self.assertIsNone(stats["comparison"]["audio"]["match_rate_pct"])
        self.assertIsNone(stats["comparison"]["combined_override"]["override_rate_pct"])

    def test_batch_stats_reasons_agreement_performance_and_comparison(self):
        batch = "integrated-" + "1" * 24
        c1_id = _clip_id("aaaaaaaaaaa", 1, 5)
        c2_id = _clip_id("bbbbbbbbbbb", 2, 6)
        c3_id = _clip_id("ccccccccccc", 3, 7)

        raw_job = {
            "classify_elapsed_s": 12.5,
            "clips": [
                {
                    "video_id": "aaaaaaaaaaa", "start_ms": 1000, "end_ms": 5000,
                    "clip_hash": "h1", "team_status": "ok",
                    "team": {
                        "status": "ok", "analyzed_at": 100, "emotion": "happy",
                        "gender": {"label": "female", "probs": {"female": 0.9, "male": 0.05, "child": 0.05}},
                        "text": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.7, neutral=0.1, angry=0.1, sad=0.05, other=0.05)},
                        "audio": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.6, neutral=0.2, angry=0.1, sad=0.05, other=0.05)},
                        "combined": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.65, neutral=0.15, angry=0.1, sad=0.05, other=0.05)},
                        "review_reasons": [],
                        "transcript_source": "provided",
                        "timings_s": {"total": 3.0, "decode": 0.2, "gender": 0.8, "emotion": 2.0},
                    },
                },
                {
                    "video_id": "bbbbbbbbbbb", "start_ms": 2000, "end_ms": 6000,
                    "clip_hash": "h2", "team_status": "review",
                    "team": {
                        "status": "review", "analyzed_at": 101, "emotion": "sad",
                        "gender": {"label": "unknown", "probs": {"female": 0.4, "male": 0.4, "child": 0.2}},
                        "text": {"status": "ok", "label": "sad"},
                        "audio": {"status": "ok", "label": "angry"},
                        "combined": {"status": "ok", "label": "sad"},
                        "review_reasons": ["model_disagreement", "gender_uncertain"],
                        "transcript_source": "whisper",
                        "timings_s": {"total": 5.0, "decode": 0.4, "asr": 1.6, "gender": 1.0, "emotion": 2.0},
                    },
                },
                {
                    "video_id": "ccccccccccc", "start_ms": 3000, "end_ms": 7000,
                    "clip_hash": "h3", "team_status": "error",
                    "team": {
                        "status": "error", "analyzed_at": 102, "emotion": None,
                        "gender": {"label": "unknown", "probs": None},
                        "text": {"status": "failed", "label": None},
                        "audio": {"status": "failed", "label": None},
                        "combined": {"status": "abstained", "label": None, "reason": "missing_valid_scores"},
                        "review_reasons": ["asr_failed:RuntimeError", "no_transcript", "gender_uncertain"],
                        "transcript_source": "missing",
                        "timings_s": {"total": 1.0, "decode": 0.3},
                    },
                },
            ],
        }

        # Record verified review events for c1 and c2; leave c3 untracked (e.g. saved manually)
        analytics.record_review_event(
            self.events_dir, clip_id=c1_id, source="auto", batch_id=batch,
            clip_hash="h1", analyzed_at=100, models=link.display(raw_job["clips"][0]["team"]),
        )
        analytics.record_review_event(
            self.events_dir, clip_id=c2_id, source="auto", batch_id=batch,
            clip_hash="h2", analyzed_at=101, models=link.display(raw_job["clips"][1]["team"]),
        )
        annotations = {
            c1_id: {"labels": {"emotion": "happy"}},   # agrees with text, audio, combined
            c2_id: {"labels": {"emotion": "angry"}},   # agrees with audio, disagrees with text & combined
            c3_id: {"labels": {"emotion": "neutral"}}, # saved without tracked review event -> excluded!
        }
        events = {k: analytics.read_review_events(self.events_dir, k) for k in (c1_id, c2_id, c3_id)}

        stats = analytics.compute_batch_stats(
            batch, raw_job, annotations, events,
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        self.assertEqual(stats["basic"]["total_clips"], 3)
        self.assertEqual(stats["basic"]["ok_count"], 1)
        self.assertEqual(stats["basic"]["review_needed_count"], 1)
        self.assertEqual(stats["basic"]["error_count"], 1)
        self.assertEqual(stats["basic"]["saved_count"], 3)
        self.assertEqual(stats["basic"]["review_progress_pct"], 100.0)

        # Model-to-model agreement: 2 eligible (c1 agreed, c2 disagreed) -> 50.0%
        self.assertEqual(stats["ai"]["model_agreement"]["eligible_count"], 2)
        self.assertEqual(stats["ai"]["model_agreement"]["agreed_count"], 1)
        self.assertEqual(stats["ai"]["model_agreement"]["agreement_rate_pct"], 50.0)

        # Multi-label review reasons: gender_uncertain appears on c2 & c3 -> count 2
        self.assertTrue(stats["ai"]["review_reasons"]["multi_count"])
        self.assertEqual(stats["ai"]["review_reasons"]["counts"]["gender_uncertain"], 2)
        self.assertEqual(stats["ai"]["review_reasons"]["counts"]["asr_failed"], 1)

        # Transcript reuse: 1/3 provided, 1 whisper
        self.assertEqual(stats["ai"]["transcript"]["provided_count"], 1)
        self.assertEqual(stats["ai"]["transcript"]["whisper_count"], 1)
        self.assertEqual(stats["ai"]["transcript"]["reuse_rate_pct"], 33.3)

        # Performance: sum_clip_total_s (9.0) distinct from wall_elapsed_s (12.5)
        self.assertEqual(stats["performance"]["avg_total_s"], 3.0)
        self.assertEqual(stats["performance"]["avg_asr_s"], 1.6)
        self.assertEqual(stats["performance"]["sample_counts"]["asr"], 1)
        self.assertEqual(stats["performance"]["sum_clip_total_s"], 9.0)
        self.assertEqual(stats["performance"]["wall_elapsed_s"], 12.5)

        # AI vs Human comparison: 2 tracked, 1 untracked excluded
        comp = stats["comparison"]
        self.assertEqual(comp["tracked_saved_count"], 2)
        self.assertEqual(comp["untracked_saved_count"], 1)
        self.assertEqual(comp["audio"]["match_rate_pct"], 100.0)      # 2/2
        self.assertEqual(comp["text"]["match_rate_pct"], 50.0)        # 1/2
        self.assertEqual(comp["combined"]["match_rate_pct"], 50.0)    # 1/2
        self.assertEqual(comp["combined_override"]["override_rate_pct"], 50.0)  # 1/2

    def test_cross_batch_and_manual_events_never_mix_or_misattribute(self):
        batch_a = "integrated-" + "a" * 24
        batch_b = "integrated-" + "b" * 24
        cid = _clip_id("abcdefghijk", 1, 4)

        clip_a = {
            "video_id": "abcdefghijk", "start_ms": 1000, "end_ms": 4000,
            "clip_hash": "h1", "team_status": "ok",
            "team": {"status": "ok", "analyzed_at": 100, "emotion": "sad",
                     "text": {"status": "ok", "label": "sad"},
                     "audio": {"status": "ok", "label": "sad"},
                     "combined": {"status": "ok", "label": "sad"}},
        }
        clip_b = {
            "video_id": "abcdefghijk", "start_ms": 1000, "end_ms": 4000,
            "clip_hash": "h1", "team_status": "ok",
            "team": {"status": "ok", "analyzed_at": 200, "emotion": "happy",
                     "text": {"status": "ok", "label": "happy"},
                     "audio": {"status": "ok", "label": "happy"},
                     "combined": {"status": "ok", "label": "happy"}},
        }

        # User opened Batch A, didn't save, then opened Batch B and saved "happy".
        analytics.record_review_event(
            self.events_dir, clip_id=cid, source="auto", batch_id=batch_a,
            clip_hash="h1", analyzed_at=100, models=link.display(clip_a["team"]),
        )
        analytics.record_review_event(
            self.events_dir, clip_id=cid, source="auto", batch_id=batch_b,
            clip_hash="h1", analyzed_at=200, models=link.display(clip_b["team"]),
        )
        events = {cid: analytics.read_review_events(self.events_dir, cid)}
        ann = {cid: {"labels": {"emotion": "happy"}}}

        stats_a = analytics.compute_batch_stats(
            batch_a, {"clips": [clip_a]}, ann, events,
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        stats_b = analytics.compute_batch_stats(
            batch_b, {"clips": [clip_b]}, ann, events,
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        # Batch A must NOT claim credit; Batch B gets 100% match.
        self.assertEqual(stats_a["comparison"]["tracked_saved_count"], 0)
        self.assertEqual(stats_a["comparison"]["untracked_saved_count"], 1)
        self.assertEqual(stats_b["comparison"]["tracked_saved_count"], 1)
        self.assertEqual(stats_b["comparison"]["combined"]["match_rate_pct"], 100.0)

        # If a manual prelabel occurred last, Batch B must also NOT claim credit.
        analytics.record_review_event(self.events_dir, clip_id=cid, source="manual", batch_id=None)
        events_after_manual = {cid: analytics.read_review_events(self.events_dir, cid)}
        stats_b2 = analytics.compute_batch_stats(
            batch_b, {"clips": [clip_b]}, ann, events_after_manual,
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        self.assertEqual(stats_b2["comparison"]["tracked_saved_count"], 0)
        self.assertEqual(stats_b2["comparison"]["untracked_saved_count"], 1)

    def test_review_records_provenance_and_protects_manual_and_saved(self):
        data = self.root / "data"
        (data / "team_mp4").mkdir(parents=True)
        clip_path = data / "team_mp4/abcdefghijk_000001000_000004000.mp4"
        clip_path.write_bytes(b"fixture")
        dest = data / "clip"
        cid = "abcdefghijk_0001000_0004000"
        store = SimpleNamespace(
            make_clip_id=lambda *args: cid, clip_dir=lambda k: dest,
            clip_video_path=lambda k: dest / "clip.mp4", clip_wav_path=lambda k: dest / "audio_16k.wav",
            read_annotation=lambda k: {} if (dest / "annotation.json").exists() else None,
            read_prelabels=lambda k: json.loads((dest / "prelabels.json").read_bytes()),
        )
        app = SimpleNamespace(store=store, qc=SimpleNamespace(run=lambda *a: {}),
                              media=SimpleNamespace(extract_wav16k=lambda s, d, a, b: d.write_bytes(b"wav")))
        row = dict(
            video_id="abcdefghijk", start_ms=1000, end_ms=4000,
            clip_hash=hashlib.sha256(b"fixture").hexdigest(), speech="테스트",
            team={"status": "ok", "speech": "테스트", "analyzed_at": 500,
                  "gender": {"label": "female", "probs": {"female": 0.9, "male": 0.05, "child": 0.05}},
                  "emotion": "happy",
                  "text": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.8, neutral=0.05, angry=0.05, sad=0.05, other=0.05)},
                  "audio": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.7, neutral=0.1, angry=0.1, sad=0.05, other=0.05)},
                  "combined": {"status": "ok", "label": "happy", "probabilities": _probs(happy=0.75, neutral=0.075, angry=0.075, sad=0.05, other=0.05)},
                  "review_reasons": [], "transcript_source": "provided"},
        )
        batch = "integrated-" + "9" * 24
        res = link.review(app, row, self.root, batch_id=batch, clip_index=0)
        self.assertEqual(res["gender_probs"]["female"], 0.9)
        events = analytics.read_review_events(self.events_dir, cid)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["batch_id"], batch)
        self.assertEqual(events[0]["analyzed_at"], 500)

        # Once annotation.json exists, review() must raise and NOT append another event.
        (dest / "annotation.json").write_text('{"labels":{"emotion":"happy"}}', encoding="utf8")
        with self.assertRaises(ValueError):
            link.review(app, row, self.root, batch_id=batch, clip_index=0)
        self.assertEqual(len(analytics.read_review_events(self.events_dir, cid)), 1)

    def test_corrupt_event_file_fails_closed_without_wiping_history(self):
        cid = _clip_id("abcdefghijk", 1, 4)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        corrupt_path = self.events_dir / f"{cid}.json"
        corrupt_path.write_text("{corrupt-json", encoding="utf8")
        with self.assertRaises(ValueError):
            analytics.record_review_event(
                self.events_dir, clip_id=cid, source="auto",
                batch_id="integrated-" + "1" * 24, clip_hash="h1", analyzed_at=100,
            )
        self.assertEqual(corrupt_path.read_text(encoding="utf8"), "{corrupt-json")

    def test_missing_clip_hash_or_mismatched_timestamp_fails_closed(self):
        batch = "integrated-" + "2" * 24
        cid = _clip_id("abcdefghijk", 1, 4)
        clip = {
            "video_id": "abcdefghijk", "start_ms": 1000, "end_ms": 4000,
            "clip_hash": "real_hash", "team_status": "ok",
            "team": {"status": "ok", "analyzed_at": 500, "emotion": "happy",
                     "text": {"status": "ok", "label": "happy"},
                     "audio": {"status": "ok", "label": "happy"},
                     "combined": {"status": "ok", "label": "happy"}},
        }
        # Event missing clip_hash -> must NOT match!
        analytics.record_review_event(
            self.events_dir, clip_id=cid, source="auto", batch_id=batch,
            clip_hash=None, analyzed_at=500, models=link.display(clip["team"]),
        )
        events = {cid: analytics.read_review_events(self.events_dir, cid)}
        stats = analytics.compute_batch_stats(
            batch, {"clips": [clip]}, {cid: {"labels": {"emotion": "happy"}}}, events,
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        self.assertEqual(stats["comparison"]["tracked_saved_count"], 0)
        self.assertEqual(stats["comparison"]["untracked_saved_count"], 1)

    def test_performance_includes_collect_and_stage_timings(self):
        batch = "integrated-" + "3" * 24
        raw = {
            "clips": [],
            "collect_elapsed_s": 12.3456,
            "classify_elapsed_s": 4.5,
            "total_elapsed_s": 16.85,
            "stage_timings_s": {
                "download_s": 3.1, "stt_s": 5.2, "videos_analyzed": 2,
            },
        }
        stats = analytics.compute_batch_stats(
            batch, raw, {}, {},
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        perf = stats["performance"]
        self.assertEqual(perf["collect_elapsed_s"], 12.346)
        self.assertEqual(perf["wall_elapsed_s"], 4.5)
        self.assertEqual(perf["total_elapsed_s"], 16.85)
        self.assertEqual(perf["collect_stages_s"], {"download_s": 3.1, "stt_s": 5.2, "videos_analyzed": 2})

        legacy = analytics.compute_batch_stats(
            batch, {"clips": []}, {}, {},
            clip_id_fn=_clip_id, display_fn=link.display, reasons_fn=link.public_reasons,
        )
        self.assertIsNone(legacy["performance"]["collect_elapsed_s"])
        self.assertIsNone(legacy["performance"]["total_elapsed_s"])
        self.assertIsNone(legacy["performance"]["collect_stages_s"])


if __name__ == "__main__":
    unittest.main()
