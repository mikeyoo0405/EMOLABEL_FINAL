"""Batch classification of pre-segmented clips; no source or annotation writes."""
import argparse
import csv
import json
import math
import re
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import tempfile
from time import perf_counter
import wave

from app import asr, config, emotion, gender, media
from app.emotion_scores import AUDIO_MODEL, TEXT_MODEL, mean_fusion, validate_scored
from tools.emotion_worker import EmotionWorkers

SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
REASONS = {
    "model_unavailable", "invalid_configuration", "missing_input", "inference_failed",
    "timeout", "invalid_output", "unsupported_emotion", "tied_scores",
    "missing_valid_scores", "unexpected_model", "invalid_scores",
}
GENDER_CLASSES = {"female", "male", "child"}


def _gender_record(result, flags):
    if result["engine"] == "f0-heuristic":
        flags.append("gender_f0_fallback")
        return {"engine": "f0-heuristic", "label": "unknown", "probs": None}
    probs = result["probs"]
    if (not isinstance(probs, dict) or set(probs) != GENDER_CLASSES
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                   for v in probs.values())
            or not math.isclose(sum(probs.values()), 1, abs_tol=0.0002)):
        raise ValueError("Invalid gender probabilities")
    label = max(probs, key=probs.get)
    if (label == "child" or result["label"] != label
            or probs[label] < config.GENDER_CONFIDENCE_THRESHOLD
            or sum(v == probs[label] for v in probs.values()) != 1):
        flags.append("gender_uncertain")
        label = "unknown"
    # Do not share inferred age, fallback exceptions, or a local checkpoint path.
    engine = result["engine"]
    if engine != "audeering/wav2vec2-large-robust-24-ft-age-gender":
        engine = "configured-gender-model"
    return {"engine": engine, "label": label, "probs": probs}


def _validated_emotion(record, kind):
    expected = TEXT_MODEL if kind == "text" else AUDIO_MODEL
    if record.get("status") == "failed":
        return record
    if record.get("model_id") != expected:
        return {"status": "failed", "label": None, "reason": "unexpected_model"}
    try:
        validate_scored(record, kind)
    except (ValueError, TypeError, KeyError):
        return {"status": "failed", "label": None, "reason": "invalid_scores"}
    return record


def _finite_nonneg(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _public_timings(value):
    if (isinstance(value, dict) and set(value) == {"model_load", "inference"}
            and all(_finite_nonneg(v) is not None for v in value.values())):
        return {"model_load": value["model_load"], "inference": value["inference"]}
    return None


def _public_record(record, kind):
    """Whitelist output fields; never publish paths, settings or transcript text."""
    expected = {"audio": AUDIO_MODEL, "text": TEXT_MODEL, "combined": "mean-score"}[kind]
    status = record["status"]
    failed = status == "failed"
    reason = record.get("reason")
    if reason is None:
        safe_reason = None
    elif isinstance(reason, str) and reason in REASONS:
        safe_reason = reason
    else:
        safe_reason = "inference_failed" if failed else "model_abstained"
    version = record.get("version")
    if not isinstance(version, str) or not (version == "1" if kind == "combined" else re.fullmatch(r"[0-9a-f]{40}", version)):
        version = None
    try:
        diagnostic = emotion._validated_diagnostic(record["diagnostic"]) if record.get("diagnostic") else None
    except (TypeError, ValueError):
        diagnostic = None
    return {
        "model_id": expected if record.get("model_id") == expected else None,
        "version": version if record.get("model_id") == expected else None,
        "status": status,
        "label": None if failed else record.get("label"),
        "reason": safe_reason,
        "diagnostic": diagnostic,
        "probabilities": None if failed else record.get("probabilities"),
        "native_scores": record.get("scores") if kind != "combined" and not failed else None,
        "label_map_version": None if failed else record.get("label_map_version"),
        "elapsed_s": _finite_nonneg(record.get("elapsed_s")),
        "timings_s": None if failed else _public_timings(record.get("timings_s")),
        **({"weights": None if failed else record.get("weights")} if kind == "combined" else {}),
    }


def _has_signal(wav):
    with wave.open(str(wav)) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
            raise ValueError("Unexpected PCM format")
        while chunk := stream.readframes(16384):
            if any(chunk):
                return True
    return False


def predict(path, clip_id, transcript="", check_only=False, *, auto_asr=True, runner=None,
            on_transcript=None):
    row = dict(clip_path=clip_id, status="error", gender=None, emotion=None,
               source=None, transcript_source=None, review_reasons=[], auto_accept=False,
               timings_s={})
    flags, times = row["review_reasons"], row["timings_s"]
    total = perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            started = perf_counter()
            try:
                meta = media.probe(path)
                if not meta["audio_codec"]:
                    flags.append("no_audio")
                    row["status"] = "review"
                    return row
                duration = meta["duration_s"]
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("Invalid duration")
                if duration < 0.0005:
                    flags.append("audio_too_short")
                    row["status"] = "review"
                    return row
                media.extract_wav16k(path, wav, 0, duration)
                if not _has_signal(wav):
                    flags.append("digital_silence")
                    row["status"] = "review"
                    return row
            except Exception as exc:
                flags.append("decode_failed:" + type(exc).__name__)
                return row
            finally:
                times["decode"] = round(perf_counter() - started, 6)
            if check_only:
                row["status"] = "checked"
                return row

            transcript = transcript.strip()
            if transcript:
                try:
                    transcript.encode("utf-8")
                except UnicodeEncodeError:
                    transcript = ""
                    flags.append("invalid_transcript_encoding")
            row["transcript_source"] = "provided" if transcript else "missing"
            if not transcript and auto_asr:
                started = perf_counter()
                try:
                    transcript = asr.transcribe(wav)["text"].strip()
                    if transcript:
                        row["transcript_source"] = "whisper"
                    else:
                        flags.append("asr_empty")
                except Exception as exc:
                    flags.append("asr_failed:" + type(exc).__name__)
                finally:
                    times["asr"] = round(perf_counter() - started, 6)
            if not transcript:
                flags.append("no_transcript")
            if callable(on_transcript):
                on_transcript(transcript)

            started = perf_counter()
            try:
                row["gender"] = _gender_record(gender.predict(wav), flags)
            except Exception as exc:
                flags.append("gender_failed:" + type(exc).__name__)
            finally:
                times["gender"] = round(perf_counter() - started, 6)

            started = perf_counter()
            try:
                result = emotion.classify(
                    dict(clip_id=clip_id, input_tag="segmented_clip",
                         wav_path=str(wav), transcript=transcript),
                    fusion_mode="mean-v1", runner=runner,
                )
                audio = _validated_emotion(result["audio"], "audio")
                text = _validated_emotion(result["text"], "text")
                combined = mean_fusion(text, audio)
                modality_elapsed = [v for v in (_finite_nonneg(audio.get("elapsed_s")),
                                                _finite_nonneg(text.get("elapsed_s"))) if v is not None]
                if modality_elapsed:
                    combined["elapsed_s"] = round(sum(modality_elapsed), 6)
                if audio["status"] == text["status"] == "ok" and audio["label"] != text["label"]:
                    flags.append("model_disagreement")
                for kind, record in (("audio", audio), ("text", text), ("combined", combined)):
                    row[kind] = _public_record(record, kind)
                    if (kind == "audio" or transcript) and record["status"] != "ok":
                        flags.append(f"{kind}_{record['status']}")
                        if row[kind]["reason"]:
                            flags.append(f"{kind}:{row[kind]['reason']}")
                        if row[kind]["diagnostic"]:
                            flags.append(f"{kind}:{row[kind]['diagnostic']['code']}")
                source = "combined" if transcript else "audio"
                if row[source]["status"] == "ok":
                    row.update(emotion=row[source]["label"], source=source)
                else:
                    flags.append(source + "_unresolved")
            except Exception as exc:
                flags.append("emotion_failed:" + type(exc).__name__)
            finally:
                times["emotion"] = round(perf_counter() - started, 6)

            gender_ok = row["gender"] and row["gender"]["engine"] != "f0-heuristic"
            emotion_ok = any(row.get(k, {}).get("status") in {"ok", "abstained"}
                             for k in ("audio", "text"))
            row["status"] = ("error" if not gender_ok and not emotion_ok else
                             "review" if flags else "ok")
            return row
    finally:
        times["total"] = round(perf_counter() - total, 6)


def _csv_path(key):
    # Spreadsheet programs may interpret a filename as a formula.
    if key.startswith(("\t", "\r", "\n")) or key.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + key
    return key


def _is_safe_clip(path: Path, root: Path) -> bool:
    if not path.is_file() or path.is_symlink() or path.suffix.lower() not in SUFFIXES:
        return False
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction) and is_junction():
        return False
    try:
        return path.resolve().is_relative_to(root)
    except OSError:
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory of already selected clips")
    parser.add_argument("--output", type=Path, required=True, help="New output directory, outside input")
    parser.add_argument("--transcripts", type=Path, help="Optional JSON mapping relative paths to transcripts")
    parser.add_argument("--check-only", action="store_true", help="Decode check; no models or ASR")
    parser.add_argument("--no-asr", action="store_true", help="Do not transcribe missing text")
    parser.add_argument("--reuse-emotion-models", action="store_true",
                        help="Opt-in persistent local emotion runners; compare with the default first")
    args = parser.parse_args(argv)
    if args.output.is_symlink():
        parser.error("Output must not be a symlink")
    root = args.input.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        parser.error("Input must be a directory")
    if output == root or root in output.parents:
        parser.error("Output must be outside the input directory")
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    try:
        texts = json.loads(args.transcripts.read_text(encoding="utf-8-sig"),
                           object_pairs_hook=emotion._unique_fields) if args.transcripts else {}
    except (OSError, ValueError):
        parser.error("Invalid or unreadable transcript JSON")
    if not isinstance(texts, dict) or not all(isinstance(v, str) for v in texts.values()):
        parser.error("Expected JSON object mapping relative paths to strings")
    try:
        for k, v in texts.items():
            k.encode("utf-8")
            v.encode("utf-8")
    except UnicodeEncodeError:
        parser.error("Transcript JSON contains invalid UTF-8 surrogate characters")
    paths = sorted(p for p in root.rglob("*") if _is_safe_clip(p, root))
    if not paths:
        parser.error("No clips found")
    keys = {p.relative_to(root).as_posix() for p in paths}
    if set(texts) - keys:
        parser.error("Transcript keys must match clip-relative paths (use / separators)")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with EmotionWorkers() if args.reuse_emotion_models and not args.check_only else nullcontext() as runner:
        for i, path in enumerate(paths, 1):
            key = path.relative_to(root).as_posix()
            row = predict(path, key, texts.get(key, ""), args.check_only,
                          auto_asr=not args.no_asr, runner=runner)
            rows.append(row)
            print(f"[{i}/{len(paths)}] {row['status']} ({row['timings_s']['total']:.2f}s)", flush=True)
    # Serialize before creating final files; invalid non-finite data cannot create a partial JSON.
    payload = json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with (output / "prelabels.json").open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["clip_path", "status", "gender", "emotion", "source", "transcript_source",
                      "review_reasons", "total_s"])
        for r in rows:
            out.writerow([_csv_path(r["clip_path"]), r["status"], (r["gender"] or {}).get("label"),
                          r["emotion"], r["source"], r["transcript_source"],
                          "|".join(r["review_reasons"]), r["timings_s"]["total"]])
    print(dict(Counter(r["status"] for r in rows)))
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
