from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3

from emolabel2.intake.hashing import sha256_file
from emolabel2.media.probe import MediaProbeError, MediaToolNotFoundError, probe_media
from emolabel2.local_files import publish_file
from emolabel2.paths import resolve_inside_project


EMOTIONS = ("neutral", "angry", "sad", "happy")
GENDERS = ("male", "female", "unknown")
QUALITIES = ("A", "B", "C")
FLAGS = ("FACE_MULTI", "SPEAKER_OVERLAP", "NOISE", "TEXT_SHORT")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_legacy_metadata(payload: dict) -> dict:
    try:
        valence, arousal = int(payload["valence"]), int(payload["arousal"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("valence and arousal are required integers") from exc
    gender = str(payload.get("gender", ""))
    annotator = str(payload.get("annotator_id", "")).strip()
    actor = str(payload.get("actor", "")).strip()
    notes = str(payload.get("notes", "")).strip()
    if not 1 <= valence <= 7 or not 1 <= arousal <= 7:
        raise ValueError("valence and arousal must be between 1 and 7")
    if gender not in GENDERS:
        raise ValueError(f"gender must be one of {GENDERS}")
    if not annotator:
        raise ValueError("annotator_id is required")
    return {"valence": valence, "arousal": arousal, "gender": gender, "actor": actor,
            "confidence": None, "quality": None, "ambiguous": None,
            "secondary_emotion": None, "flags": [],
            "annotator_id": annotator, "notes": notes}


def save_legacy_metadata(connection: sqlite3.Connection, candidate_id: str, payload: dict) -> dict:
    values = validate_legacy_metadata(payload)
    if connection.execute("SELECT 1 FROM candidates WHERE candidate_id=?", (candidate_id,)).fetchone() is None:
        raise LookupError(f"candidate not found: {candidate_id}")
    with connection:
        connection.execute(
            """INSERT INTO legacy_annotation_metadata(
               candidate_id, valence, arousal, gender, actor, notes, confidence, quality,
               ambiguous, secondary_emotion, flags_json, annotator_id, metadata_status, saved_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete', ?)
               ON CONFLICT(candidate_id) DO UPDATE SET valence=excluded.valence,
               arousal=excluded.arousal, gender=excluded.gender, actor=excluded.actor,
               notes=excluded.notes, confidence=excluded.confidence, quality=excluded.quality,
               ambiguous=excluded.ambiguous, secondary_emotion=excluded.secondary_emotion,
               flags_json=excluded.flags_json, annotator_id=excluded.annotator_id,
               metadata_status='complete', saved_at=excluded.saved_at""",
            (candidate_id, values["valence"], values["arousal"], values["gender"],
             values["actor"], values["notes"], values["confidence"], values["quality"],
             values["ambiguous"], values["secondary_emotion"],
             json.dumps(values["flags"], ensure_ascii=False), values["annotator_id"], _now()),
        )
    return values


def export_legacy_compatible(connection: sqlite3.Connection, project_root: Path, candidate_id: str) -> Path:
    row = connection.execute(
        """SELECT c.*, v.duration_s AS source_duration_s, r.review_status, r.gold_emotion,
                  m.*, e.destination_path, e.completed_at,
                  (SELECT p.emotion FROM predictions p WHERE p.candidate_id=c.candidate_id
                   ORDER BY p.prediction_id DESC LIMIT 1) AS predicted_emotion,
                  (SELECT p.model_name FROM predictions p WHERE p.candidate_id=c.candidate_id
                   ORDER BY p.prediction_id DESC LIMIT 1) AS prediction_model,
                  y.canonical_url, y.title AS source_title, y.channel_name
           FROM candidates c JOIN videos v ON v.video_id=c.video_id
           JOIN reviews r ON r.candidate_id=c.candidate_id
           JOIN legacy_annotation_metadata m ON m.candidate_id=c.candidate_id
           JOIN exports e ON e.candidate_id=c.candidate_id AND e.export_status='completed'
           LEFT JOIN youtube_sources y ON y.file_hash=v.file_hash
           WHERE c.candidate_id=? AND r.review_status='accepted'
             AND r.gold_emotion IS NOT NULL AND m.metadata_status='complete'""",
        (candidate_id,),
    ).fetchone()
    if row is None:
        raise ValueError("accepted review, completed export, and complete legacy metadata are required")
    root = Path(project_root).resolve(strict=True)
    export_source = resolve_inside_project(root, row["destination_path"], must_exist=True, require_file=True)
    compat_root = resolve_inside_project(root, "data/compatibility_dataset")
    compat_root.mkdir(parents=True, exist_ok=True)
    legacy_video_id = re.sub(r"[^A-Za-z0-9_-]", "_", row["video_id"])
    if len(legacy_video_id) < 6:
        legacy_video_id = legacy_video_id + "_" * (6 - len(legacy_video_id))
    legacy_clip_id = f"{legacy_video_id}_{row['start_ms']:07d}_{row['end_ms']:07d}"
    destination_dir = compat_root / legacy_clip_id
    destination_dir.mkdir(exist_ok=True)
    clip_path = destination_dir / "clip.mp4"
    annotation_path = destination_dir / "annotation.json"
    if clip_path.exists():
        if sha256_file(clip_path) != sha256_file(export_source):
            raise FileExistsError("existing compatibility clip hash mismatch")
    else:
        publish_file(export_source, clip_path)
    flags = json.loads(row["flags_json"])
    try:
        media_info = probe_media(export_source)
        media_fields = {"video_codec": media_info.video_codec,
                        "audio_codec": media_info.audio_codec,
                        "width": media_info.width, "height": media_info.height,
                        "fps": media_info.frame_rate}
    except (MediaProbeError, MediaToolNotFoundError):
        media_fields = {"video_codec": None, "audio_codec": None,
                        "width": None, "height": None, "fps": None}
    record = {
        "schema_version": 1,
        "tool": {"name": "emolabel2", "version": "2.0"},
        "clip_id": legacy_clip_id,
        "source": {"url": row["canonical_url"], "video_id": legacy_video_id,
                   "title": row["source_title"], "channel": row["channel_name"],
                   "source_duration_s": row["source_duration_s"], "downloaded_at": None},
        "segment": {"start_s": row["start_ms"] / 1000, "end_s": row["end_ms"] / 1000,
                    "duration_s": round((row["end_ms"] - row["start_ms"]) / 1000, 3)},
        "media": {"clip_file": "clip.mp4", "audio_file": None, **media_fields},
        "prelabels": {"asr": {"text": row["transcript"]},
                      "emotion": {"label": row["predicted_emotion"],
                                  "model": row["prediction_model"]}},
        "qc": None,
        "labels": {"emotion": row["gold_emotion"], "valence": row["valence"],
                   "arousal": row["arousal"], "gender": row["gender"],
                   "transcript": row["transcript"], "actor": row["actor"],
                   "notes": row["notes"]},
        "annotator": {"id": row["annotator_id"]},
        "timestamps": {"clip_created_at": datetime.fromtimestamp(
            export_source.stat().st_mtime, timezone.utc
        ).isoformat(), "annotation_saved_at": row["saved_at"]},
        "emolabel2": {"review_status": row["review_status"],
                      "metadata_status": row["metadata_status"], "flags": flags,
                      "candidate_id": candidate_id, "original_video_id": row["video_id"]},
    }
    encoded = json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if annotation_path.exists():
        existing = json.loads(annotation_path.read_text(encoding="utf-8"))
        if existing != record:
            # Compatibility exports are immutable.  A later human correction
            # becomes a new revision instead of overwriting research output.
            revision = 2
            while (compat_root / f"{legacy_clip_id}__revision_{revision}").exists():
                previous_dir = resolve_inside_project(
                    root, compat_root / f"{legacy_clip_id}__revision_{revision}"
                )
                previous_annotation = previous_dir / "annotation.json"
                if previous_annotation.exists() and json.loads(
                    previous_annotation.read_text(encoding="utf-8")
                ) == record:
                    previous_clip = resolve_inside_project(
                        root, previous_dir / "clip.mp4", must_exist=True, require_file=True
                    )
                    if sha256_file(previous_clip) != sha256_file(export_source):
                        raise FileExistsError("existing compatibility revision hash mismatch")
                    return previous_dir
                revision += 1
            destination_dir = compat_root / f"{legacy_clip_id}__revision_{revision}"
            destination_dir.mkdir()
            clip_path = destination_dir / "clip.mp4"
            annotation_path = destination_dir / "annotation.json"
            publish_file(export_source, clip_path)
            with annotation_path.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
    else:
        with annotation_path.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
    return destination_dir
