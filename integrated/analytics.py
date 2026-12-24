"""Batch statistics, review-time AI recommendation tracking, and human-agreement comparison.

Pure stdlib module with no web or ML dependencies.
Never modifies lab annotation.json or prelabels.json files.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time

LABELS = ("neutral", "angry", "sad", "happy")
PROB_KEYS = ("neutral", "angry", "sad", "happy", "other")
GENDER_KEYS = ("female", "male", "child")
_CLIP_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,}_\d{7,}_\d{7,}$", re.ASCII)
_HISTORY_LOCK = threading.Lock()
_MAX_EVENTS_PER_CLIP = 64
_MAX_EVENT_FILE_BYTES = 512 * 1024


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def _finite_nonneg(value):
    if type(value) not in (int, float):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) and num >= 0 else None


def _pct(num: int, den: int):
    if den <= 0:
        return None
    return round(num / den * 100.0, 1)


def _mean(values: list[float]):
    if not values:
        return None
    return round(math.fsum(values) / len(values), 3)


def _write_json_atomic(path: Path, payload: dict) -> None:
    if _is_link_or_junction(path.parent):
        raise ValueError("unsafe events directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    if _is_link_or_junction(path):
        raise ValueError("unsafe event file")
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    closed = False
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf8")
        except BaseException:
            os.close(fd)
            closed = True
            raise
        with handle:
            closed = True
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        os.replace(tmp_path, path)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def _event_path(events_dir: Path, clip_id: str) -> Path:
    if not isinstance(clip_id, str) or not _CLIP_ID_RE.fullmatch(clip_id):
        raise ValueError("invalid clip_id")
    if _is_link_or_junction(events_dir):
        raise ValueError("unsafe events_dir")
    return events_dir / f"{clip_id}.json"


def _parse_events_file(path: Path, *, strict: bool) -> list[dict]:
    if _is_link_or_junction(path):
        if strict:
            raise ValueError("unsafe event file")
        return []
    if not path.exists():
        return []
    if not path.is_file():
        if strict:
            raise ValueError("event path is not a regular file")
        return []
    try:
        size = path.stat().st_size
        if size > _MAX_EVENT_FILE_BYTES:
            raise ValueError("event history file exceeds size limit")
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        if strict:
            raise
        return []
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        if strict:
            raise ValueError("corrupt event history structure")
        return []
    return [ev for ev in data["events"] if isinstance(ev, dict)]


def read_review_events(events_dir: Path, clip_id: str) -> list[dict]:
    try:
        path = _event_path(events_dir, clip_id)
    except ValueError:
        return []
    return _parse_events_file(path, strict=False)


def record_review_event(
    events_dir: Path,
    *,
    clip_id: str,
    source: str,
    batch_id: str | None = None,
    clip_index: int | None = None,
    clip_hash: str | None = None,
    analyzed_at: int | None = None,
    models: dict | None = None,
    gender: dict | None = None,
    emotion: str | None = None,
    review_reasons: list[str] | None = None,
    transcript_source: str | None = None,
) -> dict:
    """Append an immutable review-time AI recommendation snapshot for a clip.

    Fails closed if an existing event history file is corrupt so historical records
    are never silently wiped. Deduplicates consecutive identical open events and bounds
    retained history length to prevent unbounded file growth.
    """
    if source not in ("auto", "manual"):
        raise ValueError("invalid review event source")
    path = _event_path(events_dir, clip_id)
    norm_ts = analyzed_at if type(analyzed_at) is int else None
    event = {
        "source": source,
        "clip_id": clip_id,
        "batch_id": batch_id,
        "clip_index": clip_index,
        "clip_hash": clip_hash,
        "analyzed_at": norm_ts,
        "opened_at": _utc_now(),
        "opened_at_ns": time.time_ns(),
        "gender": gender,
        "emotion": emotion if emotion in LABELS else None,
        "models": models,
        "review_reasons": list(review_reasons or []),
        "transcript_source": transcript_source,
    }
    with _HISTORY_LOCK:
        existing = _parse_events_file(path, strict=True)
        if existing:
            last = existing[-1]
            same_open = (
                last.get("source") == source
                and last.get("batch_id") == batch_id
                and last.get("analyzed_at") == norm_ts
                and last.get("clip_hash") == clip_hash
            )
            if same_open:
                existing[-1] = event
            else:
                existing.append(event)
        else:
            existing.append(event)
        if len(existing) > _MAX_EVENTS_PER_CLIP:
            existing = existing[-_MAX_EVENTS_PER_CLIP:]
        _write_json_atomic(path, {"clip_id": clip_id, "events": existing})
    return event


def _latest_matching_event(events: list[dict], batch_id: str, clip: dict) -> dict | None:
    """Return the latest review-open event ONLY if it provably belongs to this batch and analysis run."""
    if not events:
        return None
    latest = events[-1]
    if latest.get("source") != "auto" or latest.get("batch_id") != batch_id:
        return None
    clip_hash = clip.get("clip_hash")
    ev_hash = latest.get("clip_hash")
    if not isinstance(clip_hash, str) or not clip_hash or ev_hash != clip_hash:
        return None
    team = clip.get("team") or {}
    row_ts = team.get("analyzed_at")
    ev_ts = latest.get("analyzed_at")
    if row_ts is not None or ev_ts is not None:
        if type(row_ts) is not int or type(ev_ts) is not int or ev_ts != row_ts:
            return None
    return latest


def compute_batch_stats(
    batch_id: str,
    raw_job: dict,
    annotations: dict[str, dict | None],
    review_events: dict[str, list[dict]],
    *,
    clip_id_fn,
    display_fn,
    reasons_fn,
) -> dict:
    """Compute batch-scoped basic, AI, performance, and human-agreement statistics."""
    raw_clips = raw_job.get("clips") if isinstance(raw_job.get("clips"), list) else []
    clips = []
    seen_keys = set()
    for item in raw_clips:
        if not isinstance(item, dict):
            continue
        try:
            key = clip_id_fn(item["video_id"], item["start_ms"] / 1000, item["end_ms"] / 1000)
        except (KeyError, TypeError, ValueError):
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)
        clips.append((key, item))

    total = len(clips)

    ok_count = 0
    review_count = 0
    error_count = 0
    saved_count = 0

    emotion_dist = {k: 0 for k in (*LABELS, "abstained", "failed", "missing")}
    gender_dist = {"female": 0, "male": 0, "unknown": 0}
    unresolved_emotion = 0

    both_ok = 0
    agreed = 0
    disagreed = 0

    reason_counts: dict[str, int] = {}
    transcript_sources = {"provided": 0, "whisper": 0, "missing": 0}

    stage_samples: dict[str, list[float]] = {
        "total": [], "decode": [], "asr": [], "gender": [], "emotion": [],
    }

    tracked_saved = 0
    untracked_saved = 0
    comp = {m: {"recommended": 0, "matched": 0} for m in ("audio", "text", "combined")}

    for key, clip in clips:
        team = clip.get("team") if isinstance(clip.get("team"), dict) else {}
        t_status = clip.get("team_status") or team.get("status") or "error"
        if t_status == "ok":
            ok_count += 1
        elif t_status == "review":
            review_count += 1
        elif t_status != "pending":
            error_count += 1

        models = display_fn(team) if team else {
            k: {"status": "failed", "label": None} for k in ("text", "audio", "combined")
        }
        emo = team.get("emotion")
        if emo in LABELS:
            emotion_dist[emo] += 1
        else:
            unresolved_emotion += 1
            comb_status = (models.get("combined") or {}).get("status")
            if comb_status == "abstained":
                emotion_dist["abstained"] += 1
            elif comb_status in ("missing", "pending"):
                emotion_dist["missing"] += 1
            else:
                emotion_dist["failed"] += 1

        g_label = (team.get("gender") or {}).get("label")
        if g_label in ("female", "male"):
            gender_dist[g_label] += 1
        else:
            gender_dist["unknown"] += 1

        t_label = (models.get("text") or {}).get("label")
        a_label = (models.get("audio") or {}).get("label")
        if (
            (models.get("text") or {}).get("status") == "ok"
            and (models.get("audio") or {}).get("status") == "ok"
            and t_label in LABELS
            and a_label in LABELS
        ):
            both_ok += 1
            if t_label == a_label:
                agreed += 1
            else:
                disagreed += 1

        for code in reasons_fn(team):
            reason_counts[code] = reason_counts.get(code, 0) + 1

        tsrc = team.get("transcript_source")
        if tsrc in ("provided", "whisper"):
            transcript_sources[tsrc] += 1
        else:
            transcript_sources["missing"] += 1

        timings = team.get("timings_s") if isinstance(team.get("timings_s"), dict) else {}
        for stage in stage_samples:
            val = _finite_nonneg(timings.get(stage))
            if val is not None:
                stage_samples[stage].append(val)

        ann = annotations.get(key)
        if isinstance(ann, dict):
            saved_count += 1
            confirmed = (ann.get("labels") or {}).get("emotion") if isinstance(ann.get("labels"), dict) else None
            ev = _latest_matching_event(review_events.get(key) or [], batch_id, clip)
            if ev is not None and confirmed in LABELS:
                tracked_saved += 1
                ev_models = ev.get("models") if isinstance(ev.get("models"), dict) else {}
                for m in ("audio", "text", "combined"):
                    m_rec = ev_models.get(m) if isinstance(ev_models.get(m), dict) else {}
                    if m_rec.get("status") == "ok" and m_rec.get("label") in LABELS:
                        comp[m]["recommended"] += 1
                        if m_rec["label"] == confirmed:
                            comp[m]["matched"] += 1
            else:
                untracked_saved += 1

    unsaved_count = total - saved_count
    wall_elapsed_s = _finite_nonneg(raw_job.get("classify_elapsed_s"))
    collect_elapsed_s = _finite_nonneg(raw_job.get("collect_elapsed_s"))
    total_elapsed_s = _finite_nonneg(raw_job.get("total_elapsed_s"))
    raw_stages = raw_job.get("stage_timings_s")
    collect_stages_s = None
    if isinstance(raw_stages, dict):
        cleaned_stages = {}
        for k, v in raw_stages.items():
            if not isinstance(k, str):
                continue
            if k == "videos_analyzed" and type(v) is int and v >= 0:
                cleaned_stages[k] = v
            else:
                num = _finite_nonneg(v)
                if num is not None:
                    cleaned_stages[k] = round(num, 3)
        if cleaned_stages:
            collect_stages_s = cleaned_stages
    sum_clip_total_s = round(math.fsum(stage_samples["total"]), 3) if stage_samples["total"] else None
    sorted_reasons = dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def _model_comp(m: str) -> dict:
        rec = comp[m]["recommended"]
        matched = comp[m]["matched"]
        return {
            "recommended_count": rec,
            "matched_count": matched,
            "match_rate_pct": _pct(matched, rec),
            "coverage_pct": _pct(rec, tracked_saved),
        }

    comb_rec = comp["combined"]["recommended"]
    comb_overridden = comb_rec - comp["combined"]["matched"]

    return {
        "batch_id": batch_id,
        "basic": {
            "total_clips": total,
            "ok_count": ok_count,
            "review_needed_count": review_count,
            "error_count": error_count,
            "saved_count": saved_count,
            "unsaved_count": unsaved_count,
            "review_progress_pct": _pct(saved_count, total),
        },
        "ai": {
            "emotion_distribution": emotion_dist,
            "gender_distribution": gender_dist,
            "unresolved_emotion_count": unresolved_emotion,
            "unresolved_emotion_rate_pct": _pct(unresolved_emotion, total),
            "model_agreement": {
                "eligible_count": both_ok,
                "agreed_count": agreed,
                "disagreed_count": disagreed,
                "agreement_rate_pct": _pct(agreed, both_ok),
            },
            "review_reasons": {
                "multi_count": True,
                "counts": sorted_reasons,
            },
            "transcript": {
                "provided_count": transcript_sources["provided"],
                "whisper_count": transcript_sources["whisper"],
                "missing_count": transcript_sources["missing"],
                "reuse_rate_pct": _pct(transcript_sources["provided"], total),
            },
        },
        "performance": {
            "avg_total_s": _mean(stage_samples["total"]),
            "avg_decode_s": _mean(stage_samples["decode"]),
            "avg_asr_s": _mean(stage_samples["asr"]),
            "avg_gender_s": _mean(stage_samples["gender"]),
            "avg_emotion_s": _mean(stage_samples["emotion"]),
            "sample_counts": {k: len(v) for k, v in stage_samples.items()},
            "sum_clip_total_s": sum_clip_total_s,
            "wall_elapsed_s": round(wall_elapsed_s, 3) if wall_elapsed_s is not None else None,
            "collect_elapsed_s": round(collect_elapsed_s, 3) if collect_elapsed_s is not None else None,
            "total_elapsed_s": round(total_elapsed_s, 3) if total_elapsed_s is not None else None,
            "collect_stages_s": collect_stages_s,
        },
        "comparison": {
            "tracked_saved_count": tracked_saved,
            "untracked_saved_count": untracked_saved,
            "audio": _model_comp("audio"),
            "text": _model_comp("text"),
            "combined": _model_comp("combined"),
            "combined_override": {
                "recommended_count": comb_rec,
                "overridden_count": comb_overridden,
                "override_rate_pct": _pct(comb_overridden, comb_rec),
            },
        },
    }
