"""Runs only in the 2.0 environment. Never import the annotation application here."""
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from emolabel2.paths import resolve_inside_project
from emolabel2.storage import initialize_schema, open_database
from emolabel2.stt import faster
from emolabel2.web.local_settings import load_settings
from emolabel2.web.service import run_channel_workflow, run_url_workflow
from emolabel2.youtube.channel import normalize_channel_reference
from emolabel2.youtube.intake import normalize_youtube_url

ROOT = Path(__file__).resolve().parents[1]


def selected(db, batch):
    # Only include clips published by this batch, never scan the whole MP4 directory.
    rows = db.execute("""
        SELECT b.run_id, c.candidate_id, c.start_ms, c.end_ms, c.file_hash AS clip_hash,
               v.local_path, v.file_hash, y.youtube_video_id AS video_id,
               y.canonical_url AS url, y.title, y.channel_name AS channel,
               (SELECT min(a.completed_at) FROM youtube_download_attempts a
                WHERE a.youtube_video_id=y.youtube_video_id AND a.file_hash=v.file_hash
                AND a.status='completed') AS downloaded_at
        FROM batch_items b JOIN videos v ON b.video_id=v.video_id
        JOIN clip_selection_decisions d ON d.run_id=b.run_id AND d.decision_status='selected'
        JOIN candidates c ON c.candidate_id=d.candidate_id AND c.video_id=v.video_id
        JOIN youtube_sources y ON y.youtube_video_id=(
            SELECT s.youtube_video_id FROM youtube_sources s WHERE s.file_hash=v.file_hash
            ORDER BY s.created_at,s.youtube_video_id LIMIT 1)
        LEFT JOIN reviews r ON r.candidate_id=c.candidate_id
        WHERE b.batch_id=? AND b.status='completed' AND y.rights_status!='blocked'
        AND coalesce(r.review_status,'pending') NOT IN ('rejected','deferred')
        ORDER BY b.item_id,c.start_ms,c.candidate_id""", (batch,))
    flags = {}
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='clip_screening'").fetchone():
        flags = {(r[0],r[1]):json.loads(r[2]) for r in db.execute("""SELECT s.run_id,s.candidate_id,s.flags
                 FROM clip_screening s JOIN batch_items b USING(run_id) WHERE b.batch_id=?""",(batch,))}
    clips = []
    for row in rows:
        item = dict(row)
        if not re.fullmatch(r'[A-Za-z0-9_-]{11}', item['video_id']):
            continue
        if 3000 <= item['end_ms'] - item['start_ms'] <= 12000:
            item["flags"]=flags.get((item.pop("run_id"),item["candidate_id"]),[])
            clips.append(item)
    return sorted(clips,key=lambda item:bool(item["flags"]))


def reviewable(db, batch, root, source_hash):
    from emolabel2.intake.hashing import sha256_file
    from emolabel2.paths import resolve_manifest_input
    accepted = []
    seen = set()
    source_ok = None
    for clip in selected(db, batch):
        if clip["file_hash"] != source_hash or clip["candidate_id"] in seen:
            continue
        vid, start, end = clip["video_id"], clip["start_ms"], clip["end_ms"]
        if db.execute("SELECT 1 FROM reviews WHERE candidate_id=? AND review_status!='pending'",
                      (clip["candidate_id"],)).fetchone():
            continue
        saved = root / "integrated/data/output" / f"{vid}_{start:07d}_{end:07d}" / "annotation.json"
        if saved.exists():
            continue
        directory = "review_mp4" if clip["flags"] else "team_mp4"
        try:
            if source_ok is None:
                source_ok = sha256_file(resolve_manifest_input(root, clip["local_path"])) == source_hash
            if not source_ok:
                break
            media = resolve_inside_project(root, f"data/{directory}/{vid}_{start:09d}_{end:09d}.mp4",
                                           require_file=True)
            if not media.stat().st_size or sha256_file(media) != clip["clip_hash"]:
                continue
        except (OSError, ValueError):
            continue
        seen.add(clip["candidate_id"])
        accepted.append(clip)
    return accepted


def _stage_timings(db, batch, downloads, processed, collect_elapsed_s):
    """Aggregate non-sensitive per-stage durations for this batch."""
    stages = {
        "download_s": 0.0,
        "vad_s": 0.0,
        "scene_detection_s": 0.0,
        "stt_s": 0.0,
        "clip_extraction_s": 0.0,
        "quality_s": 0.0,
        "screening_s": 0.0,
        "handoff_s": 0.0,
        "other_s": 0.0,
    }
    for item in downloads:
        val = item.get("elapsed_s")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
            stages["download_s"] += float(val)
    rows = db.execute("""
        SELECT e.stage, coalesce(e.algorithm_version, ''), coalesce(sum(e.elapsed_s), 0.0)
        FROM stage_events e JOIN batch_items b ON b.run_id = e.run_id
        WHERE b.batch_id = ? AND e.elapsed_s IS NOT NULL
        GROUP BY e.stage, coalesce(e.algorithm_version, '')""", (batch,)).fetchall()
    for stage, algo, total in rows:
        if not isinstance(total, (int, float)) or not math.isfinite(total) or total < 0:
            continue
        val = float(total)
        if stage == "vad":
            stages["vad_s"] += val
        elif stage == "scene_detection":
            stages["scene_detection_s"] += val
        elif stage == "stt":
            stages["stt_s"] += val
        elif stage == "clip_selection":
            if algo == "quality-rules-v2":
                stages["quality_s"] += val
            elif algo == "speaker-promo-v1":
                stages["screening_s"] += val
            elif algo == "handoff-deliver-v1":
                stages["handoff_s"] += val
            else:
                stages["clip_extraction_s"] += val
        else:
            stages["other_s"] += val
    result = {k: round(v, 3) for k, v in stages.items()}
    result["collect_elapsed_s"] = round(max(0.0, float(collect_elapsed_s)), 3)
    result["videos_analyzed"] = sum(1 for item in processed if item.get("status") == "completed")
    return result


def collect(request, progress, *, on_clips=None):
    started = time.perf_counter()
    batch = request["batch"]
    if not re.fullmatch("integrated-[0-9a-f]{24}", batch):
        raise ValueError("invalid_batch")
    payload = dict(batch_id=batch, device="cpu", whisper_model="turbo",
                   whisper_model_path=faster.DIRECTORY, skip_emotion=True,
                   ollama_model="", scene_policy="strict")
    if request["kind"] == "channel":
        normalize_channel_reference(request["input"])
        load_settings(ROOT)
        key = os.environ.get("YOUTUBE_API_KEY")
        if not key:
            raise ValueError("missing_key")
        payload.update(channel=request["input"], target_count=request["count"])
    else:
        urls = [line.strip() for line in request["input"].splitlines() if line.strip()]
        if not 1 <= len(urls) <= 100:
            raise ValueError("invalid_input")
        payload.update(urls=[normalize_youtube_url(url)[1] for url in urls])
    faster.identity(ROOT)
    with closing(open_database(resolve_inside_project(ROOT, "data/emolabel2.sqlite3"))) as db:
        initialize_schema(db)
        emitted_cids: set[str] = set()

        def _attach_speech(clip_list):
            texts = dict(db.execute("""SELECT d.candidate_id,d.transcript
                FROM clip_selection_decisions d JOIN batch_items b USING(run_id)
                WHERE b.batch_id=? AND d.decision_status='selected'""", (batch,)))
            for clip in clip_list:
                clip["speech"] = texts.get(clip["candidate_id"]) or ""

        def _emit_ready(clip_list):
            fresh = []
            for clip in clip_list:
                cid = clip["candidate_id"]
                if cid in emitted_cids:
                    continue
                emitted_cids.add(cid)
                fresh.append(dict(clip))
            if fresh and on_clips is not None:
                _attach_speech(fresh)
                on_clips(fresh)

        payload["_phase_callback"] = lambda _: progress("analysis")
        progress("download")
        if request["kind"] == "channel":
            target = request["count"]
            payload["max_videos"] = 500
            payload["_phase_callback"] = progress
            new_clips = {}
            def count_clips(source_hash):
                video_clips = reviewable(db, batch, ROOT, source_hash)
                for clip in video_clips:
                    new_clips[clip["candidate_id"]] = clip
                _emit_ready(video_clips)
                return len(new_clips)
            progress("download", 0, target)
            result = run_channel_workflow(db, ROOT, payload, key, team=True,
                         review_count=count_clips, progress=lambda n, t: progress("download", n, t))
            clips = sorted(new_clips.values(), key=lambda c: bool(c["flags"]))
        else:
            payload["_video_ready_callback"] = lambda _item: _emit_ready(selected(db, batch))
            result = run_url_workflow(db, ROOT, payload, team=True)
            clips = selected(db, batch)
        # Use only this run's automatic text, never a later human transcript edit.
        _attach_speech(clips)
        downloads = result["downloads"]["items"]
        processed = result["batch"]["items"]
        collect_elapsed_s = time.perf_counter() - started
        stage_timings = _stage_timings(db, batch, downloads, processed, collect_elapsed_s)
        return dict(status="complete", clips=clips,
                    target=result.get("target_count",0), shortfall_reason=result.get("shortfall_reason",""),
                    promo_skipped=len(result.get("channel_discovery",{}).get("promo_excluded",[])),
                    downloaded=sum(i["status"] == "completed" for i in downloads)-result.get("hash_duplicates",0),
                    reused=sum(i["status"] == "skipped_existing" for i in downloads)+result.get("hash_duplicates",0),
                    failed=sum(i["status"] == "failed" for i in downloads + processed),
                    collect_elapsed_s=round(collect_elapsed_s, 6),
                    stage_timings_s=stage_timings)


def main():
    request = json.load(sys.stdin)
    def send(message):
        print(json.dumps(message, ensure_ascii=True), flush=True)
    try:
        send(collect(
            request,
            lambda status, n=0, total=0: send(dict(status=status, n=n, total=total)),
            on_clips=lambda clips: send(dict(status="clip_ready", clips=clips)),
        ))
    except Exception as exc:
        reason = "key" if str(exc) == "missing_key" else (
            "input" if isinstance(exc, ValueError) else type(exc).__name__)
        send(dict(status="failed", reason=reason))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
