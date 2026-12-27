from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

from emolabel2.analytics.reports import build_report
from emolabel2.batch.pipeline import BatchConfig, run_batch
from emolabel2.compatibility import (
    export_legacy_compatible, save_legacy_metadata,
)
from emolabel2.domain import Emotion, ReviewRecord, ReviewStatus
from emolabel2.media.extraction import extract_registered_clip
from emolabel2.review.workflow import save_review_and_export_if_accepted
from emolabel2.youtube.channel import discover_channel_videos
from emolabel2.youtube.download import download_registered_urls
from emolabel2.youtube.intake import normalize_youtube_url, register_urls, set_rights_status


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_candidates(
    connection: sqlite3.Connection, *, limit: int | None = None, offset: int = 0,
    review_filter: str = "all", batch_id: str | None = None,
    sort: str = "original", disagreement_only: bool = False,
) -> list[dict]:
    if limit is not None and not 1 <= limit <= 100:
        raise ValueError("candidate page size must be between 1 and 100")
    if offset < 0:
        raise ValueError("candidate offset must not be negative")
    if review_filter not in {"all", "pending", "deferred", "completed"}:
        raise ValueError("invalid review filter")
    if sort not in {'original','quality','face','emotion'}:
        raise ValueError('invalid quality sort')
    query = (
        """SELECT c.candidate_id, c.video_id, c.start_ms, c.end_ms, c.transcript,
                  c.clip_path, c.status AS candidate_status,
                  q.score AS quality_score, q.face_status, q.evidence_json AS quality_evidence_json,
                  ae.emotion AS audio_emotion, ae.status AS audio_emotion_status,
                  ae.error_type AS audio_emotion_error, ae.model_id AS audio_emotion_model,
                  CASE WHEN ae.id IS NOT NULL THEN ec.agreement ELSE NULL END AS emotion_agreement,
                  CASE WHEN ae.id IS NOT NULL THEN ec.recommendation ELSE NULL END AS emotion_recommendation,
                  v.duration_s AS video_duration_s, v.file_hash AS video_file_hash,
                  mi.width, mi.height, mi.frame_rate, mi.video_codec, mi.audio_codec,
                  y.title AS video_title, y.channel_name,
                  (SELECT p.emotion FROM predictions p WHERE p.candidate_id=c.candidate_id
                   ORDER BY p.prediction_id DESC LIMIT 1) AS predicted_emotion,
                  (SELECT p.model_name FROM predictions p WHERE p.candidate_id=c.candidate_id
                   ORDER BY p.prediction_id DESC LIMIT 1) AS prediction_model,
                  (SELECT s.status FROM supplemental_results s WHERE s.candidate_id=c.candidate_id AND s.stage='emotion'
                   ORDER BY s.id DESC LIMIT 1) AS text_emotion_attempt_status,
                  coalesce(r.review_status, 'pending') AS review_status,
                  r.gold_emotion, r.reject_reason, r.reviewed_at,
                  e.export_status, e.destination_path,
                  m.valence, m.arousal, m.gender, m.actor, m.notes,
                  m.confidence, m.quality, m.ambiguous, m.secondary_emotion,
                  m.flags_json, m.annotator_id, m.metadata_status,
                  (SELECT result_json FROM supplemental_results s WHERE s.candidate_id=c.candidate_id
                   AND s.stage='gender' ORDER BY s.id DESC LIMIT 1) AS gender_prediction_json,
                  (SELECT l.run_id FROM candidate_run_links l WHERE l.candidate_id=c.candidate_id
                   ORDER BY rowid DESC LIMIT 1) AS run_id
           FROM candidates c
           JOIN videos v ON v.video_id=c.video_id
           LEFT JOIN candidate_quality q ON q.candidate_id=c.candidate_id
           LEFT JOIN emotion_comparisons ec ON ec.candidate_id=c.candidate_id
           LEFT JOIN audio_emotion_predictions ae ON ae.id=ec.audio_prediction_id AND ae.clip_hash=c.file_hash
           LEFT JOIN media_info mi ON mi.video_id=c.video_id
           LEFT JOIN youtube_sources y ON y.file_hash=v.file_hash
           LEFT JOIN reviews r ON r.candidate_id=c.candidate_id
           LEFT JOIN exports e ON e.candidate_id=c.candidate_id
           LEFT JOIN legacy_annotation_metadata m ON m.candidate_id=c.candidate_id"""
    )
    clauses, values = [], []
    if disagreement_only:
        clauses.append("ec.agreement='disagree' AND ae.emotion IS NOT NULL")
    if review_filter == "pending":
        clauses.append("coalesce(r.review_status, 'pending')='pending'")
    elif review_filter == "deferred":
        clauses.append("r.review_status='deferred'")
    elif review_filter == "completed":
        clauses.append("r.review_status IN ('accepted', 'rejected')")
    if batch_id:
        clauses.append("""EXISTS (SELECT 1 FROM candidate_run_links wl
            JOIN batch_items wbi ON wbi.run_id=wl.run_id
            WHERE wl.candidate_id=c.candidate_id AND wbi.batch_id=?)""")
        values.append(batch_id)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    ordering = {'original':'', 'quality':'q.score IS NULL, q.score DESC, ',
                'emotion':"CASE WHEN ec.agreement='disagree' AND ae.id IS NOT NULL THEN 0 WHEN ae.status='failed' THEN 1 WHEN ec.agreement='agree' AND ae.id IS NOT NULL THEN 3 ELSE 2 END, ",
                'face':"CASE q.face_status WHEN 'stable' THEN 0 WHEN 'intermittent' THEN 1 WHEN 'none' THEN 3 ELSE 2 END, "}
    query += " ORDER BY " + ordering[sort] + "c.video_id, c.start_ms, c.candidate_id"
    if limit is not None:
        query += " LIMIT ? OFFSET ?"
        values.extend((limit, offset))
    rows = connection.execute(query, tuple(values)).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["metadata_required"] = (
            item["review_status"] == "accepted" and item["metadata_status"] != "complete"
        )
        result.append(item)
    return result


def candidate_count(
    connection: sqlite3.Connection, *, review_filter: str = "all", batch_id: str | None = None,
    disagreement_only: bool = False,
) -> int:
    if review_filter not in {"all", "pending", "deferred", "completed"}:
        raise ValueError("invalid review filter")
    query = "SELECT count(*) FROM candidates c LEFT JOIN reviews r ON r.candidate_id=c.candidate_id"
    clauses, values = [], []
    if disagreement_only:
        clauses.append("""EXISTS (SELECT 1 FROM emotion_comparisons ec
            JOIN audio_emotion_predictions ae ON ae.id=ec.audio_prediction_id
            WHERE ec.candidate_id=c.candidate_id AND ec.agreement='disagree'
            AND ae.clip_hash=c.file_hash AND ae.emotion IS NOT NULL)""")
    if review_filter == "pending": clauses.append("coalesce(r.review_status,'pending')='pending'")
    elif review_filter == "deferred": clauses.append("r.review_status='deferred'")
    elif review_filter == "completed": clauses.append("r.review_status IN ('accepted','rejected')")
    if batch_id:
        clauses.append("""EXISTS (SELECT 1 FROM candidate_run_links wl
            JOIN batch_items wbi ON wbi.run_id=wl.run_id
            WHERE wl.candidate_id=c.candidate_id AND wbi.batch_id=?)""")
        values.append(batch_id)
    if clauses: query += " WHERE " + " AND ".join(clauses)
    return int(connection.execute(query, tuple(values)).fetchone()[0])


def list_worklists(connection: sqlite3.Connection, include_hidden=False) -> list[dict]:
    rows = connection.execute(
        """SELECT w.*,
          (SELECT count(DISTINCT c.candidate_id) FROM batch_items bi JOIN candidate_run_links l ON l.run_id=bi.run_id
           JOIN candidates c ON c.candidate_id=l.candidate_id
           LEFT JOIN reviews r ON r.candidate_id=c.candidate_id
           WHERE bi.batch_id=w.batch_id AND coalesce(r.review_status,'pending')='pending') pending_count,
          (SELECT count(DISTINCT l.candidate_id) FROM batch_items bi JOIN candidate_run_links l ON l.run_id=bi.run_id
           JOIN reviews r ON r.candidate_id=l.candidate_id
           WHERE bi.batch_id=w.batch_id AND r.review_status='deferred') deferred_count
        FROM web_collection_jobs w ORDER BY w.created_at DESC"""
    ).fetchall()
    result = [dict(row) for row in rows]
    known = {item["batch_id"] for item in result}
    for row in connection.execute("SELECT * FROM batch_jobs ORDER BY created_at DESC"):
        if row["batch_id"] in known:
            continue
        result.append({"batch_id": row["batch_id"], "kind": "urls",
                       "source_reference": row["batch_id"], "target_count": None,
                       "status": row["status"], "discovered_count": 0,
                       "downloaded_count": 0, "duplicate_count": 0, "failed_count": 0,
                       "candidate_count": candidate_count(connection, batch_id=row["batch_id"]),
                       "error_message": "", "created_at": row["created_at"],
                       "updated_at": row["updated_at"],
                       "pending_count": candidate_count(
                           connection, review_filter="pending", batch_id=row["batch_id"]),
                       "deferred_count": candidate_count(
                           connection, review_filter="deferred", batch_id=row["batch_id"]),
                       })
    preferences={r['batch_id']:dict(r) for r in connection.execute('SELECT * FROM worklist_preferences')}
    for item in result:
        pref=preferences.get(item['batch_id'],{})
        item['display_name']=pref.get('display_name') or item['source_reference']
        item['hidden']=bool(pref.get('hidden',False))
        item['total_candidates']=candidate_count(connection,batch_id=item['batch_id'])
    return sorted([r for r in result if include_hidden or not r['hidden']], key=lambda item: item['created_at'], reverse=True)


def manage_worklist(connection, batch_id, action, name=''):
    jobs={r['batch_id']:r for r in list_worklists(connection,include_hidden=True)}
    if batch_id not in jobs: raise ValueError('작업을 찾을 수 없습니다')
    if action not in ('rename','hide','restore','hide_empty'): raise ValueError('잘못된 작업 관리 요청')
    if action=='hide_empty' and (jobs[batch_id]['total_candidates'] or jobs[batch_id]['status'] in ('running','queued')):
        raise ValueError('완료된 빈 작업만 정리할 수 있습니다')
    with connection:
        connection.execute('INSERT OR IGNORE INTO worklist_preferences(batch_id) VALUES(?)',(batch_id,))
        if action=='rename':
            if not isinstance(name,str) or not 1<=len(name.strip())<=120: raise ValueError('작업 이름은 1~120자로 입력하세요')
            connection.execute('UPDATE worklist_preferences SET display_name=? WHERE batch_id=?',(name.strip(),batch_id))
        else:
            connection.execute('UPDATE worklist_preferences SET hidden=? WHERE batch_id=?',(int(action!='restore'),batch_id))


def update_transcript(connection: sqlite3.Connection, candidate_id: str, transcript: str) -> dict:
    if not isinstance(transcript, str):
        raise ValueError("transcript must be text")
    cleaned = transcript.strip()
    if len(cleaned) > 10_000:
        raise ValueError("transcript is too long")
    row = connection.execute(
        "SELECT transcript FROM candidates WHERE candidate_id=?", (candidate_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"candidate not found: {candidate_id}")
    with connection:
        connection.execute(
            """INSERT INTO candidate_transcript_edits(
               candidate_id, previous_transcript, new_transcript, changed_at
               ) VALUES (?, ?, ?, ?)""",
            (candidate_id, row["transcript"], cleaned, utc_now()),
        )
        connection.execute(
            "UPDATE candidates SET transcript=? WHERE candidate_id=?",
            (cleaned, candidate_id),
        )
    return {"candidate_id": candidate_id, "transcript": cleaned}


def review_candidate(
    connection: sqlite3.Connection,
    project_root: Path,
    candidate_id: str,
    status: str,
    emotion: str | None,
    reason: str,
    human_time_s: float | None,
    legacy_metadata: dict | None = None,
) -> dict:
    review_status = ReviewStatus(status)
    gold = Emotion(emotion) if emotion else None
    measured = human_time_s is not None
    seconds = float(human_time_s or 0)
    metadata = None
    if review_status is ReviewStatus.ACCEPTED:
        if legacy_metadata is None:
            raise ValueError("legacy-compatible metadata is required for acceptance")
        metadata = save_legacy_metadata(connection, candidate_id, legacy_metadata)
    run_row = connection.execute(
        """SELECT run_id FROM candidate_run_links WHERE candidate_id=?
           ORDER BY rowid DESC LIMIT 1""", (candidate_id,),
    ).fetchone()
    result = save_review_and_export_if_accepted(
        connection, project_root,
        ReviewRecord(candidate_id, review_status, gold, seconds, utc_now(), reason),
        run_id=run_row["run_id"] if run_row else None,
        human_time_measured=measured,
    )
    compatibility_path = None
    output_result = None
    if review_status is ReviewStatus.ACCEPTED:
        compatibility_path = export_legacy_compatible(connection, project_root, candidate_id)
        from emolabel2.output_dataset import publish
        output_result = publish(connection, project_root, candidate_id, compatibility_path)
    return {"candidate_id": candidate_id, "review_status": review_status.value,
            "gold_emotion": gold.value if gold else None,
            "exported": str(result.destination) if result else None,
            "compatibility_export": str(compatibility_path) if compatibility_path else None,
            "legacy_metadata": metadata, "output": output_result}


def adjust_candidate_range(
    connection: sqlite3.Connection, project_root: Path, candidate_id: str,
    start_s: float, end_s: float,
) -> dict:
    row = connection.execute(
        """SELECT c.video_id, c.transcript,
                  (SELECT l.run_id FROM candidate_run_links l WHERE l.candidate_id=c.candidate_id
                   ORDER BY rowid DESC LIMIT 1) AS run_id
           FROM candidates c WHERE c.candidate_id=?""", (candidate_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"candidate not found: {candidate_id}")
    start_ms, end_ms = round(float(start_s) * 1000), round(float(end_s) * 1000)
    adjusted_id = f"manual-{row['video_id'][:48]}-{start_ms}-{end_ms}"
    extracted = extract_registered_clip(
        connection, project_root, video_id=row["video_id"], candidate_id=adjusted_id,
        start_s=float(start_s), end_s=float(end_s), run_id=row["run_id"],
    )
    with connection:
        connection.execute(
            "UPDATE candidates SET transcript=? WHERE candidate_id=?",
            (row["transcript"], adjusted_id),
        )
        connection.execute(
            """INSERT INTO candidate_adjustments(
               adjusted_candidate_id, source_candidate_id, changed_at
               ) VALUES (?, ?, ?)""",
            (adjusted_id, candidate_id, utc_now()),
        )
    return {"candidate_id": adjusted_id, "source_candidate_id": candidate_id,
            "start_s": start_s, "end_s": end_s, "file_hash": extracted.file_hash}


def list_final(connection: sqlite3.Connection, project_root: Path) -> list[dict]:
    report = build_report(connection, project_root)
    valid = {item["candidate_id"] for item in report["dataset"]["items"] if item["valid"]}
    if not valid:
        return []
    candidates = list_candidates(connection)
    return [item for item in candidates if item["candidate_id"] in valid]


def progress_rows(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute(
        """SELECT y.youtube_video_id, y.title, y.channel_name, y.rights_status,
                  y.file_status, y.local_path,
                  (SELECT d.status FROM youtube_download_attempts d
                   WHERE d.youtube_video_id=y.youtube_video_id
                   ORDER BY d.download_attempt_id DESC LIMIT 1) AS download_status,
                  (SELECT d.error_message FROM youtube_download_attempts d
                   WHERE d.youtube_video_id=y.youtube_video_id
                   ORDER BY d.download_attempt_id DESC LIMIT 1) AS download_error,
                  b.status AS processing_status, b.candidate_count, b.selected_count,
                  b.prediction_count, b.elapsed_s
           FROM youtube_sources y
           LEFT JOIN batch_items b ON b.item_id=(
               SELECT max(b2.item_id) FROM batch_items b2 WHERE b2.source_path=y.local_path
           ) ORDER BY y.updated_at DESC"""
    ).fetchall()
    return [dict(row) for row in rows]


def _configured_download_workers() -> int:
    raw = os.environ.get("EMOLABEL_DOWNLOAD_WORKERS", "").strip()
    if raw.isascii() and raw.isdigit():
        return max(1, min(4, int(raw)))
    return 2


def _configured_channel_workers() -> int:
    if os.environ.get("EMOLABEL_CHANNEL_PREFETCH", "").strip() == "1":
        return _configured_download_workers()
    return 1


def run_url_workflow(connection: sqlite3.Connection, project_root: Path, payload: dict, *, team=False) -> dict:
    urls = payload.get("urls")
    if not isinstance(urls, list) or not urls:
        raise ValueError("at least one URL is required")
    unique = {}
    invalid = []
    for value in urls:
        try:
            video_id, canonical = normalize_youtube_url(str(value))
            unique.setdefault(video_id, canonical)
        except ValueError as exc:
            invalid.append({"input": str(value), "error": str(exc)})
    entries = list(unique.items())
    register_urls(connection, entries)
    extra = {
        "invalid_inputs": invalid, "input_count": len(urls), "unique_count": len(entries),
        "duplicate_input_count": len(urls) - len(invalid) - len(entries),
    }
    if team:
        analyzed_paths: set[str] = set()
        batch: dict = {"items": []}
        item_cb = payload.get("_download_item_callback")
        video_ready_cb = payload.get("_video_ready_callback")

        def analyze_on_complete(item):
            nonlocal batch
            if item_cb is not None:
                item_cb(item)
            if item.get("status") not in ("completed", "skipped_existing"):
                return
            out_path = item.get("output_path")
            if not out_path or out_path in analyzed_paths:
                return
            analyzed_paths.add(out_path)
            if payload.get("_phase_callback"):
                payload["_phase_callback"]("analysis")
            single = dict(payload, _phase_callback=None, incremental=True)
            res = _run_downloaded_batch(
                connection, project_root, single, {"items": [item]}, {}, team=True, direct=True,
            )["batch"]
            if res.get("items"):
                batch = res
            if video_ready_cb is not None:
                video_ready_cb(item)

        downloads = download_registered_urls(
            connection, project_root, [item[0] for item in entries],
            public_access=True, item_callback=analyze_on_complete,
            concurrency=_configured_download_workers(),
        )
        remaining = [
            item for item in downloads.get("items", [])
            if item.get("status") in ("completed", "skipped_existing")
            and item.get("output_path")
            and item["output_path"] not in analyzed_paths
        ]
        if remaining:
            res = _run_downloaded_batch(
                connection, project_root, payload, {"items": remaining}, {}, team=True, direct=True,
            )["batch"]
            if res and res.get("items"):
                batch = res
        return {"downloads": downloads, "batch": batch, **extra}
    options = {'item_callback':payload['_download_item_callback']} if payload.get('_download_item_callback') else {}
    downloads = download_registered_urls(connection, project_root, [item[0] for item in entries], public_access=True, **options)
    return _run_downloaded_batch(connection, project_root, payload, downloads, extra, team=team, direct=True)


def run_channel_workflow(
    connection: sqlite3.Connection, project_root: Path, payload: dict, api_key: str,
    *, progress=None, team=False, review_count=None,
) -> dict:
    target_count = int(payload.get("target_count", 10))
    if not 1 <= target_count <= 100:
        raise ValueError("target_count must be between 1 and 100")
    discovery = discover_channel_videos(
        connection, str(payload.get("channel", "")), api_key,
        max_videos=int(payload.get("max_videos", min(500, max(100, target_count * 10)))),
        short_max_seconds=float(payload.get("short_max_seconds", 180)),
    )
    eligible = discovery.get("short_candidates", discovery.get("new_short_candidates", []))
    if team:
        from emolabel2.screening import remember, promo
        kept, skipped = [], []
        for item in eligible:
            vid = item["youtube_video_id"]
            title,description = item.get("title"),item.get("description")
            remember(connection,vid,title,description)
            if promo(title,description) == "explicit_promo":
                skipped.append(vid)
            else:
                kept.append(item)
        discovery["promo_excluded"] = skipped
        eligible = kept
    entries = [(item["youtube_video_id"],
                f"https://www.youtube.com/watch?v={item['youtube_video_id']}") for item in eligible]
    register_urls(connection, entries)
    metadata = {item["youtube_video_id"]: item for item in eligible}
    for video_id, _ in entries:
        with connection:
            connection.execute(
                """UPDATE youtube_sources SET title=?, channel_name=?, metadata_status='succeeded',
                   metadata_error='', updated_at=? WHERE youtube_video_id=?""",
                (metadata[video_id].get("title"), discovery.get("channel_title"), utc_now(), video_id),
            )
    from emolabel2.web.recovery import setup, record_input
    setup(connection)
    previous=int(payload.get('resume_count',0))
    def item_finished(item):
        record_input(connection,payload['batch_id'],item)
        if payload.get('_download_item_callback'):
            payload['_download_item_callback'](item)
    if team and review_count is not None:
        # A single discovery, downloader and model process per collection.
        # Stop before fetching another source once enough playable clips exist.
        limit = min(500, target_count * 10)
        ready = 0
        batch = {"items": []}
        hashes = {row[0] for row in connection.execute("SELECT file_hash FROM videos")}
        duplicates = 0
        def analyze(item):
            nonlocal ready, batch, duplicates
            item_finished(item)
            if item["status"] != "completed":
                return
            if item["file_hash"] in hashes:
                duplicates += 1
                return
            hashes.add(item["file_hash"])
            if payload.get("_phase_callback"):
                payload["_phase_callback"]("analysis", ready, target_count)
            single = dict(payload, _phase_callback=None, incremental=True)
            batch = _run_downloaded_batch(connection, project_root, single,
                         {"items": [item]}, {}, team=True)["batch"]
            ready = review_count(item["file_hash"])
            if payload.get("_video_ready_callback"):
                payload["_video_ready_callback"](item)
            if progress:
                progress(ready, target_count)
        downloads = download_registered_urls(
            connection, project_root, list(dict.fromkeys(vid for vid, _ in entries)),
            max_new_successes=limit, public_access=True, item_callback=analyze,
            stop_when=lambda: ready >= target_count,
            concurrency=_configured_channel_workers())
        received = sum(item["status"]=="completed" for item in downloads["items"])
        limited = received>=limit or discovery.get("has_more",False)
        return dict(downloads=downloads, batch=batch, channel_discovery=discovery,
                    target_count=target_count, downloaded_count=received, hash_duplicates=duplicates,
                    shortfall_reason="" if ready>=target_count else ("limit" if limited else "exhausted"))
    callback_options = {'item_callback':item_finished}
    downloads = download_registered_urls(
        connection, project_root, [item[0] for item in entries],
        max_new_successes=max(0,target_count-previous),
        progress=(lambda count,target:progress(count+previous,target_count)) if progress else None,
        public_access=True, **callback_options,
    )
    successful = previous+sum(item["status"] == "completed" for item in downloads["items"])
    return _run_downloaded_batch(connection, project_root, payload, downloads,
                                 {"channel_discovery": discovery, "target_count": target_count,
                                  "downloaded_count": successful}, team=team)


def _run_downloaded_batch(
    connection: sqlite3.Connection, project_root: Path, payload: dict,
    downloads: dict, extra: dict, *, team=False, direct=False,
) -> dict:
    source_paths = [item["output_path"] for item in downloads["items"]
                    if item["status"] == "completed"
                    and item.get("output_path")]
    if team and direct:
        source_paths.extend(item["output_path"] for item in downloads["items"]
                            if item["status"] == "skipped_existing" and item.get("output_path"))
    source_paths=list(dict.fromkeys(list(payload.get('resume_paths',[]))+source_paths))
    if payload.get('_phase_callback'):payload['_phase_callback']('analysis')
    batch = run_batch(
        connection, project_root, batch_id=str(payload["batch_id"]),
        config=BatchConfig(**payload['_resume_config']) if payload.get('_resume_config') else BatchConfig(
            rights_basis="",
            allowed_use="",
            public_access=True,
            whisper_model=str(payload.get("whisper_model", "base")),
            whisper_model_path=str(payload.get("whisper_model_path", "models/whisper/base.pt")),
            device=str(payload.get("device", "auto")),
            scene_policy=str(payload.get("scene_policy", "strict")),
            ollama_model=str(payload.get("ollama_model", "qwen2.5:1.5b")),
            skip_emotion=bool(payload.get("skip_emotion", False)),
            extract_only=team,
        ), source_paths=source_paths,
        **({"incremental": True} if team and payload.get("incremental") is True else {}),
    )
    return {"downloads": downloads, "batch": batch, **extra}
