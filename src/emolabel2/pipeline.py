from __future__ import annotations

from pathlib import Path
import sqlite3
from uuid import uuid4

from emolabel2.analytics.runtime import RunTimer
from emolabel2.emotion.ollama import prelabel_candidates
from emolabel2.scene.detect import SceneConfig
from emolabel2.scene.policy import ScenePolicyMode
from emolabel2.selector.smart import select_candidates
from emolabel2.stt.whisper_local import WhisperConfig, configured, run_stt_analysis
from emolabel2.vad.pipeline import run_vad_pipeline
from emolabel2.vad.segments import ShortSpeechPaddingConfig


def _resolve_overlapping_selected(
    connection: sqlite3.Connection,
    run_id: str,
    selected: list[str],
    reports: dict | None = None,
) -> list[str]:
    """Drop superseded parents and prevent overlapping clips from being delivered together."""
    unique = list(dict.fromkeys(selected))
    if not unique:
        return []
    placeholders = ",".join("?" for _ in unique)
    decision_rows = connection.execute(
        f"""SELECT candidate_id, decision_status, coalesce(score, 0.0)
            FROM clip_selection_decisions
            WHERE run_id=? AND candidate_id IN ({placeholders})
            ORDER BY rowid ASC""",
        (run_id, *unique),
    ).fetchall()
    latest_status: dict[str, str] = {}
    scores: dict[str, float] = {}
    for cid, status, score in decision_rows:
        latest_status[cid] = status
        scores[cid] = float(score)
    review_rows = connection.execute(
        f"""SELECT candidate_id, review_status FROM reviews
            WHERE candidate_id IN ({placeholders})
            ORDER BY rowid ASC""",
        tuple(unique),
    ).fetchall()
    latest_review = {cid: status for cid, status in review_rows}
    edited_ids = {
        row[0] for row in connection.execute(
            f"SELECT DISTINCT candidate_id FROM candidate_transcript_edits WHERE candidate_id IN ({placeholders})",
            tuple(unique),
        ).fetchall()
    }
    # Match handoff.deliver() / collect.py: never let already rejected/deferred reviews block valid overlaps.
    active = [
        cid for cid in unique
        if latest_status.get(cid, "selected") == "selected"
        and latest_review.get(cid) not in ("rejected", "deferred")
    ]
    if len(active) <= 1:
        return active
    active_placeholders = ",".join("?" for _ in active)
    intervals = {
        row[0]: (int(row[1]), int(row[2]))
        for row in connection.execute(
            f"SELECT candidate_id, start_ms, end_ms FROM candidates WHERE candidate_id IN ({active_placeholders})",
            tuple(active),
        ).fetchall()
    }
    measured = [cid for cid in active if cid in intervals]
    if len(measured) <= 1:
        return active

    def _is_container(cid: str) -> bool:
        a, b = intervals[cid]
        return any(
            other != cid and a <= intervals[other][0] and intervals[other][1] <= b
            and (intervals[other][1] - intervals[other][0]) < (b - a)
            for other in measured
        )

    def _rank(cid: str):
        # Protect accepted / human-edited clips first, then prefer non-container sub-intervals over containers.
        protected = latest_review.get(cid) == "accepted" or cid in edited_ids
        has_report = bool(reports) and cid in reports
        flags = len(reports[cid].get("flags") or ()) if has_report else (1 if reports else 0)
        a, b = intervals[cid]
        return (int(not protected), int(_is_container(cid)), flags, -scores.get(cid, 0.0), b - a, a, cid)

    kept_intervals: list[tuple[int, int]] = []
    kept_set: set[str] = set()
    for cid in sorted(measured, key=_rank):
        a, b = intervals[cid]
        if any(max(a, x) < min(b, y) for x, y in kept_intervals):
            continue
        kept_intervals.append((a, b))
        kept_set.add(cid)

    dropped = [cid for cid in measured if cid not in kept_set]
    if dropped:
        with connection:
            connection.executemany(
                """UPDATE clip_selection_decisions
                   SET decision_status='deferred', reason='overlap_superseded'
                   WHERE run_id=? AND candidate_id=? AND decision_status='selected'""",
                [(run_id, cid) for cid in dropped],
            )
    return [cid for cid in active if cid in kept_set or cid not in intervals]


def run_automatic_pipeline(
    connection: sqlite3.Connection,
    project_root: Path,
    *,
    video_id: str,
    run_id: str | None = None,
    whisper_model: str = "base",
    whisper_model_path: str = "models/whisper/base.pt",
    device: str = "auto",
    scene_policy: str = "strict",
    ollama_model: str = "qwen2.5:7b",
    skip_emotion: bool = False,
    extract_only: bool = False,
    runtime_root: Path | None = None,
) -> dict:
    run_id = run_id or f"auto-{uuid4().hex[:12]}"
    config = configured(project_root, WhisperConfig(whisper_model, whisper_model_path, device),
                        required=extract_only)
    model = "faster-whisper-turbo" if config.model_name == "turbo" else f"whisper-{whisper_model}"
    with RunTimer(
        connection, run_id=run_id, video_id=video_id,
        test_case_id=f"automatic:{video_id}", workflow_mode="automated",
        algorithm_version="emolabel2-mvp-v1",
        model_version=model if extract_only else f"{model};ollama-{ollama_model}",
    ):
        stt_analysis_id = None

        def transcribe_once():
            nonlocal stt_analysis_id
            if stt_analysis_id is None:
                stt_analysis_id = run_stt_analysis(
                    connection, project_root, run_id=run_id, video_id=video_id,
                    config=config, runtime_root=runtime_root,
                )
            return stt_analysis_id

        vad_analysis_id = run_vad_pipeline(
            connection, project_root, run_id=run_id, video_id=video_id,
            scene_config=SceneConfig(mode=ScenePolicyMode(scene_policy)),
            short_padding_config=ShortSpeechPaddingConfig(),
            before_extraction=transcribe_once if config.model_name == "turbo" else None,
        )
        stt_analysis_id = transcribe_once()
        selected = select_candidates(connection, run_id=run_id, stt_analysis_id=stt_analysis_id,
                                     preserve_transcript=extract_only)
        if extract_only and not selected:
            from emolabel2.selector.recovery import recover
            selected = recover(connection, project_root, video_id, vad_analysis_id,
                               stt_analysis_id, run_id)
            if not selected:
                from emolabel2.selector.shot_retry import retry
                selected = retry(connection,project_root,video_id,vad_analysis_id,
                                 stt_analysis_id,run_id,config,runtime_root or project_root)
        dialogue=[]
        if extract_only and config.model_name == "turbo":
            from emolabel2.selector.dialogue import recover_dialogue
            dialogue = recover_dialogue(connection, project_root, video_id, vad_analysis_id,
                                        stt_analysis_id, run_id)
            selected.extend(dialogue)
        from emolabel2.analytics.runtime import Stage, StageTimer
        from emolabel2.quality import assess_video
        # Advisory analysis in the existing background pipeline, outside DB writes.
        try:
            with StageTimer(connection, run_id, Stage.CLIP_SELECTION, algorithm_version="quality-rules-v2"):
                assess_video(connection, project_root, video_id)
        except Exception as exc:
            with connection:
                connection.execute('CREATE TABLE IF NOT EXISTS quality_failures(run_id TEXT, error_type TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
                connection.execute('INSERT INTO quality_failures(run_id,error_type) VALUES(?,?)',(run_id,type(exc).__name__))
        if extract_only:
            from emolabel2.handoff import deliver
            failed = {}
            import os
            review_ids=set(dialogue)
            reports={}
            if os.environ.get("EMOLABEL_CLIP_SCREEN")=="1":
                from emolabel2.screening import screen, split_turns
                with StageTimer(connection,run_id,Stage.CLIP_SELECTION,algorithm_version="speaker-promo-v1"):
                    reports=screen(connection,project_root,video_id,run_id,selected)
                    extra=split_turns(connection,project_root,video_id,run_id,stt_analysis_id,reports)
                    if extra:
                        reports.update(screen(connection,project_root,video_id,run_id,extra))
                        selected.extend(extra)
                review_ids.update(cid for cid,report in reports.items() if report["flags"])
            selected = _resolve_overlapping_selected(connection, run_id, selected, reports)
            with StageTimer(connection, run_id, Stage.CLIP_SELECTION, algorithm_version="handoff-deliver-v1"):
                files = deliver(connection, project_root, video_id, selected, failed=failed,
                                review_ids=review_ids)
            if failed:
                # Do not present a broken MP4 as a playable result in this batch.
                with connection:
                    connection.executemany("""UPDATE clip_selection_decisions
                        SET decision_status='deferred', reason=?
                        WHERE run_id=? AND candidate_id=? AND decision_status='selected'""",
                        [("handoff_failed:"+kind,run_id,cid) for cid,kind in failed.items()])
            failures = connection.execute(
                """SELECT d.reason FROM scene_candidate_decisions d JOIN scene_analyses a
                   ON a.scene_analysis_id=d.scene_analysis_id WHERE a.run_id=?
                   AND d.reason LIKE 'extraction_failed:%'""", (run_id,)).fetchall()
            if failures and not files:
                raise RuntimeError(", ".join(row[0] for row in failures))
            return dict(run_id=run_id, video_id=video_id, vad_analysis_id=vad_analysis_id,
                        stt_analysis_id=stt_analysis_id, selected_candidate_ids=list(files),
                        prediction_ids=[], emotion_skipped=True, files=files, review_ids=sorted(review_ids.intersection(files)),
                        extraction_errors=[r[0] for r in failures], handoff_errors=failed)
        from emolabel2.supplement import repair
        repair(connection, project_root, selected, stages=('gender',))
        try:
            prediction_ids = [] if skip_emotion else prelabel_candidates(
                connection, run_id=run_id, candidate_ids=selected, model=ollama_model,
            )
        finally:
            # Explicit opt-in only; audio does not replace failed text inference.
            import os
            if os.environ.get('EMOLABEL_SER_ENABLED') == '1':
                from emolabel2.emotion.ser import backfill
                try:
                    backfill(connection, project_root, selected)
                except Exception as exc:
                    with connection:
                        connection.execute('CREATE TABLE IF NOT EXISTS audio_emotion_job_errors(run_id TEXT,error_type TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
                        connection.execute('INSERT INTO audio_emotion_job_errors(run_id,error_type) VALUES(?,?)',(run_id,type(exc).__name__))
    counts = {
        row["decision_status"]: row["n"]
        for row in connection.execute(
            """SELECT decision_status, count(*) AS n FROM clip_selection_decisions
               WHERE run_id=? GROUP BY decision_status""", (run_id,)
        )
    }
    return {
        "run_id": run_id, "video_id": video_id,
        "vad_analysis_id": vad_analysis_id, "stt_analysis_id": stt_analysis_id,
        "selected_candidate_ids": selected, "selection_counts": counts,
        "prediction_ids": prediction_ids, "emotion_skipped": skip_emotion,
    }
