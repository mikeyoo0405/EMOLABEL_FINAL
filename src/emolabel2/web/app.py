from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import sqlite3
import threading
import traceback
from urllib.parse import parse_qs, unquote, urlparse, quote, quote_plus
from uuid import uuid4

from emolabel2.analytics.reports import build_report
from emolabel2.paths import resolve_candidate_clip, resolve_inside_project, resolve_manifest_input
from emolabel2.storage import initialize_schema, open_database
from emolabel2.web.service import (
    adjust_candidate_range, candidate_count, list_candidates, list_final, list_worklists,
    progress_rows, review_candidate,
    run_channel_workflow, run_url_workflow, update_transcript,
)
from emolabel2.web.media_cache import ensure_browser_preview, load_or_create_peaks, cached_preview


SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,200}$")
STATIC_ROOT = Path(__file__).with_name("static")


def _safe_error(value: str) -> str:
    key = os.environ.get("YOUTUBE_API_KEY", "")
    if key:
        for secret in (key, quote(key, safe=""), quote_plus(key)):
            value = value.replace(secret, "[redacted]")
    return value


class WebState:
    def __init__(self, project_root: Path, database: Path):
        self.project_root = project_root.resolve(strict=True)
        self.database = database
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.Lock()
        self.pipeline_lock = threading.Lock()
        self.media_locks: dict[str, threading.Lock] = {}
        self.media_lock_users: dict[str, int] = {}
        self.media_locks_guard = threading.Lock()
        self.schema_lock = threading.Lock()
        self.schema_ready = False

    def connection(self) -> sqlite3.Connection:
        connection = open_database(self.database)
        connection.execute("PRAGMA busy_timeout = 5000")
        if not self.schema_ready:
            with self.schema_lock:
                if not self.schema_ready:
                    connection.execute("PRAGMA journal_mode = WAL")
                    initialize_schema(connection)
                    self.schema_ready = True
        return connection

    def submit(self, kind: str, payload: dict) -> dict:
        payload = dict(payload)
        if kind=='channel':
            from emolabel2.youtube.channel import normalize_channel_reference
            identifier_kind,identifier=normalize_channel_reference(str(payload.get('channel','')))
            payload['channel']=identifier
            with self.jobs_lock:
                for previous in self.jobs.values():
                    if previous.get('channel')==identifier and previous['status'] in ('queued','running'):
                        return dict(previous)
        payload.setdefault("batch_id", f"web-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}")
        job_id = uuid4().hex
        source_reference = str(payload.get("channel") or ", ".join(payload.get("urls", [])))[:1000]
        job = {"job_id": job_id, "batch_id": payload["batch_id"], "kind": kind,
               "channel": payload.get('channel'),
               "target_count": payload.get("target_count") if kind == "channel" else None,
               "status": "queued", "phase": "waiting",
               "created_at": _now(), "updated_at": _now(), "error": "", "result": None}
        connection = self.connection()
        try:
            with connection:
                connection.execute(
                    """INSERT INTO web_collection_jobs(
                       batch_id, kind, source_reference, target_count, status, created_at, updated_at
                       ) VALUES (?, ?, ?, ?, 'queued', ?, ?)""",
                    (payload["batch_id"], kind, source_reference,
                     payload.get("target_count") if kind == "channel" else None,
                     job["created_at"], job["updated_at"]),
                )
        finally:
            connection.close()
        with self.jobs_lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._guard_worker, args=(job_id, kind, dict(payload)), daemon=True).start()
        return dict(job)

    def _guard_worker(self,job_id,kind,payload):
        try:
            directory=resolve_inside_project(self.project_root,'data/work/collection-locks')
            directory.mkdir(parents=True,exist_ok=True)
            lock_path=resolve_inside_project(self.project_root,directory/(str(payload['batch_id'])+'.lock'))
            from emolabel2.local_files import try_lock
            with lock_path.open('a') as lock, try_lock(lock) as acquired:
                if not acquired:
                    # A different worker owns the persistent state.
                    self._update(job_id,status='failed',error='다른 worker가 이 작업을 실행 중입니다')
                    return
                try:
                    self._worker(job_id,kind,payload)
                except Exception as exc:
                    self._record_worker_failure(job_id, payload, exc)
        except Exception as exc:
            self._record_worker_failure(job_id, payload, exc)

    def _record_worker_failure(self, job_id, payload, exc):
        detail = _safe_error(traceback.format_exc())
        error = _safe_error(f"{type(exc).__name__}: {exc}")[:2000]
        # Always terminate the in-memory job even if SQLite or logging also fails.
        self._update(job_id, status='failed', phase='failed', error=error)
        connection = None
        try:
            connection = self.connection()
            from emolabel2.web.recovery import setup
            setup(connection)
            with connection:
                connection.execute(
                    "UPDATE web_collection_jobs SET status='failed', error_message=?, updated_at=? WHERE batch_id=?",
                    (error, _now(), payload['batch_id']),
                )
                connection.execute(
                    "INSERT INTO collection_runtime(batch_id,phase,updated_at,traceback) VALUES(?,'failed',?,?) "
                    "ON CONFLICT(batch_id) DO UPDATE SET phase='failed',updated_at=excluded.updated_at,traceback=excluded.traceback",
                    (payload['batch_id'], _now(), detail),
                )
        except Exception as persistence_error:
            detail += "\nFailure recording state: " + _safe_error(str(persistence_error))
        finally:
            if connection is not None:
                connection.close()
        try:
            logs=resolve_inside_project(self.project_root,'data/logs')
            logs.mkdir(parents=True,exist_ok=True)
            with (logs/'collection-worker-errors.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'batch_id':payload['batch_id'],'at':_now(),'traceback':detail},ensure_ascii=False)+'\n')
        except OSError:
            self._update(job_id, diagnostic_error='오류 로그를 저장하지 못했습니다. 저장 공간과 파일 권한을 확인하세요')

    def resume(self,batch_id):
        from emolabel2.web.recovery import resume_payload
        with self.jobs_lock:
            if any(j.get('batch_id')==batch_id and j['status'] in ('running','queued') for j in self.jobs.values()):
                raise ValueError('이 서버에서 worker가 실행 중입니다. 진행 기록을 확인하세요')
        connection=self.connection()
        try:payload=resume_payload(connection,self.project_root,batch_id)
        finally:connection.close()
        job_id=uuid4().hex
        job=dict(job_id=job_id,batch_id=batch_id,kind='channel',channel=payload['channel'],
                 target_count=payload['target_count'],status='queued',phase='waiting',
                 created_at=_now(),updated_at=_now(),error='',result=None)
        with self.jobs_lock:self.jobs[job_id]=job
        threading.Thread(target=self._guard_worker,args=(job_id,'channel',payload),daemon=True).start()
        return dict(job)

    def _worker(self, job_id: str, kind: str, payload: dict) -> None:
        with self.pipeline_lock:
            self._update(job_id, status="running", phase="download_and_analysis")
            connection = self.connection()
            try:
                from emolabel2.web.recovery import setup
                setup(connection)
                def phase(value):
                    with connection:
                        connection.execute("INSERT INTO collection_runtime(batch_id,phase,updated_at) VALUES(?,?,?) ON CONFLICT(batch_id) DO UPDATE SET phase=excluded.phase,updated_at=excluded.updated_at",(payload['batch_id'],value,_now()))
                    self._update(job_id,phase=value)
                def progress(completed,target):
                    with connection:
                        connection.execute('UPDATE web_collection_jobs SET downloaded_count=?,updated_at=? WHERE batch_id=?',(completed,_now(),payload['batch_id']))
                    self._update(job_id,downloaded_count=completed,target_count=target)
                payload['_phase_callback']=phase
                observed={'completed':int(payload.get('resume_count',0)),'failed':0,'skipped_existing':0}
                def item_finished(item):
                    name=item.get('status')
                    if name in observed:
                        observed[name]+=1
                    self._update(job_id,downloaded_count=observed['completed'],
                                 download_failed=observed['failed'],download_duplicates=observed['skipped_existing'])
                payload['_download_item_callback']=item_finished
                self._update(job_id,downloaded_count=observed['completed'],download_failed=0,download_duplicates=0)
                phase('download')
                with connection:
                    connection.execute(
                        "UPDATE web_collection_jobs SET status='running', updated_at=? WHERE batch_id=?",
                        (_now(), payload["batch_id"]),
                    )
                if kind == "urls":
                    result = run_url_workflow(connection, self.project_root, payload)
                else:
                    api_key = os.environ.get("YOUTUBE_API_KEY", "")
                    if not api_key:
                        raise ValueError("서버 환경에 YOUTUBE_API_KEY가 설정되지 않았습니다")
                    result = run_channel_workflow(
                        connection, self.project_root, payload, api_key,
                        progress=progress,
                    )
                downloads = result.get("downloads", {}).get("items", [])
                batch_items = result.get("batch", {}).get("items", [])
                summary = {
                    "discovered_count": len(result.get("channel_discovery", {}).get("items", []))
                    if kind == "channel" else int(result.get("unique_count", 0)),
                    "downloaded_count": result.get('downloaded_count',sum(item.get("status") == "completed" for item in downloads)),
                    "duplicate_count": (int(result.get("duplicate_input_count", 0))
                                        + sum(item.get("status") == "skipped_existing" for item in downloads)
                                        + sum(item.get("status") == "skipped_duplicate" for item in batch_items)),
                    "failed_count": (len(result.get("invalid_inputs", []))
                                     + sum(item.get("status") == "failed" for item in downloads)
                                     + sum(item.get("status") == "failed" for item in batch_items)),
                    "candidate_count": sum(int(item.get("candidate_count") or 0) for item in batch_items),
                }
                with connection:
                    connection.execute(
                        """UPDATE web_collection_jobs SET status='completed', discovered_count=?,
                           downloaded_count=?, duplicate_count=?, failed_count=?, candidate_count=?,
                           updated_at=? WHERE batch_id=?""",
                        (*summary.values(), _now(), payload["batch_id"]),
                    )
                self._update(job_id, status="completed", phase="completed", result=result,
                             summary=summary)
                phase('completed')
            except Exception as exc:
                detail=_safe_error(traceback.format_exc())
                with connection:
                    connection.execute("INSERT INTO collection_runtime(batch_id,phase,updated_at,traceback) VALUES(?,'failed',?,?) ON CONFLICT(batch_id) DO UPDATE SET phase='failed',updated_at=excluded.updated_at,traceback=excluded.traceback",(payload['batch_id'],_now(),detail))
                    connection.execute(
                        "UPDATE web_collection_jobs SET status='failed', error_message=?, updated_at=? WHERE batch_id=?",
                        (_safe_error(str(exc))[:2000], _now(), payload["batch_id"]),
                    )
                self._update(job_id, status="failed", phase="failed",
                             error=_safe_error(f"{type(exc).__name__}: {exc}"))
            finally:
                connection.close()

    def supplement(self, batch_id, *, quality_only=False, audio_only=False, retry_failed=False):
        job_id = uuid4().hex
        with self.jobs_lock:
            kind='audio_emotion' if audio_only else ('quality' if quality_only else 'supplement')
            for previous in self.jobs.values():
                if previous.get('kind')==kind and previous.get('batch_id')==batch_id and previous['status'] in ('queued','running'):
                    return dict(previous)
            self.jobs[job_id] = dict(job_id=job_id, kind=kind, batch_id=batch_id,
                                    status='queued', created_at=_now(), updated_at=_now(), error='')
        def work():
            from emolabel2.supplement import repair
            with self.pipeline_lock:
                connection = None
                try:
                    connection = self.connection()
                    self._update(job_id,status='running')
                    rows = list_candidates(connection,batch_id=batch_id) if batch_id else []
                    if audio_only:
                        from emolabel2.emotion.ser import backfill
                        result = backfill(connection,self.project_root,[row['candidate_id'] for row in rows],
                                          retry_failed=retry_failed,
                                          progress=lambda item:self._update(job_id,last_result=item))
                    elif quality_only:
                        from emolabel2.quality import assess_video
                        result=[]
                        for video_id in dict.fromkeys(row['video_id'] for row in rows):
                            assess_video(connection,self.project_root,video_id,retry_failed=True)
                            result.append(video_id)
                            self._update(job_id,processed_videos=len(result))
                    else:
                        result = repair(connection,self.project_root,[row['candidate_id'] for row in rows],
                                        progress=lambda item:self._update(job_id,last_result=item))
                    self._update(job_id,status='completed',result=result)
                except Exception as exc:
                    self._update(job_id,status='failed',error=type(exc).__name__)
                finally:
                    if connection is not None:
                        connection.close()
        threading.Thread(target=work,daemon=True).start()
        return dict(self.jobs[job_id])

    def _update(self, job_id: str, **values) -> None:
        with self.jobs_lock:
            self.jobs[job_id].update(values)
            self.jobs[job_id]["updated_at"] = _now()

    def job_list(self, *, compact: bool = False) -> list[dict]:
        with self.jobs_lock:
            items = [dict(item) for item in reversed(list(self.jobs.values()))]
        from emolabel2.web.collection_counts import collection_counts
        active=[item['batch_id'] for item in items if item.get('kind') in ('urls','channel')
                and item.get('batch_id') and item['status'] in ('queued','running')]
        live={}
        if active:
            connection=self.connection()
            try:
                placeholders=','.join('?' for _ in active)
                for row in connection.execute(f'''SELECT batch_id,
                    sum(status='completed') AS analyzed, sum(coalesce(candidate_count,0)) AS candidates,
                    sum(status='failed') AS analysis_failed FROM batch_items
                    WHERE batch_id IN ({placeholders}) GROUP BY batch_id''',active):
                    live[row['batch_id']]=dict(row)
            finally:
                connection.close()
        for item in items:
            if item.get('kind') in ('urls','channel'):
                item['counts']=collection_counts(item,live.get(item.get('batch_id')))
        if compact:
            for item in items:
                item.pop('result', None)
        return items

    @contextmanager
    def media_lock(self, video_id: str):
        with self.media_locks_guard:
            lock = self.media_locks.setdefault(video_id, threading.Lock())
            self.media_lock_users[video_id] = self.media_lock_users.get(video_id, 0) + 1
        try:
            with lock:
                yield
        finally:
            with self.media_locks_guard:
                self.media_lock_users[video_id] -= 1
                if not self.media_lock_users[video_id]:
                    del self.media_lock_users[video_id]
                    del self.media_locks[video_id]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_handler(state: WebState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "EmoLabel2Web/1.0"

        def log_message(self, format, *args):
            print(f"[{self.log_date_time_string()}] {format % args}")

        def _local_host(self) -> bool:
            host = self.headers.get("Host", "").split(":", 1)[0].strip("[]").lower()
            return host in {"localhost", "127.0.0.1", "::1"}

        def _json(self, status: int, payload) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("invalid request body size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON object is required")
            return payload

        def do_GET(self):
            if not self._local_host():
                self._json(403, {"error": "localhost only"})
                return
            try:
                parsed = urlparse(self.path)
                path = parsed.path
                if path == "/":
                    return self._static("index.html")
                if path.startswith("/static/"):
                    return self._static(path.removeprefix("/static/"))
                if path.startswith("/media/candidate/"):
                    return self._candidate_media(unquote(path.rsplit("/", 1)[-1]))
                if path.startswith("/media/video/"):
                    return self._video_media(unquote(path.rsplit("/", 1)[-1]))
                if path.startswith("/media/preview/"):
                    return self._preview_media(unquote(path.rsplit("/", 1)[-1]))
                match = re.fullmatch(r"/api/videos/([^/]+)/peaks", path)
                if match:
                    return self._video_peaks(unquote(match.group(1)))
                if path == "/api/config":
                    return self._json(200, {
                        "youtube_api_configured": bool(os.environ.get("YOUTUBE_API_KEY")),
                    })
                if path == "/api/jobs":
                    return self._json(200, state.job_list(compact=parse_qs(parsed.query).get('compact') == ['1']))
                connection = state.connection()
                try:
                    if path == "/api/progress":
                        payload = progress_rows(connection)
                    elif path == "/api/worklists":
                        payload = list_worklists(connection,include_hidden=parse_qs(parsed.query).get('all')==['1'])
                    elif path == "/api/candidates":
                        query = parse_qs(parsed.query)
                        review_filter = query.get("filter", ["all"])[0]
                        batch_id = query.get("batch_id", [None])[0]
                        disagreement_only = query.get('disagreement',['0'])[0]=='1'
                        if "page" in query:
                            page = max(1, int(query["page"][0]))
                            size = min(100, max(1, int(query.get("size", ["40"])[0])))
                            total = candidate_count(connection, review_filter=review_filter, batch_id=batch_id, disagreement_only=disagreement_only)
                            payload = {"items": list_candidates(
                                connection, limit=size, offset=(page - 1) * size,
                                review_filter=review_filter, batch_id=batch_id,
                                sort=query.get('sort',['original'])[0],
                                disagreement_only=disagreement_only,
                            ), "page": page, "size": size, "total": total,
                                "pages": max(1, (total + size - 1) // size)}
                        else:
                            payload = list_candidates(
                                connection, review_filter=review_filter, batch_id=batch_id,
                                sort=query.get('sort',['original'])[0],
                                disagreement_only=disagreement_only,
                            )
                    elif path == "/api/final":
                        payload = list_final(connection, state.project_root)
                    elif path == "/api/stats":
                        payload = build_report(connection, state.project_root)
                    else:
                        return self._json(404, {"error": "not found"})
                finally:
                    connection.close()
                return self._json(200, payload)
            except Exception as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self):
            if not self._local_host():
                self._json(403, {"error": "localhost only"})
                return
            try:
                path = urlparse(self.path).path
                payload = self._body()
                if path == '/api/audio-emotion':
                    if not payload.get('batch_id'):
                        raise ValueError('수집 작업을 선택하세요')
                    return self._json(202,state.supplement(str(payload['batch_id']),audio_only=True,
                                                         retry_failed=payload.get('retry_failed') is True))
                if path == '/api/quality-supplement':
                    if not payload.get('batch_id'):
                        raise ValueError('수집 작업을 선택하세요')
                    return self._json(202,state.supplement(str(payload['batch_id']),quality_only=True))
                if path == '/api/channel-preview':
                    from emolabel2.youtube.preview import preview_channel
                    connection=state.connection()
                    try:
                        result=preview_channel(connection,state.project_root,str(payload.get('channel','')),
                                               os.environ.get('YOUTUBE_API_KEY',''),payload.get('target_count',10))
                    finally:
                        connection.close()
                    return self._json(200,result)
                if path=='/api/jobs/resume':
                    return self._json(202,state.resume(str(payload.get('batch_id',''))))
                if path=='/api/worklists/manage':
                    from emolabel2.web.service import manage_worklist
                    connection=state.connection()
                    try: manage_worklist(connection,payload.get('batch_id'),payload.get('action'),payload.get('name',''))
                    finally: connection.close()
                    return self._json(200,{'saved':True})
                if path == '/api/supplement':
                    if not payload.get('batch_id'):
                        raise ValueError('수집 작업을 선택하세요')
                    return self._json(202, state.supplement(str(payload['batch_id'])))
                if path == "/api/jobs/urls":
                    return self._json(202, state.submit("urls", payload))
                if path == "/api/jobs/channel":
                    return self._json(202, state.submit("channel", payload))
                match = re.fullmatch(r"/api/candidates/([^/]+)/(transcript|review|adjust)", path)
                if not match:
                    return self._json(404, {"error": "not found"})
                candidate_id, action = unquote(match.group(1)), match.group(2)
                if not SAFE_ID.fullmatch(candidate_id):
                    raise ValueError("unsafe candidate id")
                connection = state.connection()
                try:
                    if action == "transcript":
                        result = update_transcript(connection, candidate_id, payload.get("transcript", ""))
                    elif action == "adjust":
                        result = adjust_candidate_range(
                            connection, state.project_root, candidate_id,
                            float(payload.get("start_s")), float(payload.get("end_s")),
                        )
                    else:
                        result = review_candidate(
                            connection, state.project_root, candidate_id,
                            str(payload.get("status", "")), payload.get("emotion"),
                            str(payload.get("reason", "")), payload.get("human_time_s"),
                            payload.get("legacy_metadata"),
                        )
                finally:
                    connection.close()
                return self._json(200, result)
            except Exception as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

        def _static(self, name: str):
            if name not in {"index.html", "app.js", "style.css"}:
                return self._json(404, {"error": "not found"})
            source = STATIC_ROOT / name
            body = source.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; media-src 'self'; style-src 'self'; script-src 'self'")
            self.end_headers()
            self.wfile.write(body)

        def _candidate_media(self, candidate_id: str):
            if not SAFE_ID.fullmatch(candidate_id):
                return self._json(400, {"error": "unsafe candidate id"})
            connection = state.connection()
            try:
                row = connection.execute(
                    "SELECT clip_path FROM candidates WHERE candidate_id=?", (candidate_id,),
                ).fetchone()
            finally:
                connection.close()
            if row is None or not row["clip_path"]:
                return self._json(404, {"error": "clip not found"})
            source = resolve_candidate_clip(state.project_root, row["clip_path"])
            return self._serve_media(source)

        def _video_media(self, video_id: str):
            if not SAFE_ID.fullmatch(video_id):
                return self._json(400, {"error": "unsafe video id"})
            connection = state.connection()
            try:
                row = connection.execute(
                    "SELECT local_path FROM videos WHERE video_id=?", (video_id,),
                ).fetchone()
            finally:
                connection.close()
            if row is None:
                return self._json(404, {"error": "video not found"})
            source = resolve_manifest_input(state.project_root, row["local_path"])
            return self._serve_media(source)

        def _video_record(self, video_id: str):
            if not SAFE_ID.fullmatch(video_id):
                raise ValueError("unsafe video id")
            connection = state.connection()
            try:
                row = connection.execute(
                    "SELECT local_path, file_hash, duration_s FROM videos WHERE video_id=?",
                    (video_id,),
                ).fetchone()
            finally:
                connection.close()
            if row is None:
                raise LookupError("video not found")
            return row, resolve_manifest_input(state.project_root, row["local_path"])

        def _preview_media(self, video_id: str):
            row, source = self._video_record(video_id)
            preview = cached_preview(state.project_root, video_id, row['file_hash'])
            if preview is None:
                with state.media_lock(video_id):
                    preview = ensure_browser_preview(
                        state.project_root, source, video_id, row["file_hash"],
                    )
            return self._serve_media(preview, cache=True)

        def _video_peaks(self, video_id: str):
            row, source = self._video_record(video_id)
            with state.media_lock(video_id):
                payload = load_or_create_peaks(
                    state.project_root, source, video_id, row["file_hash"], row["duration_s"],
                )
            return self._json(200, payload)

        def _serve_media(self, source: Path, *, cache: bool = False, head_only: bool = False):
            size = source.stat().st_size
            start, end = 0, size - 1
            status = 200
            range_header = self.headers.get("Range")
            if range_header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
                if not match:
                    return self._json(416, {"error": "invalid range"})
                if not match.group(1) and not match.group(2):
                    return self._json(416, {"error": "empty range"})
                if not match.group(1) and match.group(2):
                    suffix = min(int(match.group(2)), size)
                    start, end = size - suffix, size - 1
                elif match.group(1):
                    start = int(match.group(1))
                if match.group(1) and match.group(2):
                    end = min(int(match.group(2)), size - 1)
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "private, max-age=31536000, immutable" if cache else "no-cache")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head_only:
                return
            with source.open("rb") as stream:
                stream.seek(start)
                remaining = length
                while remaining:
                    block = stream.read(min(64 * 1024, remaining))
                    if not block:
                        break
                    try:
                        self.wfile.write(block)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    remaining -= len(block)

        def do_HEAD(self):
            if not self._local_host():
                self.send_response(403); self.end_headers(); return
            path = urlparse(self.path).path
            try:
                if path.startswith("/media/preview/"):
                    video_id = unquote(path.rsplit("/", 1)[-1])
                    row, source = self._video_record(video_id)
                    preview = cached_preview(state.project_root, video_id, row['file_hash'])
                    if preview is None:
                        with state.media_lock(video_id):
                            preview = ensure_browser_preview(
                                state.project_root, source, video_id, row["file_hash"],
                            )
                    return self._serve_media(preview, cache=True, head_only=True)
                self.send_response(404); self.end_headers()
            except Exception:
                self.send_response(404); self.end_headers()

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EmoLabel 2.0 localhost web UI")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--database", default="data/emolabel2.sqlite3")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    root = Path(args.project_root).resolve(strict=True)
    from emolabel2.web.local_settings import load_settings
    load_settings(root)
    database = resolve_inside_project(root, args.database)
    if not database.parent.is_dir():
        raise ValueError("database parent directory does not exist")
    state = WebState(root, database)
    connection = state.connection()
    connection.close()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"EmoLabel 2.0 Web: http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
