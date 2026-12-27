"""Local handoff, scoped to a single run. No web or ML dependencies."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOBS = HERE / "data/automation"
active = threading.Lock()
cache_lock = threading.Lock()


def job_file(batch):
    if not re.fullmatch("integrated-[0-9a-f]{24}", batch):
        raise ValueError("bad batch id")
    return JOBS / (batch + ".json")


def write_job(batch, status):
    path = job_file(batch)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{batch}.", suffix=".tmp")
    tmp = Path(tmp_name)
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
            handle.write(json.dumps(dict(status, batch=batch), allow_nan=False))
        os.replace(tmp, path)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def read_job(batch):
    path = job_file(batch)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("missing job file")
    return json.loads(path.read_text(encoding="utf8"))


def public(job):
    data = {k: job[k] for k in ("batch","status","n","total","downloaded","reused","failed","reason","promo_skipped","target","shortfall_reason") if k in job}
    data["clips"] = [{k: row[k] for k in ("video_id","title","start_ms","end_ms","flags","team_status") if k in row}
                     for row in job.get("clips", [])]
    return data


def _clip_key(row: dict) -> tuple:
    return (row.get("video_id"), row.get("start_ms"), row.get("end_ms"), row.get("clip_hash"))


def run(request):
    batch = request["batch"]
    run_started = time.perf_counter()
    final = None
    try:
        import team_link
        env = dict(os.environ, PYTHONPATH=str(ROOT/"src"), PYTHONUNBUFFERED="1",
                   EMOLABEL_SER_ENABLED="0", EMOLABEL_CLIP_SCREEN="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
        for secret_key in ("HF_TOKEN", "EMOLABEL_HF_TOKEN"):
            env.pop(secret_key, None)
        proc = subprocess.Popen(
            [str(ROOT/".venv-vad/bin/python"), "-B", str(HERE/"collect.py")],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        watchdog = threading.Timer(7200, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        state_lock = threading.Lock()
        latest_event: dict = {"status": "download", "n": 0, "total": 0}
        stream_by_key: dict[tuple, dict] = {}
        stream_order: list[dict] = []
        used_stream = False

        def _publish_progress():
            with state_lock:
                snapshot = dict(latest_event)
                ready_clips = [dict(c) for c in stream_order if "team_status" in c]
                if ready_clips:
                    snapshot["clips"] = ready_clips
            write_job(batch, snapshot)

        def _on_stream_result(_idx, _row):
            _publish_progress()

        with team_link.StreamingClassifier(on_result=_on_stream_result) as classifier:
            try:
                proc.stdin.write(json.dumps(request, allow_nan=False))
                proc.stdin.close()
                for line in proc.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    status = event.get("status")
                    if status in ("complete", "failed"):
                        final = event
                    elif status == "clip_ready":
                        for raw_clip in event.get("clips") or ():
                            if not isinstance(raw_clip, dict):
                                continue
                            key = _clip_key(raw_clip)
                            if key in stream_by_key:
                                continue
                            clip_copy = dict(raw_clip)
                            with state_lock:
                                stream_by_key[key] = clip_copy
                                stream_order.append(clip_copy)
                            used_stream = True
                            classifier.submit(clip_copy)
                    elif status in ("download", "analysis"):
                        with state_lock:
                            latest_event = dict(event)
                        _publish_progress()
                rc = proc.wait(timeout=30)
                if not final or (rc and final["status"] != "failed"):
                    final = dict(status="failed", reason="worker")
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
            final.setdefault("collect_elapsed_s", round(time.perf_counter() - run_started, 6))
            if final["status"] == "complete" and final.get("clips"):
                total_clips = len(final["clips"])
                def _checkpoint(n):
                    write_job(batch, dict(final, status="classifying", n=n, total=total_clips))
                if used_stream:
                    for row in final["clips"]:
                        key = _clip_key(row)
                        with state_lock:
                            already_queued = key in stream_by_key
                            if not already_queued:
                                clip_copy = dict(row)
                                stream_by_key[key] = clip_copy
                                stream_order.append(clip_copy)
                        if not already_queued:
                            classifier.submit(clip_copy)
                    try:
                        classifier.finish(on_progress=_checkpoint)
                    except Exception as exc:
                        final["classifier_error"] = type(exc).__name__
                    final["classify_elapsed_s"] = getattr(classifier, "elapsed_s", 0.0)
                    for row in final["clips"]:
                        done_row = stream_by_key.get(_clip_key(row))
                        if done_row and "team" in done_row:
                            row["team"] = done_row["team"]
                            row["team_status"] = done_row["team_status"]
                        else:
                            row.setdefault("team", {"status": "error", "review_reasons": ["worker_failed"]})
                            row["team_status"] = row["team"]["status"]
                else:
                    team_link.enrich(final, _checkpoint)
        final["total_elapsed_s"] = round(time.perf_counter() - run_started, 6)
        write_job(batch, final)
    except Exception:
        failed_payload = dict(status="failed", reason="worker_error",
                              total_elapsed_s=round(time.perf_counter() - run_started, 6))
        if isinstance(final, dict) and final.get("clips"):
            failed_payload["clips"] = final["clips"]
        write_job(batch, failed_payload)
    finally:
        active.release()


def submit(kind, value, count):
    if not active.acquire(blocking=False):
        raise RuntimeError("busy")
    batch = "integrated-" + uuid4().hex[:24]
    try:
        JOBS.mkdir(parents=True, exist_ok=True)
        write_job(batch, dict(status="starting"))
        threading.Thread(target=run, args=(dict(batch=batch, kind=kind, input=value, count=count),),
                         daemon=True).start()
    except Exception:
        active.release()
        raise
    return batch


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_source(root, downloads, row, media):
    """Use the full source so original WaveSurfer times and saved source IDs stay absolute."""
    vid = row["video_id"]
    start, end = row["start_ms"], row["end_ms"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) or start < 0 or not 3000 <= end-start <= 12000:
        raise ValueError("invalid candidate")
    source = (root / row["local_path"]).resolve(strict=True)
    if not source.is_file() or not source.is_relative_to(root / "data/inbox") or digest(source) != row["file_hash"]:
        raise ValueError("source changed")
    handoff = root / ("data/review_mp4" if row.get("flags") else "data/team_mp4") / f"{vid}_{start:09d}_{end:09d}.mp4"
    if handoff.is_symlink() or not handoff.is_file() or digest(handoff) != row["clip_hash"]:
        raise ValueError("clip changed")
    target = downloads / f"{vid}.mp4"
    info = downloads / f"{vid}.info.json"
    receipt = downloads.parent / "automation" / f"source-{vid}.json"
    with cache_lock:
        if target.exists() or info.exists() or receipt.exists():
            if not receipt.exists() and target.is_file() and info.is_file() and not target.is_symlink() and not info.is_symlink():
                # The manual loader may already have cached exactly this source.
                meta = json.loads(info.read_text("utf8"))
                if (meta.get("video_id") == vid and digest(target) == row["file_hash"]
                        and meta.get("duration_s", 0) + .05 >= end/1000):
                    probed = media.probe(target)
                    if (probed["video_codec"] == "h264" and probed["audio_codec"]
                            and abs(probed["duration_s"] - meta["duration_s"]) <= .05):
                        return meta
                raise ValueError("conflicting manual source")
            if not receipt.is_file() or receipt.is_symlink() or not target.is_file() or target.is_symlink() or not info.is_file() or info.is_symlink():
                raise ValueError("conflicting source cache")
            stamp = json.loads(receipt.read_text("utf8"))
            if stamp != dict(source=row["file_hash"], media=digest(target), info=digest(info)):
                raise ValueError("conflicting source cache")
            return json.loads(info.read_text("utf8"))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=downloads.parent) as temp:
            staged = Path(temp) / target.name
            src = media.probe(source)
            if not src["audio_codec"] or end/1000 > src["duration_s"] + .05:
                raise ValueError("invalid media")
            if src["video_codec"] == "h264":
                shutil.copyfile(source, staged)
                if digest(staged) != row["file_hash"]:
                    raise ValueError("copy mismatch")
            else:
                media.transcode_to_h264(source, staged)
            probe = media.probe(staged)
            if (probe["video_codec"] != "h264" or not probe["audio_codec"]
                    or abs(probe["duration_s"]-src["duration_s"]) > .15
                    or end/1000 > probe["duration_s"] + .05):
                raise ValueError("preview mismatch")
            meta = {key: row[key] for key in ("video_id","title","url","channel","downloaded_at")}
            meta.update(probe)
            staged_info = Path(temp) / info.name
            staged_info.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
            staged_stamp = Path(temp) / "receipt.json"
            staged_stamp.write_text(json.dumps(dict(source=row["file_hash"], media=digest(staged),
                                                   info=digest(staged_info))), encoding="utf8")
            created = []
            try:
                for file, dest in ((staged,target),(staged_info,info),(staged_stamp,receipt)):
                    if os.name == "nt":
                        file.rename(dest)
                    else:
                        os.link(file,dest)
                    created.append(dest)
            except Exception:
                for dest in reversed(created):
                    dest.unlink(missing_ok=True)
                raise
            return meta
