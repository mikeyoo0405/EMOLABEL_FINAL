from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter
from typing import Callable

from emolabel2.intake.hashing import sha256_file
from emolabel2.media.probe import probe_media
from emolabel2.paths import resolve_inside_project


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _attempt_number(connection: sqlite3.Connection, video_id: str) -> int:
    return connection.execute(
        "SELECT coalesce(max(attempt_no), 0) + 1 FROM youtube_download_attempts WHERE youtube_video_id=?",
        (video_id,),
    ).fetchone()[0]


def _record(connection: sqlite3.Connection, video_id: str, attempt: int, status: str,
            started_at: str, elapsed_s: float, *, output_path: str | None = None,
            file_hash: str | None = None, error: Exception | None = None,
            yt_dlp_version: str = "") -> None:
    with connection:
        connection.execute(
            """INSERT INTO youtube_download_attempts(
               youtube_video_id, attempt_no, status, started_at, completed_at, elapsed_s,
               output_path, file_hash, error_type, error_message, yt_dlp_version
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (video_id, attempt, status, started_at, _now(), elapsed_s, output_path, file_hash,
             type(error).__name__ if error else "", str(error)[:2000] if error else "",
             yt_dlp_version),
        )


def _download_format() -> str:
    raw = os.environ.get("EMOLABEL_YT_MAX_HEIGHT", "").strip()
    if not raw and os.environ.get("EMOLABEL_PERF_PROFILE", "").strip().lower() == "fast":
        raw = "720"
    if raw.isascii() and raw.isdigit():
        short_side = int(raw)
        if 240 <= short_side <= 2160:
            # Cap the shortest side so vertical 9:16 Shorts stay 720x1280 instead of dropping to 360x640.
            return (
                f"bv*[aspect_ratio>=1][height<={short_side}][vcodec^=avc1]+ba[acodec^=mp4a]/"
                f"bv*[aspect_ratio<1][width<={short_side}][vcodec^=avc1]+ba[acodec^=mp4a]/"
                f"bv*[aspect_ratio>=1][height<={short_side}]+ba/"
                f"bv*[aspect_ratio<1][width<={short_side}]+ba/"
                f"bv*[height<={short_side}]+ba/b[height<={short_side}]/b"
            )
    return "bv*+ba/b"


def _version(python_executable: str, runner: Callable = subprocess.run) -> str:
    result = runner(
        [python_executable, "-m", "yt_dlp", "--version"], capture_output=True,
        text=True, timeout=30, check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def download_registered_urls(
    connection: sqlite3.Connection,
    project_root: Path,
    video_ids: list[str],
    *,
    python_executable: str = sys.executable,
    runner: Callable = subprocess.run,
    media_probe: Callable[[Path], object] = probe_media,
    max_new_successes: int | None = None,
    progress: Callable[[int, int | None], None] | None = None,
    public_access: bool = False,
    item_callback=None,
    stop_when=None,
) -> dict:
    root = Path(project_root).resolve(strict=True)
    batch_dir = resolve_inside_project(root, "data/inbox/batch", must_exist=True)
    work_root = resolve_inside_project(root, "data/work/youtube-downloads")
    work_root.mkdir(parents=True, exist_ok=True)
    try:
        yt_dlp_version = _version(python_executable, runner)
        dependency_error = None
    except Exception as exc:
        yt_dlp_version = ""
        dependency_error = exc
    results = []
    new_successes = 0

    def report_progress() -> None:
        if item_callback is not None and results:
            item_callback(results[-1])
        if progress is not None:
            progress(new_successes, max_new_successes)

    for video_id in video_ids:
        if stop_when is not None and stop_when():
            break
        if max_new_successes is not None and new_successes >= max_new_successes:
            break
        row = connection.execute(
            "SELECT * FROM youtube_sources WHERE youtube_video_id=?", (video_id,),
        ).fetchone()
        if row is None:
            results.append({"youtube_video_id": video_id, "status": "failed",
                            "error_type": "LookupError", "error_message": "URL is not registered"})
            report_progress()
            continue
        attempt = _attempt_number(connection, video_id)
        started_at, started = _now(), perf_counter()
        existing_path = row["local_path"]
        # A different YouTube ID may have supplied the same bytes previously.
        if stop_when and not existing_path:
            prior = connection.execute("""SELECT a.file_hash, s.local_path
                FROM youtube_download_attempts a JOIN youtube_sources s ON s.file_hash=a.file_hash
                WHERE a.youtube_video_id=? AND a.status='skipped_existing' AND a.output_path IS NULL
                ORDER BY a.attempt_no DESC LIMIT 1""",(video_id,)).fetchone()
            if prior and prior[1]:
                try:
                    cached = resolve_inside_project(root,prior[1],require_file=True)
                    valid = sha256_file(cached)==prior[0]
                except (ValueError,OSError):
                    valid = False
                if valid:
                    _record(connection,video_id,attempt,"skipped_existing",started_at,
                            perf_counter()-started,file_hash=prior[0],yt_dlp_version=yt_dlp_version)
                    results.append(dict(youtube_video_id=video_id,status="skipped_existing",file_hash=prior[0]))
                    report_progress()
                    continue
        if row["file_status"] in ("staged", "linked") and existing_path:
            try:
                existing = resolve_inside_project(root, existing_path, must_exist=True, require_file=True)
                digest = sha256_file(existing)
                if digest != row["file_hash"]:
                    raise RuntimeError("existing downloaded file hash changed")
                elapsed = perf_counter() - started
                _record(connection, video_id, attempt, "skipped_existing", started_at, elapsed,
                        output_path=existing_path, file_hash=digest, yt_dlp_version=yt_dlp_version)
                results.append({"youtube_video_id": video_id, "status": "skipped_existing",
                                "output_path": existing_path, "file_hash": digest})
                report_progress()
                continue
            except Exception as exc:
                _record(connection, video_id, attempt, "failed", started_at, perf_counter() - started,
                        error=exc, yt_dlp_version=yt_dlp_version)
                results.append({"youtube_video_id": video_id, "status": "failed",
                                "error_type": type(exc).__name__, "error_message": str(exc)})
                report_progress()
                continue
        if row["rights_status"] == "blocked" or (not public_access and row["rights_status"] != "approved"):
            exc = PermissionError("download requires approved rights status")
            _record(connection, video_id, attempt, "failed", started_at, perf_counter() - started,
                    error=exc, yt_dlp_version=yt_dlp_version)
            results.append({"youtube_video_id": video_id, "status": "failed",
                            "error_type": type(exc).__name__, "error_message": str(exc)})
            report_progress()
            continue
        if dependency_error is not None:
            exc = RuntimeError(f"yt-dlp is unavailable: {dependency_error}")
            _record(connection, video_id, attempt, "failed", started_at, perf_counter() - started, error=exc)
            results.append({"youtube_video_id": video_id, "status": "failed",
                            "error_type": type(exc).__name__, "error_message": str(exc)})
            report_progress()
            continue
        attempt_dir = resolve_inside_project(root, work_root / video_id / f"attempt-{attempt}")
        try:
            attempt_dir.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            elapsed = perf_counter() - started
            _record(connection, video_id, attempt, "failed", started_at, elapsed,
                    error=exc, yt_dlp_version=yt_dlp_version)
            results.append({"youtube_video_id": video_id, "status": "failed",
                            "error_type": type(exc).__name__, "error_message": str(exc),
                            "elapsed_s": elapsed})
            report_progress()
            continue
        command = [
            python_executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
            "--socket-timeout", "30", "--retries", "2", "--fragment-retries", "2",
            "--restrict-filenames", "--merge-output-format", "mp4",
            "--remux-video", "mp4", "-f", _download_format(), "--no-overwrites",
            "-o", str(attempt_dir / "download.%(ext)s"), row["canonical_url"],
        ]
        if os.getenv("EMOLABEL_CLIP_SCREEN") == "1":
            command[-1:-1] = ["--no-simulate","--print","video:%(.{id,title,description})j"]
        try:
            completed = runner(command, capture_output=True, text=True, timeout=600, check=False)
            if completed.returncode != 0:
                message = (completed.stderr or completed.stdout or "yt-dlp failed").strip()
                raise RuntimeError(message[-2000:])
            if os.getenv("EMOLABEL_CLIP_SCREEN") == "1":
                from emolabel2.screening import remember
                for line in (completed.stdout or "").splitlines():
                    if not line.startswith("{"):
                        continue
                    try:
                        metadata=json.loads(line)
                    except ValueError:
                        continue
                    if metadata.get("id")==video_id:
                        remember(connection,video_id,metadata.get("title"),metadata.get("description"))
            files = list(attempt_dir.glob("*.mp4"))
            if len(files) != 1:
                raise RuntimeError(f"expected exactly one MP4 output, found {len(files)}")
            downloaded = resolve_inside_project(root, files[0], must_exist=True, require_file=True)
            media_probe(downloaded)
            digest = sha256_file(downloaded)
            if stop_when and connection.execute(
                "SELECT 1 FROM youtube_sources WHERE file_hash=? AND youtube_video_id!=?",
                (digest,video_id)).fetchone():
                _record(connection,video_id,attempt,"skipped_existing",started_at,
                        perf_counter()-started,file_hash=digest,yt_dlp_version=yt_dlp_version)
                results.append(dict(youtube_video_id=video_id,status="skipped_existing",file_hash=digest))
                report_progress()
                continue
            destination = batch_dir / f"youtube-{video_id}-{digest[:12]}.mp4"
            if destination.exists():
                if sha256_file(destination) != digest:
                    raise FileExistsError(f"batch destination conflicts: {destination.name}")
            else:
                # Atomic publication must not overwrite a concurrent download.
                try:
                    linked = False
                    try:
                        os.link(downloaded, destination)
                        linked = True
                    except PermissionError:
                        if os.name != "nt":
                            raise
                        # Windows rename refuses a concurrent destination.
                        os.rename(downloaded, destination)
                except FileExistsError:
                    if sha256_file(destination) != digest:
                        raise FileExistsError(f"batch destination conflicts: {destination.name}")
                else:
                    if linked:
                        downloaded.unlink()
            relative = destination.relative_to(root).as_posix()
            with connection:
                connection.execute(
                    """UPDATE youtube_sources SET file_status='staged', local_path=?, file_hash=?,
                       updated_at=? WHERE youtube_video_id=?""",
                    (relative, digest, _now(), video_id),
                )
            elapsed = perf_counter() - started
            _record(connection, video_id, attempt, "completed", started_at, elapsed,
                    output_path=relative, file_hash=digest, yt_dlp_version=yt_dlp_version)
            results.append({"youtube_video_id": video_id, "status": "completed",
                            "output_path": relative, "file_hash": digest, "elapsed_s": elapsed})
            new_successes += 1
        except Exception as exc:
            elapsed = perf_counter() - started
            _record(connection, video_id, attempt, "failed", started_at, elapsed,
                    error=exc, yt_dlp_version=yt_dlp_version)
            results.append({"youtube_video_id": video_id, "status": "failed",
                            "error_type": type(exc).__name__, "error_message": str(exc),
                            "elapsed_s": elapsed})
        report_progress()
    return {"schema": "emolabel2.youtube-download.v1", "yt_dlp_version": yt_dlp_version,
            "items": results}


def write_download_reports(report: dict, json_path: Path, csv_path: Path) -> None:
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    fields = ["youtube_video_id", "status", "output_path", "file_hash", "elapsed_s",
              "error_type", "error_message", "candidate_count"]
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: item.get(field) for field in fields} for item in report["items"])
