"""Verified, independent MP4 copies for downstream analysis, never gold data."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from emolabel2.intake.hashing import sha256_file
from emolabel2.paths import resolve_candidate_clip, resolve_inside_project


def verify(path, duration_ms):
    if not 3000 <= duration_ms <= 12000:
        raise ValueError("invalid candidate interval")
    result = subprocess.run([
        "ffprobe", "-v", "error", "-count_packets", "-show_entries",
        "stream=codec_type,nb_read_packets,start_time,duration", "-of", "json", str(path)
    ], capture_output=True, check=True, timeout=45)
    streams = json.loads(result.stdout)["streams"]
    for kind in ("video", "audio"):
        stream = next((s for s in streams if s["codec_type"] == kind), None)
        if not stream or int(stream.get("nb_read_packets", 0)) < 1:
            raise ValueError(f"missing or empty {kind} stream")
        if not math.isclose(float(stream["duration"]), duration_ms / 1000, abs_tol=.15):
            raise ValueError(f"{kind} duration mismatch")
        if not math.isclose(float(stream["start_time"]), 0, abs_tol=.10):
            raise ValueError(f"{kind} start mismatch")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
                    "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
                   check=True, capture_output=True, timeout=60)


def publish(root, source_id, row, *, review=False):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", source_id):
        raise ValueError("unsafe source id")
    start, end = row["start_ms"], row["end_ms"]
    source = resolve_candidate_clip(root, row["clip_path"])
    digest = row["file_hash"]
    if sha256_file(source) != digest:
        raise ValueError("candidate SHA-256 mismatch")
    directory = resolve_inside_project(root, "data/review_mp4" if review else "data/team_mp4")
    directory.mkdir(parents=True, exist_ok=True)
    target = resolve_inside_project(root, directory / f"{source_id}_{start:09d}_{end:09d}.mp4")
    if not target.exists():
        # Stage outside the consumer folder. Atomic link never replaces an existing file.
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            staged = Path(tmp) / "clip.mp4"
            shutil.copyfile(source, staged)
            if sha256_file(staged) != digest:
                raise ValueError("copy SHA-256 mismatch")
            verify(staged, end - start)
            try:
                if os.name == "nt":
                    os.rename(staged, target)  # On Windows rename refuses existing targets.
                else:
                    os.link(staged, target)
                return target
            except FileExistsError:
                pass
    if target.is_symlink() or sha256_file(target) != digest:
        raise FileExistsError(f"conflicting team clip: {target.name}")
    verify(target, end - start)
    return target


def deliver(db, root, video_id, selected, *, failed=None, review_ids=()):
    source = db.execute("""SELECT y.youtube_video_id FROM youtube_sources y
        JOIN videos v ON y.file_hash=v.file_hash WHERE v.video_id=?
        ORDER BY y.created_at,y.youtube_video_id LIMIT 1""", (video_id,)).fetchone()
    files, errors = {}, []
    for cid in dict.fromkeys(selected):
        row = db.execute("SELECT * FROM candidates WHERE candidate_id=? AND video_id=?",
                         (cid, video_id)).fetchone()
        review = db.execute("SELECT review_status FROM reviews WHERE candidate_id=? ORDER BY rowid DESC LIMIT 1",
                            (cid,)).fetchone()
        if review and review[0] in ("rejected", "deferred"):
            continue
        try:
            files[cid] = str(publish(root, source[0] if source else video_id, row, review=cid in review_ids))
        except Exception as exc:
            if failed is not None:
                failed[cid] = type(exc).__name__
            errors.append(f"{cid}: {type(exc).__name__}: {exc}")
    if errors and (failed is None or not files):
        raise RuntimeError("handoff failed: " + " | ".join(errors))
    return files
