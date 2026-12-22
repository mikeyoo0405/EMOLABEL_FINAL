"""Lazy, immutable browser previews and server-side waveform peak caches."""
from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from emolabel2.media.probe import find_media_tool, probe_media
from emolabel2.local_files import publish_file
from emolabel2.paths import resolve_inside_project


class WebMediaError(RuntimeError):
    pass


def _cache_paths(project_root: Path, video_id: str, file_hash: str) -> tuple[Path, Path]:
    root = resolve_inside_project(project_root, "data/web_cache")
    root.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in video_id)
    stem = f"{safe_id}-{file_hash[:16]}"
    return root / f"{stem}.h264-preview.mp4", root / f"{stem}.peaks.json"


def ensure_browser_preview(project_root: Path, source: Path, video_id: str, file_hash: str) -> Path:
    """Create one H.264/AAC fast-start preview without modifying the source."""
    preview, _ = _cache_paths(project_root, video_id, file_hash)
    if preview.is_file() and preview.stat().st_size > 0:
        return preview
    info = probe_media(source)
    ffmpeg = find_media_tool("ffmpeg")
    preview.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{preview.name}.", suffix=".tmp", dir=preview.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    command = [ffmpeg, "-v", "error", "-y", "-i", str(source)]
    if info.video_codec == "h264":
        command += ["-c:v", "copy"]
    else:
        command += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    if info.has_audio:
        command += ["-c:a", "aac", "-b:a", "128k"]
    else:
        command += ["-an"]
    command += ["-movflags", "+faststart", "-f", "mp4", str(temporary)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        if completed.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
            detail = completed.stderr.strip()[-1200:]
            raise WebMediaError(f"H.264 preview creation failed: {detail or 'empty output'}")
        try:
            publish_file(temporary, preview)
        except FileExistsError:
            pass
        return preview
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WebMediaError(f"H.264 preview creation failed: {type(exc).__name__}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def load_or_create_peaks(
    project_root: Path, source: Path, video_id: str, file_hash: str, duration_s: float,
    *, samples_per_second: int = 25,
) -> dict:
    """Compute normalized max-amplitude buckets with FFmpeg; never decode MP4 in JS."""
    _, cache = _cache_paths(project_root, video_id, file_hash)
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    ffmpeg = find_media_tool("ffmpeg")
    command = [ffmpeg, "-v", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", "8000",
               "-f", "s16le", "-"]
    try:
        completed = subprocess.run(command, capture_output=True, timeout=300, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WebMediaError(f"waveform extraction failed: {type(exc).__name__}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()[-1200:]
        raise WebMediaError(f"waveform extraction failed: {detail or 'unknown error'}")
    samples = array("h")
    samples.frombytes(completed.stdout)
    if sys.byteorder != "little":
        samples.byteswap()
    bucket_count = max(1, round(float(duration_s) * samples_per_second))
    peaks: list[float] = []
    total = len(samples)
    for index in range(bucket_count):
        start = index * total // bucket_count
        end = (index + 1) * total // bucket_count
        peaks.append(float(max((abs(value) for value in samples[start:end]), default=0)))
    top = max(peaks, default=0.0) or 1.0
    payload = {"duration_s": float(duration_s), "samples_per_sec": samples_per_second,
               "peaks": [round(value / top, 4) for value in peaks]}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{cache.name}.", suffix=".tmp", dir=cache.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            publish_file(temporary_name, cache)
        except FileExistsError:
            pass
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return payload


def cached_preview(project_root: Path, video_id: str, file_hash: str) -> Path | None:
    """Cache hit only; never starts FFmpeg or changes existing media."""
    preview, _ = _cache_paths(project_root, video_id, file_hash)
    return preview if preview.is_file() and preview.stat().st_size > 0 else None
