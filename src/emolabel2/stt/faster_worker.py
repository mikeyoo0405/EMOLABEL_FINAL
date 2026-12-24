"""Standalone worker in .venv-extract. Never resolve a model by Hub name."""
import json
import os
import sys
import subprocess
from importlib.metadata import version
from pathlib import Path


def _scalar(value):
    # Word timestamps can contain NumPy scalar values.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def read_audio(source):
    """Feed 16 kHz mono samples directly, avoiding the incompatible PyAV file API."""
    import numpy as np
    command = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
               "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000",
               "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"]
    result = subprocess.run(command, capture_output=True, timeout=300)
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace").strip()[-140:]
        raise RuntimeError(f"FFmpeg audio decode failed ({result.returncode}): {detail}")
    if not result.stdout or len(result.stdout) % 4:
        raise ValueError("FFmpeg returned empty or truncated float32 audio")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not np.isfinite(samples).all():
        raise ValueError("FFmpeg returned non-finite audio")
    return samples


def decode(model, source):
    audio = read_audio(source)
    try:
        return _decode(model, audio, beam_size=5)
    except IndexError as exc:
        # A degenerate alignment may fail inside the lazy segment iterator.
        if "boolean index did not match" not in str(exc) or "size of axis is 0" not in str(exc):
            raise
        print("Empty alignment: retry once with deterministic greedy decoding", file=sys.stderr, flush=True)
        try:
            return _decode(model, audio, beam_size=1, temperature=0.0)
        except IndexError as retry:
            if "boolean index did not match" not in str(retry) or "size of axis is 0" not in str(retry):
                raise
            print("Repeated empty alignment: retry in short windows at quiet boundaries",
                  file=sys.stderr, flush=True)
            return _short_windows(model, audio)


def _short_windows(model, audio):
    """Only after repeated alignment failure. Keep word times on the original clock."""
    import numpy as np
    rate = 16000
    start = 0
    segments = []
    while start < len(audio):
        end = len(audio)
        if end-start > 24*rate:
            # Pick a low-energy 100 ms interval between 16 and 21 seconds.
            left = start + 16*rate
            def energy(i):
                return sum(float(x)**2 for x in audio[i:i+rate//10])
            end = min(range(left,left+5*rate,rate//10),key=energy) + rate//20
        chunk = np.pad(audio[start:end], (0,rate))
        result = _decode(model,chunk,beam_size=5,temperature=0.0)
        offset = start/rate
        duration = (end-start)/rate
        for segment in result["segments"]:
            if segment["start"] >= duration:
                continue
            # Never invent or truncate a timestamp at a split or in padding.
            if not segment["words"] or any(not 0 <= t["start"] <= t["end"] <= duration
                                           for t in [segment,*segment["words"]]):
                raise ValueError("Unverified word timing in alignment recovery")
            for t in [segment,*segment["words"]]:
                t["start"] += offset
                t["end"] += offset
            segments.append(segment)
        start = end
    return {"segments":segments,"language":"ko"}


def _decode(model, audio, **options):
    segments, info = model.transcribe(
        audio, language="ko", task="transcribe", condition_on_previous_text=False,
        vad_filter=False, word_timestamps=True, no_speech_threshold=0.6, **options)
    result = []
    for segment in segments:
        item = {name: getattr(segment, name) for name in (
            "start", "end", "text", "no_speech_prob", "avg_logprob", "compression_ratio")}
        item["words"] = [{k: getattr(word, k) for k in ("start", "end", "word", "probability")}
                         for word in segment.words or ()]
        result.append(item)
    return {"segments": result, "language": info.language}


def _cpu_threads() -> int:
    raw = os.environ.get("EMOLABEL_STT_THREADS", "").strip()
    if raw.isascii() and raw.isdigit():
        return max(1, min(16, int(raw)))
    return min(8, max(4, (os.cpu_count() or 4) // 2))


def main(directory, device):
    diagnostics = os.environ.get("EMOLABEL_TURBO_DIAGNOSTICS") == "1"
    if diagnostics:
        print(f"CT2 worker start device={device}", file=sys.stderr, flush=True)
    import ctranslate2
    from faster_whisper import WhisperModel
    if version("faster-whisper") != "1.2.1" or version("ctranslate2") != "4.8.2":
        raise RuntimeError("Check .venv-extract versions")
    if not Path(directory, "tokenizer.json").is_file():
        raise FileNotFoundError("Missing local tokenizer")
    compute = "float16" if device == "cuda" else "int8"
    if device == "cuda" and sys.platform == "linux":
        import ctypes
        # This CT2 wheel requires CUDA 12. Detect missing libraries before native inference.
        ctypes.CDLL("libcublas.so.12")
    supported = ctranslate2.get_supported_compute_types(device)
    if diagnostics:
        print(f"CT2 {device} compute={sorted(supported)} loading model", file=sys.stderr, flush=True)
    if compute not in supported:
        raise RuntimeError(f"{device} lacks {compute}")
    model = WhisperModel(directory, device=device, compute_type=compute,
                         cpu_threads=_cpu_threads(), num_workers=1, local_files_only=True)
    actual = model.model.compute_type
    if device == "cpu" and (model.model.device != "cpu" or not actual.startswith("int8")):
        raise RuntimeError(f"Expected CPU INT8, received {model.model.device} {actual}")
    if diagnostics:
        print(f"RESULT model_load=PASS device={device} compute={actual}", file=sys.stderr, flush=True)
    for line in sys.stdin:
        try:
            source = json.loads(line)
            data = decode(model, source) if source else {"ready": True}
            print(json.dumps(data, allow_nan=False, default=_scalar), flush=True)
        except Exception as exc:
            print(json.dumps({"error": type(exc).__name__ + ": " + str(exc)[:200]}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
