"""One persistent local CT2 process, serialized across concurrent batches."""
import atexit
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import sysconfig

from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file

VERSION = "1.2.1"
DIRECTORY = "models/faster-whisper/turbo"
_lock = threading.RLock()
_process = _key = None
_cpu_reason = None


@lru_cache(maxsize=2)
def _digest(files):
    return hashlib.sha256("".join(sha256_file(p) for p, *_ in files).encode()).hexdigest()


def identity(root):
    files = []
    for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"):
        path = resolve_inside_project(root, Path(DIRECTORY) / name)
        if not path.exists() and name == "vocabulary.json":
            continue
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Local CT2 model file required: {path}")
        stat = path.stat()
        files.append((path, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    fingerprint = _digest(tuple(files))
    if json.loads((root / DIRECTORY / "preprocessor_config.json").read_text("utf-8")).get("feature_size") != 128:
        raise ValueError("Expected turbo preprocessor with 128 mel bins")
    return fingerprint


@atexit.register
def close():
    global _process, _key
    if _process is not None:
        if _process.poll() is None:
            _process.kill()
        _process.wait(timeout=10)
        _process.stdin.close()
        _process.stdout.close()
        _process = _key = None


def _stt_threads() -> int:
    raw = os.environ.get("EMOLABEL_STT_THREADS", "").strip()
    if raw.isascii() and raw.isdigit():
        return max(1, min(16, int(raw)))
    return min(8, max(4, (os.cpu_count() or 4) // 2))


def _request(root, fingerprint, device, source):
    global _process, _key
    key = root, fingerprint, device
    if _key != key or _process.poll() is not None:
        close()
        threads = str(_stt_threads())
        env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS=threads, EMOLABEL_STT_THREADS=threads)
        if device == "cuda":
            # Scope existing pip CUDA libraries to the CT2 child, including after restarts.
            bases = [*sorted((root / ".venv-extract/lib").glob("python*/site-packages/nvidia")),
                     Path(sysconfig.get_path("purelib")) / "nvidia"]
            dirs = [str(base / lib / "lib") for base in bases
                    for lib in ("cublas", "cudnn", "cuda_runtime", "cu12")
                    if (base / lib / "lib").is_dir()]
            for lib in (Path("/usr/local/cuda-12/lib64"), *sorted(Path("/usr/local").glob("cuda-12.*/lib64"))):
                if (lib / "libcublas.so.12").is_file():
                    dirs.append(str(lib))
            if dirs:
                env["LD_LIBRARY_PATH"] = ":".join(filter(None, [env.get("LD_LIBRARY_PATH"), *dirs]))
        _process = subprocess.Popen(
            [str(root / ".venv-extract/bin/python"), "-I", "-B",
             str(Path(__file__).with_name("faster_worker.py")), str(root / DIRECTORY), device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env=env)
        _key = key
    # Bound model initialization and lazy decoding, including native CUDA hangs.
    timer = threading.Timer(900, _process.kill)
    timer.daemon = True
    timer.start()
    try:
        _process.stdin.write(json.dumps(str(source)) + "\n")
        _process.stdin.flush()
        line = _process.stdout.readline()
        if not line:
            raise RuntimeError(f"{device} CT2 process exited or timed out ({_process.poll()})")
        raw = json.loads(line)
        if "error" in raw:
            raise RuntimeError(raw["error"])
        return raw
    finally:
        timer.cancel()


def infer(root, source, device):
    global _cpu_reason
    with _lock:
        fingerprint = identity(root)
        reason = None
        if device != "cpu":
            if _cpu_reason is None:
                try:
                    return _request(root, fingerprint, "cuda", source), "cuda", None
                except (OSError, ValueError, RuntimeError) as exc:
                    close()
                    reason = str(exc)[:180]
                    if os.environ.get("EMOLABEL_TURBO_DIAGNOSTICS") == "1":
                        print(f"RESULT cuda=FAIL fallback=cpu reason={reason}", flush=True)
            else:
                reason = _cpu_reason
        raw = _request(root, fingerprint, "cpu", source)
        if reason:
            _cpu_reason = reason
        return raw, "cpu", reason
