"""Bounded audio-only backfill in an isolated, reusable local worker."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
import time
import wave
import atexit

from emolabel2.emotion.multimodal import LABELS, save_audio, refresh_comparison
from emolabel2.intake.hashing import sha256_file
from emolabel2.paths import resolve_candidate_clip, resolve_inside_project


class SerUnavailableError(RuntimeError):
    pass


def model_identity(root):
    directory = resolve_inside_project(root, 'models/ser/SenseVoiceSmall', must_exist=True)
    manifest_path = resolve_inside_project(root, directory/'emolabel-provenance.json', require_file=True)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('source') != 'https://modelscope.cn/models/iic/SenseVoiceSmall' or not manifest.get('revision'):
        raise ValueError('invalid SER model provenance')
    files = manifest.get('files', {})
    if not {'model.pt','config.yaml'}.issubset(files):
        raise ValueError('incomplete local SER model manifest')
    # Hash once per backfill worker, not for every candidate or list request.
    for name, expected in files.items():
        path = resolve_inside_project(root, directory/name, require_file=True)
        if not path.is_relative_to(directory) or sha256_file(path) != expected:
            raise ValueError('SER model checksum mismatch')
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return directory, fingerprint


class Worker:
    def __init__(self, root):
        directory, self.fingerprint = model_identity(root)
        # venv interpreters are normally symlinks; constrain its containing environment.
        envdir = resolve_inside_project(root, '.venv-ser', must_exist=True)
        executable = envdir/'bin/python'
        if not executable.is_file():
            raise SerUnavailableError('Create .venv-ser first; see docs/MULTIMODAL_EMOTION.md')
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(root)/'src')
        env.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        cache=resolve_inside_project(root,'.cache/ser')
        env.update(XDG_CACHE_HOME=str(cache),TORCH_HOME=str(cache/'torch'),
                   HF_HOME=str(cache/'unused-hf'),
                   MODELSCOPE_CACHE=str(resolve_inside_project(root,'models/ser/modelscope-cache')))
        for secret in ('YOUTUBE_API_KEY','HF_TOKEN','HUGGING_FACE_HUB_TOKEN'):
            env.pop(secret,None)
        self.process = subprocess.Popen([str(executable), '-m', 'emolabel2.emotion.ser_worker', str(directory)],
            cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1)
        self.messages = queue.Queue()
        def read():
            try:
                for line in self.process.stdout:
                    self.messages.put(line)
            except (OSError, ValueError):
                pass  # Stream was closed by timeout/cancellation.
            finally:
                self.messages.put(None)
        threading.Thread(target=read, daemon=True).start()
        try:
            self.details = self.receive(180)
            if not self.details.get('ready'):
                raise SerUnavailableError('SER load failed: '+self.details.get('error_type','unknown'))
        except BaseException:
            self.close()
            raise

    def receive(self, timeout):
        try:
            line = self.messages.get(timeout=timeout)
        except queue.Empty as exc:
            self.close()
            raise TimeoutError('SER worker timeout') from exc
        if line is None:
            raise SerUnavailableError('SER worker exited')
        return json.loads(line)

    def infer(self, wav):
        self.process.stdin.write(json.dumps({'wav':str(wav)})+'\n')
        self.process.stdin.flush()
        return self.receive(120)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()


_pool_lock = threading.Lock()
_pool = {'worker':None, 'root':None, 'timer':None, 'failed_until':0}


def close_idle_worker():
    with _pool_lock:
        if _pool['timer'] is not None:
            _pool['timer'].cancel()
        if _pool['worker'] is not None:
            _pool['worker'].close()
        _pool.update(worker=None,root=None,timer=None)


atexit.register(close_idle_worker)


class SharedWorker:
    """Reuse a CPU model between consecutive videos; release after 60s idle."""
    def __init__(self, root):
        with _pool_lock:
            if time.monotonic() < _pool['failed_until']:
                raise SerUnavailableError('SER load cooldown; use failed-only retry after fixing installation')
            if _pool['timer'] is not None:
                _pool['timer'].cancel()
                _pool['timer']=None
            key=str(Path(root).resolve())
            reused=(_pool['worker'] is not None and _pool['root']==key
                    and _pool['worker'].process.poll() is None)
            if not reused:
                if _pool['worker'] is not None:
                    _pool['worker'].close()
                _pool.update(worker=None,root=None)
                try:
                    _pool.update(worker=Worker(root),root=key)
                except Exception:
                    _pool['failed_until']=time.monotonic()+300
                    raise
            self.worker=_pool['worker']
            self.fingerprint=self.worker.fingerprint
            self.details=dict(self.worker.details)
            if reused:
                self.details['load_s']=0

    def infer(self,wav):
        return self.worker.infer(wav)

    def discard(self):
        close_idle_worker()

    def close(self):
        with _pool_lock:
            if _pool['worker'] is self.worker and _pool['timer'] is None:
                def expire():
                    with _pool_lock:
                        # A cancelled timer may already be waiting for this lock.
                        if _pool['timer'] is timer and _pool['worker'] is self.worker:
                            self.worker.close()
                            _pool.update(worker=None,root=None,timer=None)
                timer=threading.Timer(60,expire)
                timer.daemon=True
                _pool['timer']=timer
                timer.start()


@contextmanager
def inference_lock(root):
    from emolabel2.local_files import try_lock
    path = resolve_inside_project(root, 'data/work/ser.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle, try_lock(handle) as acquired:
        if not acquired:
            raise SerUnavailableError('Audio emotion analysis is already running')
        yield


def extract_audio(root, row, directory):
    clip = resolve_candidate_clip(root, row['clip_path'])
    if sha256_file(clip) != row['file_hash']:
        raise ValueError('candidate SHA-256 mismatch')
    wav = Path(directory)/'audio.wav'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-threads','1','-protocol_whitelist','file,pipe','-i',str(clip),
                    '-map','0:a:0','-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],
                   check=True, capture_output=True, timeout=60)
    with wave.open(str(wav),'rb') as audio:
        duration = audio.getnframes()/audio.getframerate()
        if (audio.getframerate(),audio.getnchannels(),audio.getsampwidth()) != (16000,1,2):
            raise ValueError('invalid SER WAV format')
        if not 2.8 <= duration <= 12.3:
            raise ValueError('invalid SER audio duration')
    if sha256_file(clip) != row['file_hash']:
        raise ValueError('candidate changed during audio extraction')
    return wav


def backfill(connection, root, candidate_ids, *, retry_failed=False, progress=None,
             worker_factory=Worker, audio_extractor=extract_audio):
    """No calls to download, VAD, Whisper, Qwen, review or export."""
    results = []
    with inference_lock(root):
        if retry_failed:
            with _pool_lock:
                _pool['failed_until']=0
        worker = None
        load_error = None
        try:
            for cid in dict.fromkeys(candidate_ids):
                row = connection.execute('SELECT * FROM candidates WHERE candidate_id=?',(cid,)).fetchone()
                if row is None:
                    raise LookupError('candidate not found')
                previous = connection.execute('''SELECT * FROM audio_emotion_predictions
                    WHERE candidate_id=? AND clip_hash=? ORDER BY id DESC LIMIT 1''',(cid,row['file_hash'])).fetchone()
                if previous is not None and (not retry_failed or previous['status'] != 'failed'):
                    with connection:
                        refresh_comparison(connection,cid)
                    item = dict(candidate_id=cid,status='cached',stage='audio_emotion')
                elif retry_failed and previous is None:
                    item = dict(candidate_id=cid,status='not_failed',stage='audio_emotion')
                else:
                    start = time.perf_counter()
                    fingerprint = 'unavailable'
                    details = {'started_at':datetime.now(timezone.utc).isoformat()}
                    inference_started=False
                    try:
                        loaded_now = False
                        if load_error is not None:
                            raise SerUnavailableError(load_error)
                        if worker is None:
                            try:
                                worker = SharedWorker(root) if worker_factory is Worker else worker_factory(root)
                                loaded_now = True
                            except Exception as exc:
                                load_error = type(exc).__name__
                                raise
                        fingerprint = worker.fingerprint
                        details.update(worker.details)
                        details['model_load_s']=details.pop('load_s',0) if loaded_now else 0
                        details.pop('load_s',None)
                        work = resolve_inside_project(root, 'data/work/ser')
                        work.mkdir(parents=True, exist_ok=True)
                        with tempfile.TemporaryDirectory(prefix='inference-',dir=work) as temp:
                            decode_start=time.perf_counter()
                            wav = audio_extractor(root,row,temp)
                            details['decode_s']=time.perf_counter()-decode_start
                            inference_start=time.perf_counter()
                            inference_started=True
                            result = worker.infer(wav)
                            details['inference_s']=time.perf_counter()-inference_start
                        if result.get('status') not in ('completed','uncertain','failed'):
                            raise ValueError('invalid SER worker result')
                        if (result['status']=='completed') != (result.get('emotion') in LABELS):
                            raise ValueError('inconsistent SER emotion/status')
                        if result.get('confidence') is not None:
                            raise ValueError('unexpected confidence in categorical output')
                        if result.get('error_type') in ('OutOfMemory','CudaError'):
                            load_error=result['error_type']
                            getattr(worker,'discard',worker.close)()
                            worker=None
                    except Exception as exc:
                        result = dict(status='failed',emotion=None,error_type=type(exc).__name__)
                        if isinstance(exc,MemoryError) or 'out of memory' in str(exc).lower():
                            result['error_type']='OutOfMemory'
                        if worker is not None and inference_started:
                            getattr(worker,'discard',worker.close)()
                            worker=None
                    elapsed = time.perf_counter()-start
                    details['ended_at']=datetime.now(timezone.utc).isoformat()
                    save_audio(connection,cid,row['file_hash'],fingerprint,result,elapsed,details)
                    item = dict(candidate_id=cid,stage='audio_emotion',elapsed_s=elapsed,**result)
                results.append(item)
                if progress:
                    progress(item)
        finally:
            if worker is not None:
                worker.close()
    return results
