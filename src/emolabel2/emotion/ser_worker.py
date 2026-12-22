"""Offline, CPU-only SenseVoice worker; stdout is a JSON-lines protocol."""
from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time

from emolabel2.emotion.multimodal import parse_emotion


def main():
    model_dir = Path(sys.argv[1]).resolve(strict=True)
    # No Hub or other network fallback, including during library import/model load.
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    if hasattr(os, 'nice'):
        os.nice(5)
    def blocked(*args, **kwargs):
        raise RuntimeError('SER network access is disabled; install all model assets locally')
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    def send(value):
        print(json.dumps(value, ensure_ascii=False), flush=True)
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            from funasr import AutoModel
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            model = AutoModel(model=str(model_dir), device='cpu',
                              disable_update=True, trust_remote_code=False)
        send(dict(ready=True, load_s=time.perf_counter()-started,
                  funasr=importlib.metadata.version('funasr'), torch=torch.__version__, device='cpu'))
    except Exception as exc:
        send(dict(ready=False, error_type=type(exc).__name__))
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                output = model.generate(input=request['wav'], cache={}, language='ko',
                                        use_itn=False, batch_size_s=12)
            # Never retain the model's alternative transcript or change Whisper text.
            if not isinstance(output, list) or len(output) != 1 or not isinstance(output[0].get('text'), str):
                raise ValueError('invalid SenseVoice response')
            send(parse_emotion(output[0]['text']))
        except Exception as exc:
            error_type = type(exc).__name__
            if isinstance(exc, MemoryError) or 'out of memory' in str(exc).lower():
                error_type = 'OutOfMemory'
            elif 'cuda' in str(exc).lower():
                error_type = 'CudaError'
            send(dict(status='failed', emotion=None, error_type=error_type))


if __name__ == '__main__':
    main()
