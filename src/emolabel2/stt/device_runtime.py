"""One resident Whisper model, serialized inference and CUDA OOM fallback."""
import threading

_lock=threading.RLock()
_key=None
_model=None


def select_device(requested,torch):
    return 'cuda' if requested in ('auto','cuda') and torch.cuda.is_available() else 'cpu'


def infer(whisper,torch,path,source,requested):
    global _key,_model
    with _lock:
        device=select_device(requested,torch)
        fallback=None
        for attempt in range(2):
            try:
                stat=path.stat()
                key=(str(path),stat.st_size,stat.st_mtime_ns,device)
                if _key!=key:
                    _model=None
                    _key=None
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    _model=whisper.load_model(str(path),device=device)
                    _key=key
                result=_model.transcribe(str(source),language='ko',task='transcribe',word_timestamps=True,
                    verbose=None,fp16=device=='cuda',condition_on_previous_text=False,hallucination_silence_threshold=1.0)
                return result,device,fallback
            except RuntimeError as exc:
                if device!='cuda' or attempt or 'out of memory' not in str(exc).lower(): raise
                _model=None
                _key=None
                torch.cuda.empty_cache()
                device='cpu'
                fallback='cuda_out_of_memory'
