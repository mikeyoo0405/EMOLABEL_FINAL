"""Local-only GPU inspection and optional same-input Whisper comparison."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter
from urllib.request import urlopen


def inspect():
    result={}
    try:
        result['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=20).stdout.strip()
    except Exception as exc: result['nvidia_error']=type(exc).__name__
    try:
        import torch
        result.update(torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            result.update(cuda_name=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory)
    except Exception as exc: result['torch_error']=type(exc).__name__
    try:
        with urlopen('http://127.0.0.1:11434/api/ps',timeout=10) as response:
            models=json.load(response).get('models',[])
        result['ollama_loaded_models']=[{k:m.get(k) for k in ('name','size','size_vram','expires_at')} for m in models]
    except Exception as exc: result['ollama_error']=type(exc).__name__
    result['notes']='size_vram shows current residency, not measured GPU utilization. No loaded model means unknown.'
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--compare',help='project-local media path; runs CPU and CUDA on the same input')
    args=parser.parse_args()
    result=inspect()
    if args.compare:
        from emolabel2.stt.whisper_local import transcribe_with_whisper,WhisperConfig
        from emolabel2.paths import resolve_inside_project
        root=Path.cwd().resolve()
        source=resolve_inside_project(root,args.compare,must_exist=True,require_file=True)
        result['comparison']=[]
        for device in ['cpu']+(['cuda'] if result.get('cuda_available') else []):
            started=perf_counter()
            try:
                output=transcribe_with_whisper(source,root,WhisperConfig(device=device))
                result['comparison'].append(dict(requested=device,actual=output.execution_device,fallback=output.fallback_reason,
                    elapsed_including_model_load_s=perf_counter()-started,segment_count=len(output.segments)))
            except Exception as exc: result['comparison'].append(dict(requested=device,error_type=type(exc).__name__))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
