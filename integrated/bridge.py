"""Mount the preserved laboratory application behind a narrow automatic-input adapter."""
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

import automation as auto

# Set before importing app.main: its import calls config.ensure_dirs().
os.environ.update(EMOLABEL_DATA_DIR=str(auto.HERE/"data"),
                  EMOLABEL_HF_HOME=str(auto.HERE/"data/models/huggingface"),
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  PYTHON_DOTENV_DISABLED="1", EMOLABEL_ASR_BACKEND="faster-whisper",
                  EMOLABEL_ASR_LANGUAGE="ko", EMOLABEL_ASR_MODEL="turbo",
                  EMOLABEL_GENDER_MODEL="audeering/wav2vec2-large-robust-24-ft-age-gender", EMOLABEL_ASR_DEVICE="cpu",
                  EMOLABEL_ASR_COMPUTE_TYPE="int8", CUDA_VISIBLE_DEVICES="")
for name in ("HF_TOKEN","EMOLABEL_HF_TOKEN","HUGGINGFACE_HUB_CACHE","HF_HUB_CACHE","TRANSFORMERS_CACHE"):
    os.environ.pop(name, None)

from app import main as original

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method not in ("GET","HEAD"):
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return Response(status_code=403)
    return await call_next(request)


@app.get("/static/app.js")
def integrated_script():
    # The original module is byte-identical. Append a single input tool in its lexical scope.
    script = (auto.HERE/"static/app.js").read_bytes() + b"\n" + Path(__file__).with_name("automation.js").read_bytes()
    return Response(script, media_type="text/javascript", headers={"Cache-Control":"no-store"})


class Collection(BaseModel):
    kind: Literal["urls","channel"]
    value: str = Field(min_length=1, max_length=24000)
    count: int = Field(default=10, ge=1, le=100)


@app.post("/automation", status_code=202)
def start(body: Collection):
    if not body.value.strip():
        raise HTTPException(422, "주소를 입력하세요.")
    try:
        return {"batch": auto.submit(body.kind, body.value.strip(), body.count)}
    except RuntimeError:
        raise HTTPException(409, "이미 자동 수집 중입니다.")


@app.get("/automation/{batch}")
def report(batch: str):
    try:
        raw = auto.read_job(batch)
        job = auto.public(raw)
    except (OSError, ValueError):
        raise HTTPException(404, "수집 기록을 찾을 수 없습니다.")
    if job["status"] not in ("complete","failed") and not auto.active.locked():
        job.update(status="failed", reason="interrupted")
    import team_link
    for clip, source in zip(job["clips"], raw.get("clips", [])):
        key = original.store.make_clip_id(clip["video_id"],clip["start_ms"]/1000,clip["end_ms"]/1000)
        annotation = original.store.read_annotation(key)
        clip["saved"] = annotation is not None
        if annotation:
            clip["confirmed"] = annotation.get("labels", {}).get("emotion")
        if source.get("team"):
            clip["models"] = team_link.display(source["team"])
            clip["gender"] = (source["team"].get("gender") or {}).get("label","unknown")
    return job


@app.post("/api/videos")
def load(req: original.schemas.LoadRequest):
    if not req.url.startswith("emolabel-local:"):
        with auto.cache_lock:
            return original.load_video(req)
    try:
        _, batch, n = req.url.split(":")
        if not n.isdecimal():
            raise ValueError("invalid index")
        clip = auto.read_job(batch)["clips"][int(n)]
        meta = auto.stage_source(auto.ROOT, original.config.DOWNLOADS_DIR, clip, original.media)
    except (OSError, ValueError, IndexError, KeyError, original.media.MediaError):
        raise HTTPException(409, "후보 또는 원본 파일이 없거나 저장된 정보와 다릅니다.")
    vid = meta["video_id"]
    return {**meta, "media_url": f"/media/{vid}.mp4", "clips": original.store.list_clips(vid)}


@app.get("/team/models")
def models():
    import team_link
    return team_link.model_status()


@app.post("/team/manual/{clip_id}")
def manual_models(clip_id: str):
    import team_link
    store = original.store
    try:
        if store.read_annotation(clip_id) is not None:
            raise HTTPException(409, "이미 저장된 구간입니다.")
        wav = store.clip_wav_path(clip_id)
        pre = store.read_prelabels(clip_id)
        if not pre or wav.resolve(strict=True) != wav:
            raise ValueError
        row = dict(manual=clip_id, speech=pre["asr"]["text"], wav_hash=auto.digest(wav))
        team_link.classify([row], lambda n: None)
        if auto.digest(wav) != row["wav_hash"] or store.read_annotation(clip_id) is not None:
            raise ValueError
        return team_link.display(row["team"])
    except (ValueError, KeyError, OSError, RuntimeError, original.store.StoreError):
        raise HTTPException(409, "감정 분석을 완료하지 못했습니다.")


@app.post("/automation/{batch}/review/{index}")
def review(batch: str, index: int):
    import team_link
    try:
        job = auto.read_job(batch)
        if job["status"] != "complete" or index < 0:
            raise ValueError("invalid selection")
        clip = job["clips"][index]
        if not original.youtube.get_meta(clip["video_id"]):
            raise ValueError("missing source")
        return team_link.review(original, clip)
    except (OSError, ValueError, IndexError, KeyError, original.media.MediaError,
            original.youtube.YouTubeError, original.store.StoreError):
        raise HTTPException(409, "이미 저장됐거나 파일이 일치하지 않습니다. 원본과 저장 상태를 확인하세요.")


app.mount("/", original.app)
