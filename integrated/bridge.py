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
        fetch_site = request.headers.get("sec-fetch-site")
        if fetch_site and fetch_site not in ("same-origin", "none"):
            return Response(status_code=403)
    response = await call_next(request)
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Content-Security-Policy", "frame-ancestors 'none'")
    if request.url.path.startswith(("/automation", "/team/")):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.get("/static/app.js")
def integrated_script():
    # The original module is byte-identical. Append a single input tool in its lexical scope.
    script = (auto.HERE/"static/app.js").read_bytes() + b"\n" + Path(__file__).with_name("automation.js").read_bytes()
    return Response(script, media_type="text/javascript", headers={"Cache-Control":"no-store"})


@app.get("/integrated/automation.css")
def integrated_style():
    css = Path(__file__).with_name("automation.css").read_bytes()
    return Response(css, media_type="text/css", headers={"Cache-Control":"no-store"})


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


def _safe_read_annotation(key: str):
    try:
        return original.store.read_annotation(key)
    except (OSError, ValueError, original.store.StoreError):
        return None


import threading
_review_write = threading.Lock()


if hasattr(original, "save_annotation"):
    @app.post("/api/clips/{clip_id}/annotation")
    def save_guarded(clip_id: str, req: original.schemas.AnnotationIn):
        with _review_write:
            return original.save_annotation(clip_id, req)


def _discard_path(batch, key):
    import analytics
    auto.job_file(batch)
    if not analytics._CLIP_ID_RE.fullmatch(key):
        raise ValueError("invalid clip")
    return auto.JOBS / "discarded" / batch / key


def _key(row):
    return original.store.make_clip_id(row["video_id"], row["start_ms"]/1000, row["end_ms"]/1000)


@app.post("/automation/{batch}/discard/{index}/{key}")
def discard(batch: str, index: int, key: str):
    import team_link
    try:
        job = auto.read_job(batch)
        if job["status"] != "complete" or index < 0 or _key(job["clips"][index]) != key:
            raise ValueError
        dest = _discard_path(batch, key)
        store = original.store
        with _review_write, team_link.LOCK:
            folder = store.clip_dir(key)
            if dest.resolve() != dest or folder.resolve() != folder:
                raise ValueError
            if store.read_annotation(key) is not None or os.path.lexists(folder/"annotation.json"):
                raise ValueError
            if not dest.exists():
                meta = (store.read_prelabels(key) or {}).get("team_meta") or {}
                if meta.get("batch_id") not in (None, batch):
                    raise ValueError
                if auto.digest(store.clip_video_path(key)) != job["clips"][index]["clip_hash"]:
                    raise ValueError
                dest.parent.mkdir(parents=True, exist_ok=True)
                folder.rename(dest)
        return {"discarded": True, "clip_id": key}
    except (ValueError, TypeError, KeyError, IndexError, OSError, original.store.StoreError):
        raise HTTPException(409, "저장 상태 또는 파일이 변경되어 폐기하지 않았습니다.")


def _compute_stats(batch: str, raw: dict, preloaded_annotations: dict | None = None):
    import analytics
    import team_link
    events_dir = auto.JOBS / "review_events"
    annotations = {} if preloaded_annotations is None else dict(preloaded_annotations)
    review_events = {}
    active = []
    for source in raw.get("clips", []):
        if not isinstance(source, dict):
            continue
        try:
            key = original.store.make_clip_id(source["video_id"], source["start_ms"]/1000, source["end_ms"]/1000)
        except (KeyError, TypeError, ValueError):
            continue
        if _discard_path(batch, key).is_dir():
            continue
        active.append(source)
        if key not in annotations:
            annotations[key] = _safe_read_annotation(key)
        review_events[key] = analytics.read_review_events(events_dir, key)
    return analytics.compute_batch_stats(
        batch, {**raw, "clips": active}, annotations, review_events,
        clip_id_fn=original.store.make_clip_id,
        display_fn=team_link.display,
        reasons_fn=team_link.public_reasons,
    )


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
    annotations = {}
    for clip, source in zip(job["clips"], raw.get("clips", [])):
        key = original.store.make_clip_id(clip["video_id"],clip["start_ms"]/1000,clip["end_ms"]/1000)
        clip["clip_id"] = key
        clip["discarded"] = _discard_path(batch, key).is_dir()
        annotation = _safe_read_annotation(key)
        annotations[key] = annotation
        clip["saved"] = annotation is not None
        if isinstance(annotation, dict):
            clip["confirmed"] = (annotation.get("labels") or {}).get("emotion")
        if isinstance(source.get("team"), dict):
            clip["models"] = team_link.display(source["team"])
            gender_view = team_link.public_gender(source["team"])
            clip["gender"] = gender_view["label"]
            if gender_view["probs"] is not None:
                clip["gender_probs"] = gender_view["probs"]
            clip["review_reasons"] = team_link.public_reasons(source["team"])
    if job.get("status") == "complete":
        job["stats"] = _compute_stats(batch, raw, preloaded_annotations=annotations)
    return job


@app.get("/automation/{batch}/stats")
def batch_stats(batch: str):
    try:
        raw = auto.read_job(batch)
    except (OSError, ValueError):
        raise HTTPException(404, "수집 기록을 찾을 수 없습니다.")
    if raw.get("status") != "complete":
        raise HTTPException(409, "완료된 수집 작업만 통계를 조회할 수 있습니다.")
    return _compute_stats(batch, raw)


@app.post("/api/videos")
def load(req: original.schemas.LoadRequest):
    if not req.url.startswith("emolabel-local:"):
        with auto.cache_lock:
            return original.load_video(req)
    try:
        _, batch, n = req.url.split(":")
        if not (n.isascii() and n.isdecimal()):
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
    import sys
    import analytics
    import team_link
    if not analytics._CLIP_ID_RE.fullmatch(clip_id):
        raise HTTPException(409, "감정 분석을 완료하지 못했습니다.")
    store = original.store
    if not auto.active.acquire(blocking=False):
        raise HTTPException(409, "자동 수집·분류 작업이 진행 중입니다. 완료 후 다시 시도하세요.")
    try:
        if not team_link.CLASSIFY_LOCK.acquire(blocking=False):
            raise HTTPException(409, "다른 감정 분석이 진행 중입니다. 잠시 후 다시 시도하세요.")
        try:
            if store.read_annotation(clip_id) is not None:
                raise HTTPException(409, "이미 저장된 구간입니다.")
            wav = store.clip_wav_path(clip_id)
            pre = store.read_prelabels(clip_id)
            if (not isinstance(pre, dict) or not isinstance(pre.get("asr"), dict)
                    or not isinstance(pre["asr"].get("text"), str) or wav.resolve(strict=True) != wav):
                raise ValueError
            row = dict(manual=clip_id, speech=pre["asr"]["text"], wav_hash=auto.digest(wav))
            team_link.classify([row], lambda n: None, _lock_held=True)
            if auto.digest(wav) != row["wav_hash"] or store.read_annotation(clip_id) is not None:
                raise ValueError
            view = team_link.display(row["team"])
            gender_view = team_link.public_gender({"gender": pre.get("gender")})
            try:
                analytics.record_review_event(
                    auto.JOBS / "review_events",
                    clip_id=clip_id,
                    source="manual",
                    batch_id=None,
                    models=view,
                    gender=gender_view,
                )
            except (OSError, ValueError) as exc:
                print(f"manual_event warning ({clip_id}): {type(exc).__name__}", file=sys.stderr)
            if gender_view["probs"] is not None:
                return {**view, "gender_probs": gender_view["probs"]}
            return view
        except HTTPException:
            raise
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, original.store.StoreError):
            raise HTTPException(409, "감정 분석을 완료하지 못했습니다.")
        finally:
            team_link.CLASSIFY_LOCK.release()
    finally:
        auto.active.release()


@app.post("/automation/{batch}/review/{index}")
def review(batch: str, index: int):
    import team_link
    try:
        job = auto.read_job(batch)
        clips = job.get("clips")
        if job.get("status") != "complete" or index < 0 or not isinstance(clips, list):
            raise ValueError("invalid selection")
        clip = clips[index]
        with _review_write:
            if _discard_path(batch, _key(clip)).is_dir():
                raise ValueError("discarded")
            if not original.youtube.get_meta(clip["video_id"]):
                raise ValueError("missing source")
            return team_link.review(
                original, clip, auto.ROOT,
                batch_id=batch, clip_index=index, events_dir=auto.JOBS / "review_events",
            )
    except (OSError, ValueError, TypeError, IndexError, KeyError, original.media.MediaError,
            original.youtube.YouTubeError, original.store.StoreError):
        raise HTTPException(409, "이미 저장됐거나 파일이 일치하지 않습니다. 원본과 저장 상태를 확인하세요.")


app.mount("/", original.app)
