"""Local-only smoke test of the original APIs on a generated source, never real data."""
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

import uvicorn
import bridge
import automation as auto
from app import config, media


def run(root):
    config.DOWNLOADS_DIR = root / "integrated/data/downloads"
    config.OUTPUT_DIR = root / "integrated/data/output"
    config.DOWNLOADS_DIR.mkdir(parents=True)
    config.OUTPUT_DIR.mkdir()
    auto.ROOT = root
    auto.JOBS = config.DOWNLOADS_DIR.parent / "automation"
    auto.JOBS.mkdir()
    # StaticFiles captured its download path when the original app was mounted.
    for route in bridge.original.app.routes:
        if getattr(route, "path", None) == "/media":
            route.app.all_directories = [str(config.DOWNLOADS_DIR)]
    source = root / "data/inbox/test.mp4"
    source.parent.mkdir(parents=True)
    subprocess.run([config.FFMPEG,"-v","error","-f","lavfi","-i","color=s=160x120:r=25",
                    "-f","lavfi","-i","sine=frequency=160:sample_rate=16000","-t","6",
                    "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",str(source)],check=True,timeout=60)
    clip = root/"data/team_mp4/abcdefghijk_000001000_000005000.mp4"
    media.cut_clip(source, clip, 1, 4)
    batch = "integrated-" + "a"*24
    row = dict(video_id="abcdefghijk", title="synthetic", channel=None, url="https://youtu.be/abcdefghijk",
               downloaded_at=None, local_path="data/inbox/test.mp4", start_ms=1000,end_ms=5000,
               file_hash=auto.digest(source),clip_hash=auto.digest(clip))
    auto.write_job(batch,dict(status="complete",clips=[row]))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        server = uvicorn.Server(uvicorn.Config(bridge.app,log_level="warning"))
        thread = threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        base = "http://127.0.0.1:" + str(sock.getsockname()[1])
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def call(path, data=None):
            req = urllib.request.Request(base+path, None if data is None else json.dumps(data).encode(),
                                         {"Content-Type":"application/json"})
            with client.open(req,timeout=600) as res:
                return json.load(res)
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.1)
            assert server.started
            with client.open(base+"/static/app.js", timeout=10) as res:
                assert b"openCandidate" in res.read()
            assert call("/automation/"+batch)["clips"][0]["saved"] is False
            meta = call("/api/videos",dict(url=f"emolabel-local:{batch}:0"))
            assert meta["video_id"]=="abcdefghijk"
            assert call("/api/videos/abcdefghijk/peaks")["peaks"]
            cut=call("/api/videos/abcdefghijk/extract",dict(start_s=1,end_s=5))
            key="/api/clips/"+cut["clip_id"]
            pre=call(key+"/prelabel",{})
            print("Original ASR / gender:",pre["asr"]["engine"],pre["gender"]["engine"])
            assert pre["asr"]["language"]=="ko" and pre["gender"]["label"] in config.GENDER_OPTIONS
            ann=call(key+"/annotation",dict(transcript="합성",emotion="sad",gender="unknown",
                     valence=4,arousal=4,actor="",notes="",annotator_id="smoke"))
            assert ann["labels"]["emotion"]=="sad" and ann["segment"]["start_s"]==1
            assert call("/automation/"+batch)["clips"][0]["saved"]
            assert {p.name for p in (config.OUTPUT_DIR/cut["clip_id"]).iterdir()} == {
                    "annotation.json","audio_16k.wav","clip.mp4","prelabels.json"}
            print("Integrated localhost smoke: PASS (synthetic media)")
        finally:
            server.should_exit=True
            thread.join(timeout=10)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=auto.HERE/"data") as tmp:
        run(Path(tmp))
