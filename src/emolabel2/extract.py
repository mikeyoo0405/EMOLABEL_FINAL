"""CLI entry point for the MP4-only team workflow."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

from emolabel2.batch.pipeline import BatchConfig, run_batch
from emolabel2.paths import project_root_from_file, resolve_inside_project
from emolabel2.storage import initialize_schema, open_database
from emolabel2.stt import faster
from emolabel2.web.local_settings import load_settings
from emolabel2.web.service import run_channel_workflow, run_url_workflow


def main():
    os.environ["EMOLABEL_CLIP_SCREEN"]="1"
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--urls", nargs="+")
    group.add_argument("--channel")
    group.add_argument("--local", nargs="+", help="existing data/inbox/batch/*.mp4 paths")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = project_root_from_file()
    for name in ("ffmpeg", "ffprobe"):
        if not shutil.which(name):
            parser.error(f"{name} missing")
    # Run a real decode of one second of synthetic silence before any download.
    import tempfile
    import wave
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        sample = Path(tmp) / "check.wav"
        with wave.open(str(sample), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(bytes(32000))
        _, device, reason = faster.infer(root, sample, args.device)
        print("faster-whisper turbo", device, reason or "", flush=True)
    if not Path(os.getenv("EMOLABEL_YUNET_MODEL", str(root / "models/face_detection_yunet_2023mar.onnx"))).expanduser().is_file():
        print("YuNet model missing: face presence will be unknown", file=sys.stderr)
    if args.check:
        return 0
    batch_id = "team-" + uuid4().hex[:16]
    payload = dict(batch_id=batch_id, device=args.device, whisper_model="turbo",
                   whisper_model_path=faster.DIRECTORY, skip_emotion=True, ollama_model="")
    result = {}
    with closing(open_database(resolve_inside_project(root, "data/emolabel2.sqlite3"))) as db:
        initialize_schema(db)
        if args.local:
            paths = set()
            for name in args.local:
                path = resolve_inside_project(root, name, require_file=True)
                if path.parent != root / "data/inbox/batch" or path.suffix.lower() != ".mp4":
                    parser.error("expected MP4 in data/inbox/batch")
                paths.add(path.relative_to(root).as_posix())
            # Local reprocessing is limited to inputs already registered in this project.
            from emolabel2.intake.hashing import sha256_file
            for path in paths:
                digest = sha256_file(root / path)
                if not db.execute("SELECT 1 FROM videos WHERE file_hash=?", (digest,)).fetchone():
                    parser.error("unregistered local video")
            batch = run_batch(db, root, batch_id=batch_id, source_paths=paths,
                              config=BatchConfig("", "", "turbo", faster.DIRECTORY,
                                                 args.device, ollama_model="", skip_emotion=True,
                                                 extract_only=True))
        else:
            if args.channel:
                load_settings(root)
                key = os.getenv("YOUTUBE_API_KEY")
                if not key:
                    parser.error("YOUTUBE_API_KEY required for channel discovery")
                result = run_channel_workflow(db, root, dict(payload, channel=args.channel,
                                              target_count=args.count), key, team=True)
            else:
                result = run_url_workflow(db, root, dict(payload, urls=args.urls), team=True)
            batch = result["batch"]
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='clip_screening'").fetchone():
            counts=db.execute("""SELECT s.review,count(*) FROM clip_screening s
                JOIN batch_items b USING(run_id) JOIN clip_selection_decisions d USING(run_id,candidate_id)
                LEFT JOIN reviews r USING(candidate_id)
                WHERE b.batch_id=? AND b.status='completed' AND d.decision_status='selected'
                AND coalesce(r.review_status,'pending') NOT IN ('deferred','rejected')
                GROUP BY s.review""",(batch_id,)).fetchall()
            print('전달용',dict(counts).get(0,0),'검수 필요',dict(counts).get(1,0))
    failures = len(result.get("invalid_inputs", []))
    if failures:
        print("Invalid URLs:", failures, file=sys.stderr)
    if args.channel:
        print("New downloads:", result["downloaded_count"], "/", args.count)
    for item in result.get("downloads", {}).get("items", []):
        if item["status"] == "failed":
            failures += 1
            print(item["youtube_video_id"], "download failed", file=sys.stderr)
    print(batch_id, root / "data/team_mp4", "review:", root / "data/review_mp4")
    for item in batch["items"]:
        print(item["source_path"], item["status"], item["selected_count"], item["error_message"])
    return int(bool(failures or batch["status"] != "completed"))


if __name__ == "__main__":
    raise SystemExit(main())
