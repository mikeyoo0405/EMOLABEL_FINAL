"""Read one registered source. Use an isolated database and scratch media tree."""
import argparse
from time import perf_counter, sleep
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import tempfile

from emolabel2.intake.hashing import sha256_file
from emolabel2.paths import resolve_inside_project, resolve_manifest_input
from emolabel2.pipeline import run_automatic_pipeline
from emolabel2.storage import initialize_schema, open_database


def choose(root):
    database = resolve_inside_project(root, "data/emolabel2.sqlite3", require_file=True)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as src:
        src.row_factory = sqlite3.Row
        rows = src.execute("""
            SELECT v.* FROM videos v
            WHERE lower(v.local_path) LIKE '%.mp4' AND v.duration_s>=3
              AND NOT EXISTS (SELECT 1 FROM youtube_sources y
                              WHERE y.file_hash=v.file_hash AND y.rights_status='blocked')
            ORDER BY EXISTS (SELECT 1 FROM candidates c JOIN reviews r USING(candidate_id)
                             WHERE c.video_id=v.video_id AND r.review_status='accepted') DESC,
                     EXISTS (SELECT 1 FROM candidates c WHERE c.video_id=v.video_id) DESC,
                     v.duration_s, v.video_id""").fetchall()
    for row in rows:
        try:
            path = resolve_manifest_input(root, row["local_path"])
        except (FileNotFoundError, ValueError):
            continue
        if sha256_file(path) == row["file_hash"]:
            return row, path
    raise RuntimeError("No registered MP4 with a matching source SHA-256")


def verify(root, *, requested_device="auto"):
    row, path = choose(root)
    destination = resolve_inside_project(root, "data/verification")
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp, closing(open_database(":memory:")) as db:
        work = Path(tmp)
        for name in ("inbox", "work", "candidates"):
            (work / "data" / name).mkdir(parents=True)
        local = "data/inbox/sample.mp4"
        shutil.copyfile(path, work / local)
        if sha256_file(work / local) != row["file_hash"]:
            raise RuntimeError("Source changed during verification")
        initialize_schema(db)
        with db:
            db.execute("""INSERT INTO videos(video_id,local_path,file_hash,source_name,rights_status,
                       rights_basis,allowed_use,duration_s,added_at,notes) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                       ("sample", local, row["file_hash"], "verification", row["rights_status"],
                        row["rights_basis"], row["allowed_use"], row["duration_s"], row["added_at"], ""))
        duration = row["duration_s"]
        print(f"RESULT source_duration_s={duration:.3f}", flush=True)
        started = perf_counter()
        try:
            result = run_automatic_pipeline(db, work, video_id="sample", extract_only=True,
                                            device=requested_device, runtime_root=root)
        finally:
            processing = perf_counter() - started
            print(f"RESULT pipeline_elapsed_s={processing:.3f}", flush=True)
            device = "unknown"
            for stage, elapsed, version, success in db.execute(
                    "SELECT stage,elapsed_s,model_version,success FROM stage_events ORDER BY event_id"):
                print(f"RESULT stage={stage} elapsed_s={elapsed:.3f}", version, "ok" if success else "failed")
                if stage == "stt" and success and version.startswith("faster-whisper-"):
                    actual = version.partition(";device=")[2].partition(";")[0]
                    if actual in ("cuda", "cpu"):
                        device = actual
            print(f"RESULT real_video_stt_device={device}", flush=True)
        for ms, kind in db.execute("SELECT time_ms,transition_type FROM scene_transitions ORDER BY time_ms"):
            print(f"RESULT scene_ms={ms} type={kind}")
        for before, after, rejected in db.execute(
                "SELECT pre_candidate_count,post_candidate_count,scene_rejected_count FROM scene_analyses"):
            print(f"RESULT scene_before={before} scene_after={after} scene_rejected={rejected}")
        asr = db.execute("SELECT engine_name,segment_count,word_count FROM stt_analyses").fetchone()
        print("ASR", tuple(asr) if asr else "missing")
        if not asr or asr[0] != "faster-whisper" or not asr[2]:
            raise RuntimeError("No faster-whisper word timestamps")
        for left, right, start, end, reason in db.execute(
                """SELECT original_start_ms,original_end_ms,adjusted_start_ms,adjusted_end_ms,reason
                   FROM scene_candidate_decisions ORDER BY decision_id"""):
            print(f"RESULT interval_ms={left}-{right} adjusted_ms={start}-{end} reason={reason or 'unchanged'}")
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='candidate_quality'").fetchone():
            for cid, status in db.execute("SELECT candidate_id,face_status FROM candidate_quality"):
                print(f"RESULT yunet={status} candidate={cid}")
        else:
            print("RESULT yunet=unavailable")
        for a,b,reason in db.execute("""SELECT c.start_ms,c.end_ms,d.reason
                FROM clip_selection_decisions d JOIN candidates c USING(candidate_id)
                WHERE d.decision_status='selected'"""):
            print(f"RESULT selected_ms={a}-{b} method={reason}")
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='shot_retry_log'").fetchone():
            for lo,hi,reason in db.execute("SELECT start_ms,end_ms,reason FROM shot_retry_log"):
                print(f"RESULT shot_retry_ms={lo}-{hi} reason={reason}")
        if result.get("extraction_errors") or result.get("handoff_errors"):
            print("RESULT partial_failures", result.get("extraction_errors"),result.get("handoff_errors"))
        if not result["files"]:
            for reason,count in db.execute("SELECT reason,count(*) FROM vad_padding_decisions GROUP BY reason"):
                print(f"RESULT padding_reason={reason} count={count}")
            print("RESULT speech_ms", [tuple(r) for r in db.execute(
                "SELECT start_ms,end_ms FROM vad_segments WHERE segment_kind='raw' ORDER BY start_ms LIMIT 40")])
            print("RESULT word_ms", [tuple(r) for r in db.execute(
                "SELECT start_ms,end_ms FROM stt_words ORDER BY start_ms LIMIT 80")])
            print("RESULT mp4_count=0")
            for reason, count in db.execute("SELECT reason,count(*) FROM clip_selection_decisions GROUP BY reason"):
                print(reason, count)
            raise RuntimeError("No verified MP4 after selection and recovery. See interval and rejection logs.")
        if requested_device == "cpu" and device != "cpu":
            raise RuntimeError("CPU-only verification requires a recorded CPU transcription")
        output = destination / result["run_id"]
        for attempt in range(4):
            if output.exists() or output.is_symlink():
                raise FileExistsError("Verification output already exists")
            try:
                (work / "data/team_mp4").rename(output)
                break
            except PermissionError as exc:
                # Transient Windows directory handle, never replace another run.
                if getattr(exc, "winerror", None) != 5 or attempt == 3:
                    raise
                sleep(.1 * (attempt + 1))
        clips = sorted(output.glob("*.mp4"))
        if len(clips) != len(result["files"]) or any(not clip.stat().st_size for clip in clips):
            raise RuntimeError("MP4 publication count or size mismatch")
        for clip in clips:
            print("MP4", clip.name, clip.stat().st_size, "bytes")
        print(f"RESULT processing_s={processing:.3f} rtf={processing/duration:.4f}", flush=True)
        print(f"RESULT mp4_count={len(clips)} folder={output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    verify(Path(__file__).resolve().parents[1], requested_device=parser.parse_args().device)
