"""Advisory quality metadata. Never changes reviews, labels, media or exports."""
import argparse
import atexit
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file

VERSION = 'quality-rules-v2'


def review_risks(*, transcript, speech_ratio, cuts_speech, overlap, face, title='', stt_uncertain=False):
    """Advisory evidence only. No music detector, speaker identification or deletion."""
    reasons=[]
    if cuts_speech: reasons.append('speech_boundary_cut')
    if overlap >= .6: reasons.append('high_overlap')
    chars=sum(c.isalnum() for c in transcript)
    if chars < 3: reasons.append('sparse_transcript')
    if speech_ratio is not None and speech_ratio < .25: reasons.append('low_speech_ratio')
    if speech_ratio is not None and speech_ratio > .5 and chars == 0:
        reasons.append('vad_stt_disagreement')
    if stt_uncertain: reasons.append('stt_uncertain')
    if face.get('status')=='none': reasons.append('no_face_detected')
    if face.get('status') in ('failed','unavailable'): reasons.append('face_unverified')
    if face.get('multiple_frames',0)>=2: reasons.append('multiple_faces_not_speakers')
    if any(term in title.casefold() for term in ('예고','티저','홍보','trailer','teaser','preview')):
        reasons.append('promotional_title_hint')
    low=any(r in reasons for r in ('speech_boundary_cut','sparse_transcript','low_speech_ratio','no_face_detected'))
    return {'status':'low_quality' if low else 'review_needed' if reasons else 'assessed',
            'reasons':reasons,'automatic_rejection':False,'overlapping_speakers':'not_measured',
            'music_or_effects':'not_measured'}


def setup(db):
    db.executescript('''
      CREATE TABLE IF NOT EXISTS candidate_quality(
        candidate_id TEXT PRIMARY KEY REFERENCES candidates(candidate_id),
        fingerprint TEXT NOT NULL, score REAL NOT NULL, face_status TEXT NOT NULL,
        evidence_json TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
      CREATE TABLE IF NOT EXISTS face_quality_cache(
        cache_key TEXT PRIMARY KEY, result_json TEXT NOT NULL, elapsed_s REAL NOT NULL);
    ''')


def intersect(a, b):
    return max(0, min(a[1], b[1])-max(a[0], b[0]))


def speech_coverage(interval, speech):
    clipped = sorted((max(interval[0], s), min(interval[1], e)) for s,e in speech if intersect(interval, (s,e)))
    merged = []
    for s,e in clipped:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s,e))
    return sum(e-s for s,e in merged)


def same_utterance(a, b, speech):
    """No speaker claim; only reuse near-identical, fully covered VAD evidence."""
    if a == b:
        return True
    overlap = intersect(a,b)
    union = max(a[1],b[1])-min(a[0],b[0])
    if union <= 0 or overlap/union < .85:
        return False
    sa = [(s,e) for s,e in speech if intersect(a,(s,e))]
    sb = [(s,e) for s,e in speech if intersect(b,(s,e))]
    return bool(sa) and sa == sb and all(
        a[0] <= s and e <= a[1] and b[0] <= s and e <= b[1] for s,e in sa)


def face_summary(counts):
    if len(counts) < 3:
        return {'status':'unavailable','counts':counts,'reason':'insufficient_frames'}
    ratio = sum(n>0 for n in counts)/len(counts)
    status = 'stable' if ratio >= .75 else 'none' if ratio == 0 else 'intermittent'
    return {'status':status,'counts':counts,'face_ratio':ratio,
            'multiple_frames':sum(n>1 for n in counts),'speaker_verified':False}


_face_proc = None
_face_guard = threading.RLock()


@atexit.register
def stop_face_worker():
    global _face_proc
    with _face_guard:
        proc, _face_proc = _face_proc, None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass


def face_worker(clip, model, *, _detector_cache=None):
    import cv2
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(clip))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError('frame_count_unavailable')
        model_path = Path(model)
        model_str = str(model_path)
        st = model_path.stat()
        cache_key = (model_str, st.st_size, st.st_mtime_ns)
        detector = _detector_cache.get(cache_key) if _detector_cache is not None else None
        if detector is None:
            detector = cv2.FaceDetectorYN_create(model_str, '', (320,320), .7)
            if _detector_cache is not None:
                _detector_cache.clear()
                _detector_cache[cache_key] = detector
        counts = []
        for index in sorted({round(i*(total-1)/7) for i in range(8)}):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, frame = cap.read()
            if not ok:
                continue
            h,w = frame.shape[:2]
            scale = min(1,640/max(h,w))
            if scale < 1:
                frame = cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
            detector.setInputSize((frame.shape[1],frame.shape[0]))
            _, faces = detector.detect(frame)
            counts.append(0 if faces is None else len(faces))
        return {**face_summary(counts), 'opencv_version':cv2.__version__, 'engine':'opencv-yunet'}
    finally:
        cap.release()


def _serve_face_worker():
    cache = {}
    for line in sys.stdin:
        try:
            req = json.loads(line)
            reply = {'ok': True, 'result': face_worker(Path(req['clip']), Path(req['model']), _detector_cache=cache)}
        except Exception as exc:
            reply = {'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)[:200]}
        print('FACE_RESULT ' + json.dumps(reply, allow_nan=False), flush=True)


class _FaceClipError(RuntimeError):
    pass


def detect_faces(clip, model):
    global _face_proc
    with _face_guard:
        if _face_proc is None or _face_proc.poll() is not None:
            stop_face_worker()
            _face_proc = subprocess.Popen(
                [sys.executable, '-B', '-m', 'emolabel2.quality', '--face-serve'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8',
            )
        proc = _face_proc
        timer = threading.Timer(30, proc.kill)
        timer.daemon = True
        timer.start()
        try:
            proc.stdin.write(json.dumps({'clip': str(clip), 'model': str(model)}) + '\n')
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith('FACE_RESULT '):
                    payload = json.loads(line[12:])
                    if payload.get('ok'):
                        return payload['result']
                    raise _FaceClipError(payload.get('error', 'face_worker_failed'))
            stop_face_worker()
            raise RuntimeError('face_worker_exited')
        except _FaceClipError:
            raise
        except BaseException:
            stop_face_worker()
            raise
        finally:
            timer.cancel()


def assess_video(db, root, video_id, *, detector=detect_faces, retry_failed=False):
    setup(db)
    root = Path(root)
    model = Path(os.environ.get('EMOLABEL_YUNET_MODEL', str(root/'models/face_detection_yunet_2023mar.onnx'))).expanduser()
    model_hash = sha256_file(model) if model.is_file() else 'missing'
    speech = [(r[0],r[1]) for r in db.execute("""SELECT start_ms,end_ms FROM vad_segments WHERE segment_kind='raw'
        AND analysis_id=(SELECT analysis_id FROM vad_analyses WHERE video_id=? ORDER BY analysis_id DESC LIMIT 1)
        ORDER BY start_ms""",(video_id,))]
    rows = [dict(r) for r in db.execute('SELECT * FROM candidates WHERE video_id=? ORDER BY start_ms,candidate_id',(video_id,))]
    transitions = [r[0] for r in db.execute('''SELECT time_ms FROM scene_transitions WHERE scene_analysis_id=(
        SELECT scene_analysis_id FROM scene_analyses WHERE video_id=? ORDER BY scene_analysis_id DESC LIMIT 1)''',(video_id,))]
    intervals = [(r['candidate_id'],r['start_ms'],r['end_ms']) for r in rows]
    vad_measured=db.execute('SELECT 1 FROM vad_analyses WHERE video_id=? LIMIT 1',(video_id,)).fetchone() is not None
    title_row=db.execute('SELECT y.title FROM youtube_sources y JOIN videos v ON v.file_hash=y.file_hash WHERE v.video_id=? LIMIT 1',(video_id,)).fetchone()
    title=(title_row[0] or '') if title_row else ''
    for row in rows:
        cid = row['candidate_id']; interval = (row['start_ms'],row['end_ms'])
        selection = db.execute('SELECT sentence_complete,reason FROM clip_selection_decisions WHERE candidate_id=? ORDER BY rowid DESC LIMIT 1',(cid,)).fetchone()
        complete = selection[0] if selection else None
        cuts_speech = any(s < interval[0] < e or s < interval[1] < e for s,e in speech)
        if cuts_speech:
            complete = 0
        key = hashlib.sha256(json.dumps([VERSION,row['file_hash'],interval,row['transcript'],model_hash,speech,transitions,intervals,complete,selection[1] if selection else None,vad_measured,title],ensure_ascii=False).encode()).hexdigest()
        old = db.execute('SELECT fingerprint,face_status FROM candidate_quality WHERE candidate_id=?',(cid,)).fetchone()
        if old and old[0] == key and not (retry_failed and old[1]=='failed'):
            continue
        face_key = f"yunet8-640-v1:{row['file_hash']}:{model_hash}"
        cached = db.execute('SELECT result_json FROM face_quality_cache WHERE cache_key=?',(face_key,)).fetchone()
        if cached and retry_failed and json.loads(cached[0]).get('status')=='failed':
            cached=None
        face = {'status':'unavailable','reason':'model_missing','speaker_verified':False}
        started = time.perf_counter()
        if cached:
            face = json.loads(cached[0])
        elif model_hash != 'missing':
            try:
                clip = resolve_inside_project(root,row['clip_path'],must_exist=True,require_file=True)
                if sha256_file(clip) != row['file_hash']:
                    raise ValueError('clip_hash_mismatch')
                face = detector(clip,model)
            except Exception as exc:
                face = {'status':'failed','reason':type(exc).__name__,'speaker_verified':False}
            with db:
                db.execute('INSERT INTO face_quality_cache VALUES(?,?,?) ON CONFLICT(cache_key) DO UPDATE SET result_json=excluded.result_json,elapsed_s=excluded.elapsed_s',(face_key,json.dumps(face),time.perf_counter()-started))
        face['engine'] = 'opencv-yunet'
        face['model_sha256'] = None if model_hash == 'missing' else model_hash
        duration = interval[1]-interval[0]
        voiced = speech_coverage(interval,speech) if vad_measured else None
        ratio = voiced/duration if voiced is not None and duration > 0 else None
        duplicate_ids = [other for other,s,e in intervals if other!=cid and same_utterance(interval,(s,e),speech)]
        overlap = max((intersect(interval,(s,e))/duration for other,s,e in intervals if other!=cid and duration>0),default=0)
        cuts = sum(interval[0]<t<interval[1] for t in transitions)
        score = 30 + (20 if complete==1 else -10 if complete==0 else 0)
        score += (20*ratio if ratio is not None else 0) + (10 if row['transcript'].strip() else 0)
        score += 15 if face['status']=='stable' else -10 if face['status']=='none' else 0
        score -= min(20,10*cuts) + (20 if duplicate_ids else 0)
        risks=review_risks(transcript=row['transcript'],speech_ratio=ratio,cuts_speech=cuts_speech,
                           overlap=overlap,face=face,title=title,
                           stt_uncertain=bool(selection and selection[1]=='stt_uncertain'))
        score-=min(25,5*sum(r in risks['reasons'] for r in ('sparse_transcript','low_speech_ratio','stt_uncertain','promotional_title_hint','vad_stt_disagreement')))
        evidence = dict(rule_version=VERSION,relative_score_not_probability=True,sentence_complete=complete,
            speech_ms=voiced,non_speech_ratio=1-ratio if ratio is not None else None,
            audio_noise_quality='not_measured',max_overlap_ratio=overlap,duplicate_candidates=duplicate_ids,
            scene_transitions=cuts,transcript_available=bool(row['transcript'].strip()),face=face,
            speaker_verified=False,length_valid=3000<=duration<=12000)
        evidence['vad_boundary_cuts_speech'] = cuts_speech
        evidence['stt_selection_reason'] = selection[1] if selection else 'not_measured'
        evidence['review_risks']=risks
        with db:
            db.execute('''INSERT INTO candidate_quality(candidate_id,fingerprint,score,face_status,evidence_json)
                VALUES(?,?,?,?,?) ON CONFLICT(candidate_id) DO UPDATE SET fingerprint=excluded.fingerprint,
                score=excluded.score,face_status=excluded.face_status,evidence_json=excluded.evidence_json,updated_at=CURRENT_TIMESTAMP''',
                (cid,key,max(0,min(100,score)),face['status'],json.dumps(evidence,ensure_ascii=False,allow_nan=False)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--face-worker');parser.add_argument('--model')
    parser.add_argument('--face-serve',action='store_true')
    parser.add_argument('--video-id');parser.add_argument('--database',default='data/emolabel2.sqlite3')
    args=parser.parse_args()
    if args.face_serve:
        _serve_face_worker()
        return
    if args.face_worker:
        print(json.dumps(face_worker(Path(args.face_worker),Path(args.model))))
        return
    from emolabel2.storage import open_database, initialize_schema
    root=Path.cwd().resolve()
    db=open_database(resolve_inside_project(root,args.database,must_exist=True))
    try:
        initialize_schema(db)
        ids=[args.video_id] if args.video_id else [r[0] for r in db.execute('SELECT DISTINCT video_id FROM candidates')]
        for vid in ids:
            assess_video(db,root,vid)
        print('품질 메타데이터 보충 완료. 라벨과 영상은 변경하지 않았습니다.')
    finally:
        db.close()


if __name__=='__main__': main()
