"""Selective offline candidate repair. Never edits human labels or exports."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from emolabel2.paths import resolve_inside_project
from emolabel2.storage import open_database, initialize_schema, insert_prediction
from emolabel2.domain import PredictionRecord
from emolabel2.stt.whisper_local import transcribe_with_whisper, WhisperConfig
from emolabel2.emotion.ollama import classify_with_ollama, PROMPT_VERSION


def ensure_tables(db):
    db.execute('''CREATE TABLE IF NOT EXISTS supplemental_results (
        id INTEGER PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
        stage TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT NOT NULL,
        error_type TEXT NOT NULL, elapsed_s REAL NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    db.commit()


def gender_f0(source):
    import numpy as np
    import librosa
    audio = subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vn','-ac','1',
                            '-ar','16000','-f','f32le','pipe:1'],
                           capture_output=True, check=True, timeout=120).stdout
    y = np.frombuffer(audio, dtype='<f4')
    f0, voiced, _ = librosa.pyin(y, sr=16000, fmin=65, fmax=400, frame_length=1024)
    values = f0[voiced & np.isfinite(f0)]
    median = float(np.median(values)) if len(values) >= 10 else None
    label = 'unknown' if median is None else 'male' if median < 155 else 'female' if median > 175 else 'unknown'
    return {'label': label, 'engine': 'librosa.pyin-f0-heuristic', 'median_f0_hz': median}


def protected(db, cid):
    return bool(db.execute('SELECT 1 FROM candidate_transcript_edits WHERE candidate_id=? LIMIT 1', (cid,)).fetchone()
                or db.execute("SELECT 1 FROM reviews WHERE candidate_id=? AND review_status!='pending'", (cid,)).fetchone())


def repair(db, root, candidate_ids=None, stages=('asr','gender','emotion'), progress=None,
           transcriber=transcribe_with_whisper, gender_predictor=gender_f0, classifier=classify_with_ollama):
    ensure_tables(db)
    ids = candidate_ids if candidate_ids is not None else [r[0] for r in db.execute('SELECT candidate_id FROM candidates')]
    report = []
    for cid in ids:
        for stage in stages:
            if stage not in ('asr','gender','emotion'):
                raise ValueError('invalid supplement stage')
            row = db.execute('SELECT * FROM candidates WHERE candidate_id=?',(cid,)).fetchone()
            if row is None:
                continue
            last = db.execute('SELECT status FROM supplemental_results WHERE candidate_id=? AND stage=? ORDER BY id DESC LIMIT 1',(cid,stage)).fetchone()
            if last and last[0] in ('completed','uncertain','silence'):
                continue
            if stage == 'asr' and (row['transcript'].strip() or protected(db,cid)):
                continue
            if stage == 'emotion' and db.execute('SELECT 1 FROM predictions WHERE candidate_id=? AND emotion IS NOT NULL',(cid,)).fetchone():
                continue
            started = time.perf_counter()
            result, status, error = {}, 'completed', ''
            try:
                source = resolve_inside_project(root,row['clip_path'],must_exist=True,require_file=True)
                if stage == 'asr':
                    from emolabel2.stt.whisper_local import SttResult, SttSegment
                    from emolabel2.stt.whisper_local import configured
                    config = configured(root, WhisperConfig())
                    engine = "faster-whisper" if config.model_name == "turbo" else "openai-whisper"
                    cached = db.execute('''SELECT s.* FROM stt_segments s
                        WHERE s.stt_analysis_id=(SELECT stt_analysis_id FROM stt_analyses
                          WHERE video_id=? AND engine_name=? AND model_name=? ORDER BY stt_analysis_id DESC LIMIT 1)
                        AND s.start_ms < ? AND s.end_ms > ? AND s.uncertain=0
                        ORDER BY s.sequence_no''', (row['video_id'],engine,config.model_name,row['end_ms'],row['start_ms'])).fetchall()
                    output = SttResult(tuple(SttSegment(s['start_ms'],s['end_ms'],s['text']) for s in cached)) if cached else transcriber(source,root,config)
                    text = ' '.join(s.text.strip() for s in output.segments if not s.uncertain).strip()
                    result = {'text':text,'engine':engine+'-'+config.model_name, 'segments':[vars(s) | {'words':[vars(w) for w in s.words]} for s in output.segments]}
                    status = 'completed' if text else 'uncertain' if output.segments else 'silence'
                    with db:
                        if not protected(db,cid):
                            db.execute("UPDATE candidates SET transcript=? WHERE candidate_id=? AND trim(transcript)=''",(text,cid))
                elif stage == 'gender':
                    if not row['transcript'].strip():
                        status,result = 'waiting_asr', {'label':'unknown','reason':'missing_transcript'}
                    else:
                        result = gender_predictor(source)
                        status = 'uncertain' if result['label']=='unknown' else 'completed'
                else:
                    if not row['transcript'].strip():
                        status,result = 'waiting_asr', {'reason':'missing_transcript'}
                    else:
                        for attempt in range(2):
                            try:
                                emotion, model = classifier(row['transcript'],'qwen2.5:1.5b')
                                break
                            except Exception:
                                if attempt: raise
                        result = {'emotion':emotion.value if emotion else None,'model':model}
                        status = 'completed' if emotion else 'uncertain'
                        insert_prediction(db,PredictionRecord(cid,emotion,model,PROMPT_VERSION,time.perf_counter()-started,True))
            except Exception as exc:
                status,error = 'failed', type(exc).__name__
            with db:
                db.execute('INSERT INTO supplemental_results(candidate_id,stage,status,result_json,error_type,elapsed_s) VALUES(?,?,?,?,?,?)',
                           (cid,stage,status,json.dumps(result,ensure_ascii=False,allow_nan=False),error,time.perf_counter()-started))
            report.append({'candidate_id':cid,'stage':stage,'status':status,'error_type':error})
            if progress: progress(report[-1])
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--database',default='data/emolabel2.sqlite3')
    parser.add_argument('--stage',choices=['all','asr','gender','emotion'],default='all')
    args=parser.parse_args()
    root=Path.cwd().resolve()
    db=open_database(resolve_inside_project(root,args.database,must_exist=True))
    initialize_schema(db)
    try:
        print(json.dumps(repair(db,root,stages=('asr','gender','emotion') if args.stage=='all' else (args.stage,)),ensure_ascii=False,indent=2))
    finally: db.close()


if __name__=='__main__': main()
