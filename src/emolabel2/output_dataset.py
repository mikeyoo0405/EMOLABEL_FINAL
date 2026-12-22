"""Immutable, four-file legacy-layout dataset publication."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from emolabel2.local_files import publish_file
from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file


def probe(path):
    return json.loads(subprocess.run(['ffprobe','-v','error','-show_streams','-show_format',
        '-of','json',str(path)],capture_output=True,text=True,check=True,timeout=60).stdout)


def validate_audio(path, duration):
    info=probe(path)
    audio=[s for s in info['streams'] if s['codec_type']=='audio']
    if len(audio)!=1 or audio[0]['codec_name']!='pcm_s16le' or int(audio[0]['sample_rate'])!=16000 or audio[0]['channels']!=1:
        raise ValueError('audio_format_mismatch')
    actual=float(info['format']['duration'])
    if not math.isfinite(duration) or not math.isfinite(actual) or duration<=0 or actual<=0 or abs(actual-duration)>0.08:
        raise ValueError('audio_video_duration_mismatch')


def write_json(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'existing_json_conflict:{path.name}')
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        temp=Path(work)/'record.json'
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        publish_file(temp,path)


def prelabels(db, candidate):
    cid=candidate['candidate_id']
    asr=db.execute('''SELECT a.* FROM stt_analyses a
        JOIN clip_selection_decisions d ON d.stt_analysis_id=a.stt_analysis_id
        WHERE d.candidate_id=? AND a.video_id=? ORDER BY a.stt_analysis_id DESC LIMIT 1''',
        (cid,candidate['video_id'])).fetchone()
    if not asr:  # Legacy exports without a linked selection.
        asr=db.execute('''SELECT * FROM stt_analyses WHERE video_id=? AND engine_name='openai-whisper'
            ORDER BY stt_analysis_id DESC LIMIT 1''',(candidate['video_id'],)).fetchone()
    segments=[]
    if asr:
        for s in db.execute('''SELECT * FROM stt_segments WHERE stt_analysis_id=?
            AND start_ms < ? AND end_ms > ? ORDER BY sequence_no''',
            (asr['stt_analysis_id'],candidate['end_ms'],candidate['start_ms'])):
            segments.append(dict(start=max(0,s['start_ms']-candidate['start_ms'])/1000,
                end=min(candidate['end_ms']-candidate['start_ms'],s['end_ms']-candidate['start_ms'])/1000,
                text=s['text'],no_speech_prob=s['no_speech_prob']))
    if not asr or not segments:
        raise ValueError('metadata_required: recorded ASR segments unavailable')
    gender=db.execute("SELECT result_json FROM supplemental_results WHERE candidate_id=? AND stage='gender' AND status IN ('completed','uncertain') ORDER BY id DESC LIMIT 1",(cid,)).fetchone()
    if not gender:
        raise ValueError('metadata_required: gender prediction unavailable')
    g=json.loads(gender[0])
    if 'median_f0_hz' not in g:
        raise ValueError('metadata_required: unsupported gender engine record')
    return {'asr':dict(engine=asr['engine_name'],model=asr['model_name'],language=asr['language'],
                       text=' '.join(s['text'].strip() for s in segments if s['text'].strip()),segments=segments),
            'gender':dict(engine=g['engine'],label=g['label'],probs=None,median_f0_hz=g['median_f0_hz']),
            'qc':{name:dict(engine='unavailable',error='not measured for this exported clip') for name in ('face','vad','speaker')}}


def publish(db, root, cid, compatibility_dir):
    started=perf_counter()
    root=Path(root).resolve(strict=True)
    db.execute('''CREATE TABLE IF NOT EXISTS output_publications(
        id INTEGER PRIMARY KEY, candidate_id TEXT NOT NULL, path TEXT,
        status TEXT NOT NULL, error TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
    db.commit()
    if 'elapsed_s' not in {r[1] for r in db.execute('PRAGMA table_info(output_publications)')}:
        db.execute('ALTER TABLE output_publications ADD COLUMN elapsed_s REAL')
        db.commit()
    destination=None
    try:
        row=db.execute('''SELECT c.*,r.gold_emotion FROM candidates c JOIN reviews r USING(candidate_id)
                         WHERE c.candidate_id=? AND r.review_status='accepted' ''',(cid,)).fetchone()
        if row is None: raise ValueError('accepted review required')
        exported=db.execute("SELECT * FROM exports WHERE candidate_id=? AND export_status='completed'",(cid,)).fetchone()
        if exported is None or exported['exported_gold_emotion']!=row['gold_emotion']:
            raise ValueError('completed_export_review_mismatch')
        final_clip=resolve_inside_project(root,exported['destination_path'],must_exist=True,require_file=True)
        if sha256_file(final_clip)!=exported['destination_hash'] or exported['source_hash']!=row['file_hash']:
            raise ValueError('completed_export_hash_mismatch')
        issues=db.execute('SELECT 1 FROM export_issues WHERE candidate_id=? AND resolved_at IS NULL',(cid,)).fetchone()
        if issues: raise ValueError('unresolved export issue')
        old=resolve_inside_project(root,Path(compatibility_dir)/'annotation.json',must_exist=True,require_file=True)
        annotation=json.loads(old.read_text(encoding='utf-8'))
        if annotation['labels']['emotion']!=row['gold_emotion'] or annotation['labels']['transcript']!=row['transcript']:
            raise ValueError('annotation_review_mismatch')
        source=resolve_inside_project(root,Path(compatibility_dir)/'clip.mp4',must_exist=True,require_file=True)
        if sha256_file(source)!=row['file_hash']: raise ValueError('clip_hash_mismatch')
        p=prelabels(db,row)
        youtube=db.execute('''SELECT y.youtube_video_id FROM youtube_sources y JOIN videos v ON y.file_hash=v.file_hash WHERE v.video_id=?''',(row['video_id'],)).fetchone()
        vid=youtube[0] if youtube else annotation['source']['video_id']
        clip_id=f"{vid}_{row['start_ms']:07d}_{row['end_ms']:07d}"
        annotation.pop('emolabel2',None)
        annotation['clip_id']=clip_id
        annotation['source']['video_id']=vid
        annotation['media']['audio_file']='audio_16k.wav'
        annotation['prelabels']={k:p[k] for k in ('asr','gender')}
        annotation['qc']=p['qc']
        info=probe(source)
        video=next(s for s in info['streams'] if s['codec_type']=='video')
        audio=next((s for s in info['streams'] if s['codec_type']=='audio'),None)
        if audio is None: raise ValueError('clip_has_no_audio')
        duration=float(video.get('duration',info['format']['duration']))
        expected_duration=float(annotation['segment']['duration_s'])
        if not math.isfinite(duration) or not math.isfinite(expected_duration) or duration<=0 or expected_duration<=0 or abs(duration-expected_duration)>0.08: raise ValueError('clip_segment_duration_mismatch')
        output=resolve_inside_project(root,'output')
        output.mkdir(exist_ok=True)
        destination=resolve_inside_project(root,output/clip_id)
        destination.mkdir(exist_ok=True)
        clip=resolve_inside_project(root,destination/'clip.mp4')
        if clip.exists():
            if sha256_file(clip)!=row['file_hash']: raise ValueError('existing_clip_conflict')
        else: publish_file(source,clip)
        # Check immutable JSON conflicts before adding any missing companion file.
        for name,value in [('annotation.json',annotation),('prelabels.json',p)]:
            path=resolve_inside_project(root,destination/name)
            if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=value:
                raise ValueError('existing_json_conflict:'+name)
        wav=resolve_inside_project(root,destination/'audio_16k.wav')
        if not wav.exists():
            work_root=resolve_inside_project(root,'data/work')
            work_root.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work_root) as work:
                temp=Path(work)/'audio_16k.wav'
                subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(clip),'-map','0:a:0',
                    '-t',str(duration),'-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(temp)],
                    capture_output=True,check=True,timeout=120)
                validate_audio(temp,duration)
                publish_file(temp,wav)
        validate_audio(wav,duration)
        write_json(destination/'prelabels.json',p)
        # Preserve historical JSON and clip bytes; only add missing companions.
        directories=[Path(compatibility_dir)]
        for directory in directories:
            directory=resolve_inside_project(root,directory,must_exist=True)
            historical_clip=resolve_inside_project(root,directory/'clip.mp4',must_exist=True,require_file=True)
            if sha256_file(historical_clip)!=row['file_hash']: raise ValueError('historical_clip_conflict')
            companion=resolve_inside_project(root,directory/'audio_16k.wav')
            if companion.exists():
                if sha256_file(companion)!=sha256_file(wav): raise ValueError('historical_audio_conflict')
            else: publish_file(wav,companion)
            write_json(directory/'prelabels.json',p)
        write_json(destination/'annotation.json',annotation)  # completion marker written last
        status,error='completed',''
    except Exception as exc:
        status,error='needs_attention',f'{type(exc).__name__}: {exc}'
    with db:
        db.execute('INSERT INTO output_publications(candidate_id,path,status,error,elapsed_s) VALUES(?,?,?,?,?)',
                   (cid,str(destination) if destination else None,status,error,perf_counter()-started))
    return dict(candidate_id=cid,path=str(destination) if destination else None,status=status,error=error)


def main():
    from emolabel2.storage import open_database,initialize_schema
    from emolabel2.compatibility import export_legacy_compatible
    parser=argparse.ArgumentParser()
    parser.add_argument('--database',default='data/emolabel2.sqlite3')
    args=parser.parse_args()
    root=Path.cwd().resolve()
    db=open_database(resolve_inside_project(root,args.database,must_exist=True))
    initialize_schema(db)
    results=[]
    for row in db.execute("SELECT candidate_id FROM reviews WHERE review_status='accepted'").fetchall():
        try: results.append(publish(db,root,row[0],export_legacy_compatible(db,root,row[0])))
        except Exception as exc: results.append(dict(candidate_id=row[0],status='needs_attention',error=str(exc)))
    print(json.dumps(results,ensure_ascii=False,indent=2))
    db.close()


if __name__=='__main__': main()
