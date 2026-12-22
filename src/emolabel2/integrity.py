"""Read-only dataset audit. Does not migrate, repair, relabel or export anything."""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3

from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file
from emolabel2.output_dataset import probe, validate_audio


def audit(root, database='data/emolabel2.sqlite3'):
    path=resolve_inside_project(root,database,require_file=True)
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=5)
    db.row_factory=sqlite3.Row
    issues=[];counts={'exports':0,'output_folders':0}
    try:
        check=[r[0] for r in db.execute('PRAGMA quick_check')]
        if check!=['ok']:issues.append({'type':'sqlite_quick_check','details':check})
        if db.execute('PRAGMA foreign_key_check').fetchone():issues.append({'type':'foreign_key_violation'})
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        exports=[dict(r) for r in db.execute("SELECT candidate_id,destination_path,destination_hash FROM exports WHERE export_status='completed'")] if 'exports' in tables else []
        outputs=[r[0] for r in db.execute("SELECT DISTINCT path FROM output_publications WHERE status='completed' AND path IS NOT NULL")] if 'output_publications' in tables else []
    finally:
        db.close()  # Do not hold a SQLite read transaction while hashing/probing.
    for row in exports:
        try:
            clip=resolve_inside_project(root,row['destination_path'],require_file=True)
            if sha256_file(clip)!=row['destination_hash']:raise ValueError('export_hash_mismatch')
            counts['exports']+=1
        except Exception as exc:
            issues.append(dict(type='export_integrity',candidate_id=row['candidate_id'],error=type(exc).__name__))
    for name in outputs:
        try:
            folder=resolve_inside_project(root,name,must_exist=True)
            paths={n:resolve_inside_project(root,folder/n,require_file=True) for n in ('annotation.json','prelabels.json','clip.mp4','audio_16k.wav')}
            ann=json.loads(paths['annotation.json'].read_text(encoding='utf-8'))
            pre=json.loads(paths['prelabels.json'].read_text(encoding='utf-8'))
            required={'schema_version','tool','clip_id','source','segment','media','prelabels','qc','labels','annotator','timestamps'}
            if set(ann)!=required or ann['schema_version']!=1:raise ValueError('annotation_shape')
            if ann['clip_id']!=folder.name or not re.fullmatch(r'[A-Za-z0-9_-]{6,}_\d{7,}_\d{7,}',folder.name):raise ValueError('clip_id')
            labels=ann['labels']
            if set(labels)!={'emotion','gender','transcript','actor','notes','valence','arousal'}:raise ValueError('label_fields')
            if labels['emotion'] not in ('neutral','angry','sad','happy') or labels['gender'] not in ('male','female','unknown'):raise ValueError('label_values')
            if not all(isinstance(labels[k],str) for k in ('transcript','actor','notes')):raise ValueError('label_types')
            if not all(type(labels[k]) is int and 1<=labels[k]<=7 for k in ('valence','arousal')):raise ValueError('label_scale')
            if set(pre)!={'asr','gender','qc'} or ann['prelabels']!={k:pre[k] for k in ('asr','gender')}:raise ValueError('prelabels_shape')
            if ann['media']['clip_file']!='clip.mp4' or ann['media']['audio_file']!='audio_16k.wav':raise ValueError('media_names')
            info=probe(paths['clip.mp4'])
            duration=float(next(s for s in info['streams'] if s['codec_type']=='video').get('duration',info['format']['duration']))
            validate_audio(paths['audio_16k.wav'],duration)
            segment=ann['segment']
            expected=float(segment['duration_s'])
            start,end=float(segment['start_s']),float(segment['end_s'])
            if not all(math.isfinite(x) for x in (expected,start,end)) or start<0 or not 3<=expected<=12 or abs(end-start-expected)>.001 or abs(duration-expected)>.08:raise ValueError('segment_duration')
            _,a,b=folder.name.rsplit('_',2)
            if abs(start-int(a)/1000)>.001 or abs(end-int(b)/1000)>.001:raise ValueError('folder_segment_mismatch')
            counts['output_folders']+=1
        except Exception as exc:
            issues.append(dict(type='output_integrity',path=name,error=type(exc).__name__,reason=str(exc) if isinstance(exc,ValueError) else None))
    return dict(status='ok' if not issues else 'needs_attention',checked=counts,issues=issues,
                limitation='Read-only snapshot; historical outputs need not represent current approval. Original loader not executed.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,default=Path.cwd())
    args=parser.parse_args()
    result=audit(args.project_root.resolve(strict=True))
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0 if result['status']=='ok' else 1


if __name__=='__main__':raise SystemExit(main())
