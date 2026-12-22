"""Explicit job recovery; never starts work during server initialization."""
import json
from pathlib import Path
from emolabel2.paths import resolve_inside_project
from emolabel2.intake.hashing import sha256_file


def setup(db):
    db.executescript('''CREATE TABLE IF NOT EXISTS collection_inputs(
        batch_id TEXT NOT NULL, youtube_video_id TEXT NOT NULL, path TEXT NOT NULL,
        file_hash TEXT NOT NULL, PRIMARY KEY(batch_id,youtube_video_id));
        CREATE TABLE IF NOT EXISTS collection_runtime(
        batch_id TEXT PRIMARY KEY, phase TEXT NOT NULL, updated_at TEXT NOT NULL,
        traceback TEXT NOT NULL DEFAULT '');''')


def record_input(db,batch,item):
    if item.get('status')!='completed':return
    with db:
        db.execute('INSERT OR IGNORE INTO collection_inputs VALUES(?,?,?,?)',
                   (batch,item['youtube_video_id'],item['output_path'],item['file_hash']))


def resume_payload(db,root,batch):
    setup(db)
    job=db.execute('SELECT * FROM web_collection_jobs WHERE batch_id=?',(batch,)).fetchone()
    if not job:raise ValueError('작업을 찾을 수 없습니다')
    if job['kind']!='channel':raise ValueError('현재 재개 기능은 채널 수집 작업에 적용됩니다')
    records=[dict(r) for r in db.execute('SELECT * FROM collection_inputs WHERE batch_id=?',(batch,))]
    old_batch=db.execute('SELECT config_json FROM batch_jobs WHERE batch_id=?',(batch,)).fetchone()
    if not records:
        # Legacy downloads have no batch FK. Reject attribution when another collection overlapped.
        other=db.execute('''SELECT 1 FROM web_collection_jobs WHERE batch_id!=? AND
             (created_at>=? OR (created_at<? AND (updated_at>=? OR status IN ('queued','running')))) LIMIT 1''',
             (batch,job['created_at'],job['created_at'],job['created_at'])).fetchone()
        if other:raise ValueError('과거 다운로드의 작업 소속이 불명확합니다. 자동 재개 대신 작업 기록 확인이 필요합니다')
        records=[dict(r) for r in db.execute('''SELECT youtube_video_id,output_path path,file_hash
             FROM youtube_download_attempts WHERE status='completed' AND started_at>=?
             GROUP BY youtube_video_id,output_path,file_hash''',(job['created_at'],))]
    if len(records)>(job['target_count'] or 0):raise ValueError('복구 다운로드 수가 목표보다 많습니다. 작업 소속 확인이 필요합니다')
    paths=[]
    for item in records:
        source=resolve_inside_project(root,item['path'],must_exist=True,require_file=True)
        if sha256_file(source)!=item['file_hash']:raise ValueError('복구 파일 SHA-256 불일치')
        paths.append(item['path'])
    payload=dict(channel=job['source_reference'],batch_id=batch,target_count=job['target_count'],
                 resume_paths=paths,resume_count=len(paths))
    if old_batch:
        payload.update(json.loads(old_batch[0]))
        payload['_resume_config']=json.loads(old_batch[0])
    with db:
        for item in records:
            db.execute('INSERT OR IGNORE INTO collection_inputs VALUES(?,?,?,?)',
                       (batch,item['youtube_video_id'],item['path'],item['file_hash']))
    return payload


def main():
    import argparse
    import sqlite3
    from urllib.request import Request,urlopen
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch-id',required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.resume:
        request=Request('http://127.0.0.1:8765/api/jobs/resume',data=json.dumps({'batch_id':args.batch_id}).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=30) as response:print(response.read().decode())
        return
    path=resolve_inside_project(Path.cwd(),'data/emolabel2.sqlite3',must_exist=True)
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=2)
    db.row_factory=sqlite3.Row
    try:
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result={}
        for table in ('web_collection_jobs','batch_items','collection_runtime','collection_inputs','batch_failure_events'):
            if table in tables:
                result[table]=[dict(r) for r in db.execute(f'SELECT * FROM {table} WHERE batch_id=?',(args.batch_id,))]
        result['downloads_since_start']=[dict(r) for r in db.execute('''SELECT status,count(*) count,max(completed_at) last_completion
            FROM youtube_download_attempts WHERE started_at >= (SELECT created_at FROM web_collection_jobs WHERE batch_id=?)
            GROUP BY status''',(args.batch_id,))]
        result['note']='Legacy download rows are time-scoped evidence, not proven batch attribution.'
        print(json.dumps(result,ensure_ascii=False,indent=2))
    finally:db.close()


if __name__=='__main__':main()
