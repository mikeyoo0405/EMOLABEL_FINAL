"""Read-only local sample check. The browser, downloads and collection jobs are not started."""
from contextlib import closing
from pathlib import Path
import os
import sqlite3
from emolabel2.paths import resolve_candidate_clip,resolve_inside_project
from emolabel2.intake.hashing import sha256_file
from emolabel2.screening import inspect_clip,promo,local_promo,stop,reasons
from emolabel2.quality import speech_coverage


def main():
    root=Path(__file__).resolve().parents[1]
    database=resolve_inside_project(root,'data/emolabel2.sqlite3',require_file=True)
    count=checked=0
    with closing(sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('pragma query_only=on')
        rows=db.execute("""SELECT c.candidate_id,c.clip_path,c.file_hash,c.start_ms,c.end_ms,
            d.transcript,d.run_id,coalesce((SELECT y.title FROM youtube_sources y
            WHERE y.file_hash=v.file_hash LIMIT 1),'') FROM candidates c
            JOIN videos v USING(video_id) JOIN clip_selection_decisions d USING(candidate_id)
            WHERE d.decision_status='selected' AND v.rights_status='approved_research'
            AND NOT EXISTS(SELECT 1 FROM youtube_sources y WHERE y.file_hash=v.file_hash
            AND y.rights_status='blocked') ORDER BY d.selection_id DESC""").fetchall()
        seen=set()
        for cid,path,sha,a,b,text,run,title in rows:
            if sha in seen:
                continue
            seen.add(sha)
            try:
                clip=resolve_candidate_clip(root,path)
                if sha256_file(clip)!=sha:
                    continue
            except (ValueError,OSError):
                continue
            spans=[(max(0,x-a),min(y,b)-a) for x,y in db.execute("""
                SELECT start_ms,end_ms FROM vad_segments JOIN vad_analyses USING(analysis_id)
                WHERE run_id=? AND segment_kind='raw' AND start_ms<? AND end_ms>?""",(run,b,a))]
            if not spans:
                continue
            av=inspect_clip(clip,spans)
            llm=local_promo(title,'',text or '') if os.getenv('EMOLABEL_PROMO_LLM')=='1' else 'off'
            flags=reasons(av,speech_coverage((0,b-a),spans)/(b-a),text,promo(title,'',text),llm)
            print(cid,av,'Qwen',llm,flags or 'no risk flags')
            checked+=int(av.get('voice') in ('consistent','unclear','multiple','overlap')
                         and av.get('vision') not in (None,'model_missing','decode_failed','failed'))
            count+=1
            if count==3:
                break
    print('Samples',count,'with voice and visual checks',checked)
    if not checked:
        raise SystemExit('No completed pair of checks. Check local models, packages and eligible clips.')


if __name__=='__main__':
    try:
        main()
    finally:
        stop()
