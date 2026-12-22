"""Plan by shot and raw voice activity. Recheck only missed, continuous speech."""
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import subprocess
import tempfile

from emolabel2.quality import intersect, speech_coverage


@dataclass(frozen=True)
class Evidence:
    voice: tuple
    cuts: tuple
    duration: int
    words: tuple
    protected: tuple


def evidence(db, vid, vad, stt, run):
    row = db.execute("""SELECT v.duration_s FROM videos v JOIN vad_analyses a USING(video_id)
        JOIN scene_analyses c ON c.vad_analysis_id=a.analysis_id AND c.run_id=a.run_id
        JOIN stt_analyses s ON s.run_id=a.run_id AND s.video_id=v.video_id
        WHERE v.video_id=? AND a.analysis_id=? AND s.stt_analysis_id=? AND a.run_id=?""",
        (vid,vad,stt,run)).fetchone()
    if not row:
        return None
    voice = tuple(map(tuple,db.execute("""SELECT start_ms,end_ms FROM vad_segments
        WHERE analysis_id=? AND segment_kind='raw' ORDER BY start_ms""",(vad,))))
    cuts = tuple(r[0] for r in db.execute("""SELECT DISTINCT time_ms FROM scene_transitions
        JOIN scene_analyses USING(scene_analysis_id) WHERE vad_analysis_id=? ORDER BY time_ms""",(vad,)))
    words = tuple(map(tuple,db.execute("""SELECT w.start_ms,w.end_ms,w.text,s.uncertain
        FROM stt_words w JOIN stt_segments s USING(stt_segment_id)
        WHERE s.stt_analysis_id=? AND w.end_ms>w.start_ms ORDER BY w.start_ms""",(stt,))))
    protected = tuple(map(tuple,db.execute("""SELECT c.start_ms,c.end_ms FROM candidates c
        LEFT JOIN reviews r USING(candidate_id) WHERE c.video_id=? AND
        (r.review_status!='pending' OR EXISTS (SELECT 1 FROM candidate_transcript_edits e
        WHERE e.candidate_id=c.candidate_id))""",(vid,))))
    return Evidence(voice,cuts,int(row[0]*1000+1e-6),words,protected)


def normalized(text):
    return ''.join(c for c in text.casefold() if c.isalnum())


def proposals(data):
    """Each proposal is a single span of the source, never stitched media."""
    v, cuts, duration = data.voice, data.cuts, data.duration
    found = {}
    if not v:
        return [], "no_vad"
    shots=list(zip((0,*cuts),(*cuts,duration)))
    if not any(y-x>=3000 for x,y in shots):
        return [], "short_shot"
    if not any(y-x>=3000 and speech_coverage((x,y),v)>=2100 for x,y in shots):
        return [], "insufficient_voice_in_shot"
    reason = 'no_continuous_speech' 
    depth = 0
    for i,(a,_) in enumerate(v):
        for j in range(i,len(v)):
            b = v[j][1]
            if b-a>12000 or (j>i and v[j][0]-v[j-1][1]>350):
                break
            if any(a<t<b for t in cuts):
                break
            speech = speech_coverage((a,b),v[i:j+1])
            if speech < .70*max(3000,b-a):
                continue
            if depth < 1:
                reason,depth = 'insufficient_safe_padding',1
            left = max([0]+[t for t in cuts if t<=a]+([v[i-1][1]] if i else []))
            right = min([duration]+[t for t in cuts if t>=b]+([v[j+1][0]] if j+1<len(v) else []))
            if right-left<3000:
                continue
            if depth < 2:
                reason,depth = 'unsafe_edge_or_cross_scene_word',2
            # These are hypotheses only. The full-video word timestamps are often
            # quantized or span long pauses. Check the actual audio twice below.
            inside = [(x,y,text,u) for x,y,text,u in data.words if a<y and x<b]
            transcript = normalized(''.join(w[2] for w in inside if not w[3]))
            limit=min(12000,right-left,speech*10//7)
            length=min(limit,max(3000,b-a+280))
            if length<max(3000,b-a):
                continue
            lo=max(left,min(right-length,a-(length-(b-a))//2))
            hi=lo+length
            if (lo>0 and a-lo<50) or (hi<duration and hi-b<50):
                continue
            # Never crop a word spanning an actual scene cut at the boundary.
            if any(x<t<y and (t<=lo or t>=hi) for x,y,_,_ in inside for t in cuts):
                continue
            if any(intersect((lo,hi),item) for item in data.protected):
                if depth<3:
                    reason,depth='protected',3
                continue
            found[lo,hi] = (transcript,speech)
    chosen=[]
    for interval,(text,speech) in sorted(found.items(),key=lambda pair:-pair[1][1]):
        if not any(intersect(interval,x[:2]) for x in chosen):
            chosen.append((*interval,text,speech))
        if len(chosen)==3:
            break
    return sorted(chosen), 'needs_local_asr' if chosen else reason


def confirm(result, reference, length, voice):
    if result.language!='ko' or len(result.segments)!=1:
        return 'ambiguous_turn'
    segment=result.segments[0]
    if segment.uncertain or len(segment.words)<2:
        return 'weak_asr'
    text=normalized(segment.text)
    if len(text)<3 or not any('가'<=c<='힣' for c in text):
        return 'weak_text'
    if not reference or text[0]!=reference[0] or text[-1]!=reference[-1] or SequenceMatcher(
            None,reference,text,autojunk=False).ratio()<.80:
        return 'transcript_mismatch'
    for w in segment.words:
        if not (0<=w.start_ms<w.end_ms<=length) or not speech_coverage((w.start_ms,w.end_ms),voice):
            return 'unmatched_word'
    if (segment.start_ms<0 or segment.end_ms>length or segment.start_ms>750
            or length-segment.end_ms>750 or segment.end_ms-segment.start_ms<.65*length):
        return 'incomplete'
    return 'verified'


def transcribe(source, work, start, end, runtime_root, config):
    from emolabel2.stt.whisper_local import transcribe_with_whisper
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        wav=Path(tmp)/'shot.wav'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-ss',f'{start/1000:.3f}',
            '-i',str(source),'-t',f'{(end-start)/1000:.3f}','-map','0:a:0','-vn','-ar','16000',
            '-ac','1','-c:a','pcm_s16le',str(wav)],check=True,capture_output=True,timeout=45)
        return transcribe_with_whisper(wav,runtime_root,config)

def verify_window(source, work, runtime, config, data, window):
    """Compare a local decode to a second decode including neighbouring audio."""
    lo,hi,reference,_ = window
    voice = [(max(0,x-lo),min(hi,y)-lo) for x,y in data.voice if x<hi and y>lo]
    left,right=max(0,lo-800),min(data.duration,hi+800)
    if (left,right)==(lo,hi):
        return 'no_extra_context',None
    context=transcribe(source,work,left,right,runtime,config)
    if context.language!='ko':
        return 'context_language',None
    inside=[]
    for s in context.segments:
        if s.start_ms+left>=hi or s.end_ms+left<=lo:
            continue
        if s.uncertain or not s.words:
            return 'context_uncertain',None
        for w in s.words:
            x,y=w.start_ms+left,w.end_ms+left
            if x<lo<y or x<hi<y:
                return 'context_word_cut',None
            if x<hi and y>lo:
                inside.append(w)
    anchor=normalized(''.join(w.text for w in inside))
    if len(inside)<2 or len(anchor)<3:
        return 'context_missing',None
    if reference and SequenceMatcher(None,reference,anchor,autojunk=False).ratio()<.65:
        return 'source_disagreement',None
    result=transcribe(source,work,lo,hi,runtime,config)
    reason=confirm(result,anchor,hi-lo,voice)
    if reason!='verified':
        return reason,None
    seg=result.segments[0]
    # Context and isolated boundaries must agree. Never fill a missing confidence.
    if (abs(inside[0].start_ms+left-lo-seg.words[0].start_ms)>250 or
            abs(inside[-1].end_ms+left-lo-seg.words[-1].end_ms)>250):
        return 'unstable_timestamps',None
    if not reference and (anchor!=normalized(seg.text) or
            any(w.probability is None or w.probability<.65 for w in seg.words)):
        return 'missing_source_support',None
    if any(w.text.rstrip().endswith(('.', '?', '!', '。','？','！')) for w in seg.words[:-1]):
        return 'possible_turn',None
    return reason,seg


def retry(db,root,vid,vad,stt,run,config,runtime):
    import json
    from dataclasses import asdict
    from emolabel2.analytics.runtime import Stage,StageTimer
    from emolabel2.paths import resolve_inside_project,resolve_manifest_input
    from emolabel2.vad.pipeline import _extract_scene_decision
    from emolabel2.scene.policy import SceneDecision
    from emolabel2.selector.smart import select_candidates
    data=evidence(db,vid,vad,stt,run)
    if data is None:
        return []
    windows,reason=proposals(data)
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS shot_retry_log(
          run_id TEXT NOT NULL REFERENCES runs(run_id), start_ms INTEGER, end_ms INTEGER,
          reason TEXT NOT NULL, candidate_id TEXT, segment_json TEXT,
          UNIQUE(run_id,start_ms,end_ms))""")

    def record(lo,hi,why,cid=None,segment=None):
        with db:
            db.execute("INSERT INTO shot_retry_log VALUES(?,?,?,?,?,?)",
                (run,lo,hi,why,cid,json.dumps(asdict(segment),ensure_ascii=False) if segment else None))
    if not windows:
        record(0,0,reason)
        return []
    source=resolve_manifest_input(root,db.execute("SELECT local_path FROM videos WHERE video_id=?",(vid,)).fetchone()[0])
    work=resolve_inside_project(root,"data/work",must_exist=True)
    verified={}
    for window in windows:
        lo,hi,_,_ = window
        if db.execute("""SELECT 1 FROM candidates c JOIN candidate_run_links l USING(candidate_id)
                WHERE l.run_id=? AND c.start_ms=? AND c.end_ms=?""",(run,lo,hi)).fetchone():
            record(lo,hi,'already_evaluated')
            continue
        try:
            with StageTimer(db,run,Stage.CLIP_SELECTION,algorithm_version="shot-recheck-v1",
                            model_version=f"faster-whisper-turbo/{config.device}"):
                why,seg=verify_window(source,work,runtime,config,data,window)
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
            record(lo,hi,'retry_error:'+type(exc).__name__)
            continue
        if seg is None:
            record(lo,hi,why)
            continue
        decision,cid=_extract_scene_decision(db,root,run_id=run,video_id=vid,
            decision=SceneDecision(lo,hi,"accepted","word_boundary_rechecked"),
            ffmpeg=None,ffprobe=None,words=[(lo+w.start_ms,lo+w.end_ms) for w in seg.words])
        if not cid:
            record(lo,hi,decision.reason)
            continue
        record(lo,hi,why,cid,seg)
        verified[cid]=seg
    if not verified:
        return []
    return select_candidates(db,run_id=run,stt_analysis_id=stt,preserve_transcript=True,
                             recovered_ids=set(verified),local_segments=verified)
