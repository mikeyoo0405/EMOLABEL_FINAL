"""Additional review-only windows anchored by a complete Korean ASR segment."""
from dataclasses import dataclass
from emolabel2.quality import speech_coverage, intersect
from .shot_retry import evidence, normalized
from .boundaries import word_intervals


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    text: str
    cut: bool
    adjusted: bool
    coverage: float


def propose(data, segments, fades, occupied):
    # Never join two ASR sentences. Require voiced support for each token.
    found = []
    for words in segments:
        if len(words) < 2:
            continue
        text = ''.join(t for _,_,t in words).strip()
        if len(normalized(text)) < 3 or not any('가' <= c <= '힣' for c in text):
            continue
        if any(t.strip().endswith(('.','?','!','。','？','！')) for _,_,t in words[:-1]):
            continue
        if any(a >= b or not speech_coverage((a,b),data.voice) for a,b,_ in words):
            continue
        first, last = words[0][0], words[-1][1]
        spans = [(a,b) for a,b in data.voice if a < last and b > first]
        # A long first/last token can cover the tail of a different shot.
        # Require a cut inside silence AND support for the token on our side.
        if len(spans)>1 and spans[0][1]-first<=250 and spans[1][0]+150<=words[0][1] and (
            spans[1][0]-spans[0][1]>=500 and any(spans[0][1]<t<spans[1][0] for t in data.cuts)):
            spans.pop(0)
        if len(spans)>1 and last-spans[-1][0]<=250 and words[-1][0]+150<=spans[-2][1] and (
            spans[-1][0]-spans[-2][1]>=500 and any(spans[-2][1]<t<spans[-1][0] for t in data.cuts)):
            spans.pop()
        if not spans or any(c-b > 420 for (_,b),(c,_) in zip(spans,spans[1:])):
            continue
        a,b = spans[0][0],spans[-1][1]
        # A neighbouring sentence within the same uninterrupted VAD span is unsafe.
        if first-a > 360 or b-last > 360 or a-first > 1600 or last-b > 1600:
            continue
        others = [(x,y) for x,y,_,_ in data.words if y<=first or x>=last]
        if any(speech_coverage((max(x,a),min(y,b)),spans)>220
               for x,y in others if x<b and y>a):
            continue
        # Allow only silence to be removed from an overlong edge token.
        left = max([0]+[y for x,y in data.voice if y<=a])
        right = min([data.duration]+[x for x,y in data.voice if x>=b])
        left = max(left,max([0]+[y for x,y in others if y<=a]))
        right = min(right,min([data.duration]+[x for x,y in others if x>=b]))
        # Keep padding inside the shot if possible.
        left = max([left]+[t for t in data.cuts if left<t<=a])
        right = min([right]+[t for t in data.cuts if b<=t<right])
        length=max(3000,b-a+260)
        length=min(length,right-left,12000)
        if length < 3000 or length<b-a:
            continue
        lo=max(left,min(right-length,a-(length-(b-a))//2))
        hi=lo+length
        if lo<0 or hi>data.duration or (lo and a-lo<50) or (hi<data.duration and hi-b<50):
            continue
        if any(intersect((lo,hi),p) for p in (*data.protected,*occupied)):
            continue
        if any(x<y and speech_coverage((x,y),spans) for x,y in ((first,lo),(hi,last))):
            continue
        if any(x<edge<y and speech_coverage((max(lo,x),min(hi,y)),data.voice)>220
               for x,y in others for edge in (lo,hi)):
            continue
        coverage=speech_coverage((lo,hi),spans)/length
        if coverage<.65:
            continue
        cuts=[t for t in data.cuts if lo<t<hi]
        if len(cuts)>1 or any(lo<t<hi for t in fades):
            continue
        if cuts:
            t=cuts[0]
            if not any(x+180<=t<=y-180 for x,y in spans):
                continue
            if not any(x<=t+100 and y>=t-100 for x,y,_ in words):
                continue
        found.append(Window(lo,hi,text,bool(cuts),lo>first or hi<last,coverage))
    chosen=[]
    for w in sorted(found,key=lambda w:(w.cut,-w.coverage,w.start)):
        if not any(intersect((w.start,w.end),(v.start,v.end)) for v in chosen):
            chosen.append(w)
    return sorted(chosen,key=lambda w:w.start)


def plan(db,vid,vad,stt,run):
    data=evidence(db,vid,vad,stt,run)
    if not data:
        return []
    segments={}
    for sid,a,b,t in db.execute("""SELECT s.stt_segment_id,w.start_ms,w.end_ms,w.text
        FROM stt_words w JOIN stt_segments s USING(stt_segment_id)
        WHERE s.stt_analysis_id=? AND s.uncertain=0 ORDER BY s.start_ms,w.sequence_no""",(stt,)):
        segments.setdefault(sid,[]).append((a,b,t))
    fades=[t for t, in db.execute("""SELECT time_ms FROM scene_transitions
        JOIN scene_analyses USING(scene_analysis_id) WHERE run_id=? AND transition_type!='hard_cut'""",(run,))]
    occupied=list(map(tuple,db.execute("""SELECT start_ms,end_ms FROM candidates
        JOIN clip_selection_decisions USING(candidate_id) WHERE run_id=? AND decision_status='selected'""",(run,))))
    return propose(data,segments.values(),fades,occupied)


def recover_dialogue(db,root,vid,vad,stt,run):
    from emolabel2.scene.policy import SceneDecision
    from emolabel2.vad.pipeline import _extract_scene_decision
    from datetime import datetime,timezone
    added=[]
    words=word_intervals(db,stt)
    for w in plan(db,vid,vad,stt,run):
        if db.execute("SELECT 1 FROM candidates JOIN clip_selection_decisions USING(candidate_id) "
                      "WHERE video_id=? AND start_ms=? AND end_ms=? AND run_id=?",
                      (vid,w.start,w.end,run)).fetchone():
            continue
        decision,cid=_extract_scene_decision(db,root,run_id=run,video_id=vid,
            decision=SceneDecision(w.start,w.end,'warning','word_boundary_dialogue'),
            ffmpeg=None,ffprobe=None,words=words)
        if not cid:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS extraction_recovery_errors(run_id TEXT, detail TEXT)")
                db.execute("INSERT INTO extraction_recovery_errors VALUES(?,?)",(run,decision.reason))
            continue
        with db:
            db.execute("""INSERT INTO clip_selection_decisions
                (run_id,candidate_id,stt_analysis_id,decision_status,score,reason,transcript,
                 sentence_complete,vad_stt_overlap,created_at) VALUES(?,?,?,'selected',?,?,?,NULL,?,?)""",
                (run,cid,stt,w.coverage,'dialogue_cut' if w.cut else 'dialogue_edge',
                 w.text,w.coverage,datetime.now(timezone.utc).isoformat()))
        added.append(cid)
    return added
