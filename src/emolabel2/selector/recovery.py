"""Second pass for empty extract-only runs. Reuse one ASR utterance at a time."""
from dataclasses import dataclass
from emolabel2.quality import intersect, speech_coverage


@dataclass(frozen=True)
class Utterance:
    start: int
    end: int
    usable: bool
    words: tuple


def windows(segments, speech, cuts, duration, protected=()):
    """Return intact continuous intervals, without concatenating ASR segments."""
    planned = []
    for i, segment in enumerate(segments):
        if not segment.usable or len(segment.words) < 2:
            continue
        a = min(segment.start, min(w[0] for w in segment.words))
        b = max(segment.end, max(w[1] for w in segment.words))
        voice = sorted(v for v in speech if intersect(v,(a,b)))
        if not voice or any(y[0]-x[1] > 350 for x,y in zip(voice,voice[1:])):
            continue
        # A word spanning a pause can start well before actual speech. Keep its
        # entire timestamp, but never pad across an adjacent turn or edit.
        start = min(a,voice[0][0])
        end = max(b,max(v[1] for v in voice))
        if start < 0 or end > duration or end-start > 12000:
            continue
        if speech_coverage((start,end),voice) < .70 * max(3000,end-start):
            continue
        if any(not any(intersect(word,v) for v in voice) for word in segment.words):
            continue
        if any(start < t < end for t in cuts):
            continue
        other = [(s.start,s.end) for j,s in enumerate(segments) if j != i]
        other += [w for j,s in enumerate(segments) if j != i for w in s.words]
        other += [v for v in speech if v not in voice]
        if any(intersect((start,end),v) for v in other):
            continue
        left = max([0]+[t for t in cuts if t<=start]+[y for x,y in other if y<=start])
        right = min([duration]+[t for t in cuts if t>=end]+[x for x,y in other if x>=end])
        if right-left < 3000:
            continue
        length = max(3000,end-start)
        lo = max(left,min(start-(length-(end-start))//2,right-length))
        interval = (lo,lo+length)
        if any(intersect(interval,v) for v in (*protected,*planned)):
            continue
        planned.append(interval)
    return planned


def plan(db, video_id, vad_id, stt_id, run_id):
    rows = db.execute("""SELECT stt_segment_id,start_ms,end_ms,uncertain,text FROM stt_segments
        WHERE stt_analysis_id=? ORDER BY start_ms""",(stt_id,)).fetchall()
    words = {}
    for key,x,y in db.execute("""SELECT w.stt_segment_id,w.start_ms,w.end_ms FROM stt_words w
        JOIN stt_segments s USING(stt_segment_id) WHERE s.stt_analysis_id=? AND w.end_ms>w.start_ms
        ORDER BY w.start_ms""",(stt_id,)):
        words.setdefault(key,[]).append((x,y))
    segments = [Utterance(a,b,not uncertain and sum(c.isalnum() for c in text)>=3,
                          tuple(words.get(key,()))) for key,a,b,uncertain,text in rows]
    # Missing scene data must never be interpreted as a video with no edits.
    if not db.execute("""SELECT 1 FROM scene_analyses a JOIN stt_analyses s USING(run_id,video_id)
        WHERE a.vad_analysis_id=? AND a.run_id=? AND a.video_id=? AND s.stt_analysis_id=?""",
        (vad_id,run_id,video_id,stt_id)).fetchone():
        return []
    speech = [tuple(r) for r in db.execute("""SELECT start_ms,end_ms FROM vad_segments
        WHERE analysis_id=? AND segment_kind='raw' ORDER BY start_ms""",(vad_id,))]
    cuts = [r[0] for r in db.execute("""SELECT time_ms FROM scene_transitions
        JOIN scene_analyses USING(scene_analysis_id) WHERE vad_analysis_id=?""",(vad_id,))]
    duration = int(db.execute("SELECT duration_s FROM videos WHERE video_id=?",(video_id,)).fetchone()[0]*1000+1e-6)
    protected = [tuple(r) for r in db.execute("""SELECT c.start_ms,c.end_ms FROM candidates c
        JOIN reviews r USING(candidate_id) WHERE c.video_id=? AND r.review_status!='pending'""",(video_id,))]
    previous = {tuple(r) for r in db.execute("""SELECT c.start_ms,c.end_ms FROM candidates c
        JOIN candidate_run_links l USING(candidate_id) WHERE l.run_id=?""",(run_id,))}
    previous.update(tuple(r) for r in db.execute("""SELECT d.adjusted_start_ms,d.adjusted_end_ms
        FROM scene_candidate_decisions d JOIN scene_analyses a USING(scene_analysis_id)
        WHERE a.run_id=? AND d.reason LIKE 'extraction_failed:%'""",(run_id,)))
    return [w for w in windows(segments,speech,cuts,duration,protected) if w not in previous]


def recover(db, root, video_id, vad_id, stt_id, run_id):
    from emolabel2.scene.policy import SceneDecision
    from emolabel2.vad.pipeline import _extract_scene_decision
    from emolabel2.selector.boundaries import word_intervals
    from emolabel2.selector.smart import select_candidates

    words = word_intervals(db,stt_id)
    recovered = []
    errors = []
    for a,b in plan(db,video_id,vad_id,stt_id,run_id):
        decision, cid = _extract_scene_decision(
            db,root,run_id=run_id,video_id=video_id,
            decision=SceneDecision(a,b,"accepted","word_boundary_recovered"),
            ffmpeg=None,ffprobe=None,words=words)
        if cid:
            recovered.append(cid)
        else:
            errors.append(f"{a}-{b} {decision.reason}")
    if errors:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS extraction_recovery_errors(
                run_id TEXT, detail TEXT)""")
            db.executemany("INSERT INTO extraction_recovery_errors VALUES (?,?)",
                           [(run_id,e) for e in errors])
        if not recovered:
            raise RuntimeError("; ".join(errors))
    if not recovered:
        return []
    return select_candidates(db,run_id=run_id,stt_analysis_id=stt_id,preserve_transcript=True,
                             recovered_ids=set(recovered))
