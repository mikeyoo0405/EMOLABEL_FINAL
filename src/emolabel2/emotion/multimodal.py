"""Persist independent audio predictions. Never write human labels or exports."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone

LABELS = ('neutral', 'angry', 'sad', 'happy')
RULE_VERSION = 'agreement-only-v1'


def setup(connection):
    connection.executescript('''
      CREATE TABLE IF NOT EXISTS audio_emotion_predictions (
        id INTEGER PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
        clip_hash TEXT NOT NULL, model_id TEXT NOT NULL, model_fingerprint TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('completed','uncertain','failed')),
        emotion TEXT CHECK(emotion IN ('neutral','angry','sad','happy')),
        raw_label TEXT, confidence REAL, elapsed_s REAL NOT NULL CHECK(elapsed_s>=0),
        device TEXT NOT NULL, error_type TEXT, created_at TEXT NOT NULL,
        details_json TEXT NOT NULL,
        CHECK((status='completed' AND emotion IS NOT NULL) OR
              (status!='completed' AND emotion IS NULL))
      );
      CREATE INDEX IF NOT EXISTS ix_audio_emotion_candidate
        ON audio_emotion_predictions(candidate_id,id DESC);
      CREATE TABLE IF NOT EXISTS emotion_comparisons (
        candidate_id TEXT PRIMARY KEY REFERENCES candidates(candidate_id),
        text_prediction_id INTEGER REFERENCES predictions(prediction_id),
        audio_prediction_id INTEGER REFERENCES audio_emotion_predictions(id),
        agreement TEXT NOT NULL, recommendation TEXT,
        needs_review INTEGER NOT NULL CHECK(needs_review=1),
        rule_version TEXT NOT NULL, updated_at TEXT NOT NULL
      );
    ''')


def parse_emotion(text):
    """SenseVoice categorical tokens are not calibrated confidence probabilities."""
    tags = re.findall(r'<\|([^|<>]+)\|>', text)
    known = {'NEUTRAL', 'ANGRY', 'SAD', 'HAPPY', 'FEARFUL', 'DISGUSTED',
             'SURPRISED', 'OTHER', 'UNKNOWN', 'EMO_UNKNOWN', 'emo_unk'}
    emotions = set(tags) & known
    raw = ','.join(sorted(emotions)) or None
    if len(emotions) != 1 or not (emotions.pop().lower() in LABELS):
        return dict(status='uncertain', emotion=None, raw_label=raw, confidence=None)
    # Do not turn music/silence into a neutral speech label.
    if 'Speech' not in tags:
        return dict(status='uncertain', emotion=None, raw_label=raw, confidence=None)
    return dict(status='completed', emotion=raw.lower(), raw_label=raw, confidence=None)


def fuse(text, audio):
    text = text if text in LABELS else None
    audio = audio if audio in LABELS else None
    if text and audio:
        state = 'agree' if text == audio else 'disagree'
    else:
        state = 'text_only' if text else ('audio_only' if audio else 'unanalysed')
    return dict(agreement=state, recommendation=text if state == 'agree' else None,
                needs_review=True, rule_version=RULE_VERSION)


def refresh_comparison(connection, candidate_id):
    text = connection.execute('SELECT prediction_id,emotion FROM predictions WHERE candidate_id=? ORDER BY prediction_id DESC LIMIT 1', (candidate_id,)).fetchone()
    audio = connection.execute('''SELECT a.id,a.emotion FROM audio_emotion_predictions a
        JOIN candidates c ON c.candidate_id=a.candidate_id AND c.file_hash=a.clip_hash
        WHERE a.candidate_id=? ORDER BY a.id DESC LIMIT 1''', (candidate_id,)).fetchone()
    result = fuse(text['emotion'] if text else None, audio['emotion'] if audio else None)
    connection.execute('''INSERT INTO emotion_comparisons VALUES(?,?,?,?,?,1,?,?)
      ON CONFLICT(candidate_id) DO UPDATE SET text_prediction_id=excluded.text_prediction_id,
      audio_prediction_id=excluded.audio_prediction_id,agreement=excluded.agreement,
      recommendation=excluded.recommendation,rule_version=excluded.rule_version,updated_at=excluded.updated_at''',
      (candidate_id, text['prediction_id'] if text else None, audio['id'] if audio else None,
       result['agreement'], result['recommendation'], RULE_VERSION, datetime.now(timezone.utc).isoformat()))
    return result


def save_audio(connection, candidate_id, clip_hash, model_fingerprint, result, elapsed_s, details=None):
    if not math.isfinite(elapsed_s) or elapsed_s < 0:
        raise ValueError('invalid inference duration')
    # Model provides category tokens only: confidence must stay null.
    if result.get('confidence') is not None:
        raise ValueError('SenseVoice token output has no calibrated confidence')
    with connection:
        cursor = connection.execute('''INSERT INTO audio_emotion_predictions
          (candidate_id,clip_hash,model_id,model_fingerprint,status,emotion,raw_label,confidence,
           elapsed_s,device,error_type,created_at,details_json) VALUES(?,?,?,?,?,?,?,NULL,?,'cpu',?,?,?)''',
          (candidate_id, clip_hash, 'iic/SenseVoiceSmall', model_fingerprint,
           result['status'], result.get('emotion'), result.get('raw_label'), elapsed_s,
           result.get('error_type'), datetime.now(timezone.utc).isoformat(), json.dumps(details or {}, ensure_ascii=False)))
        refresh_comparison(connection, candidate_id)
    return cursor.lastrowid


def evaluation(connection):
    from emolabel2.analytics.evaluation import classification_report
    rows = connection.execute('''SELECT c.candidate_id,r.gold_emotion,
        (SELECT p.emotion FROM predictions p WHERE p.candidate_id=c.candidate_id ORDER BY p.prediction_id DESC LIMIT 1) text,
        (SELECT a.emotion FROM audio_emotion_predictions a WHERE a.candidate_id=c.candidate_id
         AND a.clip_hash=c.file_hash ORDER BY a.id DESC LIMIT 1) audio,
        (SELECT a.status FROM audio_emotion_predictions a WHERE a.candidate_id=c.candidate_id
         AND a.clip_hash=c.file_hash ORDER BY a.id DESC LIMIT 1) audio_status,
        (SELECT a.error_type FROM audio_emotion_predictions a WHERE a.candidate_id=c.candidate_id
         AND a.clip_hash=c.file_hash ORDER BY a.id DESC LIMIT 1) audio_error_type
        FROM candidates c JOIN reviews r ON r.candidate_id=c.candidate_id
        WHERE r.review_status='accepted' AND r.gold_emotion IS NOT NULL ORDER BY c.candidate_id''').fetchall()
    samples = [dict(row) for row in rows]
    for item in samples:
        item.update(fuse(item['text'], item['audio']))
    def metrics(key, pool):
        pairs = [(r['gold_emotion'], r[key]) for r in pool]
        report = classification_report(pairs)
        if report is None:
            return None
        covered = sum(pred is not None for _, pred in pairs)
        correct = sum(gold == pred for gold, pred in pairs)
        return dict(report.as_dict(), coverage=covered/len(pairs),
                    accuracy=correct/len(pairs) if covered else None,
                    conditional_accuracy=correct/covered if covered else None)
    paired = [r for r in samples if r['text'] is not None and r['audio'] is not None]
    cases = dict(text_wrong_audio_right=[],audio_wrong_text_right=[],both_wrong=[],disagree=[],unavailable=[],
                 audio_failed=[],audio_uncertain=[],audio_unanalysed=[])
    for r in samples:
        cid, gold = r['candidate_id'], r['gold_emotion']
        if r['audio_status']=='failed': cases['audio_failed'].append(cid)
        elif r['audio_status']=='uncertain': cases['audio_uncertain'].append(cid)
        elif r['audio_status'] is None: cases['audio_unanalysed'].append(cid)
        if r['text'] is None or r['audio'] is None: cases['unavailable'].append(cid)
        else:
            if r['text'] != gold and r['audio'] == gold: cases['text_wrong_audio_right'].append(cid)
            if r['audio'] != gold and r['text'] == gold: cases['audio_wrong_text_right'].append(cid)
            if r['text'] != gold and r['audio'] != gold: cases['both_wrong'].append(cid)
            if r['text'] != r['audio']: cases['disagree'].append(cid)
    return dict(gold_count=len(samples), paired_count=len(paired),
                comparisons=[dict(model=key, all_accepted=metrics(key,samples), same_covered_samples=metrics(key,paired))
                             for key in ('text','audio','recommendation')] if samples else [],
                cases=cases, samples=samples, limitation='Human accepted labels; not an independent Korean benchmark. Abstentions count as false negatives.')
