"""Conservative word alignment of an already scene-checked interval."""
from dataclasses import replace


def word_intervals(db, analysis_id):
    return [tuple(row) for row in db.execute(
        """SELECT w.start_ms,w.end_ms FROM stt_words w JOIN stt_segments s
           ON s.stt_segment_id=w.stt_segment_id WHERE s.stt_analysis_id=?
           AND w.end_ms>w.start_ms ORDER BY w.start_ms""", (analysis_id,))]


def cuts_word(start, end, words):
    return any(a + 80 < edge < b - 80 for a, b in words for edge in (start, end))


def align(decision, words, speech, transitions, video_end_ms):
    """Cover cut words without pulling in an adjacent utterance or a new scene."""
    left, right = decision.start_ms, decision.end_ms
    if decision.status == "rejected" or not cuts_word(left, right, words):
        return decision

    def blocked(reason):
        # Keep the original for manual review. Smart selector still marks it deferred.
        return replace(decision, reason="word_boundary_blocked_" + reason)

    spoken = [(s.start_ms, s.end_ms) for s in speech]
    inside = [(a, b) for a, b in words if a < right and b > left]
    # Trim a neighbouring word only in unused padding outside VAD evidence.
    active = [(a,b) for a,b in spoken if a < right and b > left]
    if active:
        first, last = min(a for a,b in active), max(b for a,b in active)
        trimmed_left = max([left]+[b for a,b in inside if a < left and b <= first])
        trimmed_right = min([right]+[a for a,b in inside if b > right and a >= last])
        if (trimmed_left, trimmed_right) != (left, right):
            if (trimmed_right - trimmed_left < 3000 or
                    any(a < edge < b for a,b in words for edge in (trimmed_left,trimmed_right))):
                return blocked("adjacent_speech")
            return replace(decision, start_ms=trimmed_left, end_ms=trimmed_right,
                           reason="word_boundary_padding_trimmed")
    start = min(left, min(a for a, _ in inside))
    end = max(right, max(b for _, b in inside))
    if start < 0 or end > video_end_ms:
        return blocked("video")
    # If necessary, spend only unused padding at the opposite edge.
    if end - start > 12000:
        evidence = inside + [(a, b) for a, b in spoken if a < right and b > left]
        first = min(a for a, _ in evidence)
        last = max(b for _, b in evidence)
        if last - first > 12000:
            return blocked("duration")
        start = max(start, last - 12000)
        end = min(end, start + 12000)
    if not 3000 <= end - start <= 12000:
        return blocked("duration")
    if any(start < t.time_ms < end and not left < t.time_ms < right for t in transitions):
        return blocked("scene")
    for a, b in spoken + words:
        if a < end and b > start and not (a < right and b > left):
            return blocked("adjacent_speech")
    if cuts_word(start, end, words):
        return blocked("word")
    return replace(decision, start_ms=start, end_ms=end, reason="word_boundary_adjusted")
