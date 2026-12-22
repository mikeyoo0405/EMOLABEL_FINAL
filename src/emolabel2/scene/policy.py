from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import math

from emolabel2.vad.segments import CandidateProposal, SpeechSegment


class ScenePolicyMode(StrEnum):
    STRICT = "strict"
    WARN = "warn"


@dataclass(frozen=True)
class SceneTransition:
    time_ms: int
    transition_type: str
    detector_name: str

    def __post_init__(self):
        if self.time_ms < 0:
            raise ValueError("transition time must be nonnegative")
        if self.transition_type not in ("hard_cut", "fade"):
            raise ValueError("unsupported transition type")
        if not self.detector_name.strip():
            raise ValueError("detector_name is required")


@dataclass(frozen=True)
class SceneDecision:
    start_ms: int
    end_ms: int
    status: str
    reason: str = ""
    transition_count: int = 0


def _overlaps_speech(start_ms: int, end_ms: int, speech: list[SpeechSegment]) -> bool:
    return any(max(start_ms, item.start_ms) < min(end_ms, item.end_ms) for item in speech)


def evaluate_scene_policy(
    proposal: CandidateProposal,
    speech: list[SpeechSegment],
    transitions: list[SceneTransition],
    *,
    mode: ScenePolicyMode,
    min_s: float = 3,
    max_s: float = 12,
    words=(),
    video_end_ms: int | None = None,
) -> list[SceneDecision]:
    if not isinstance(mode, ScenePolicyMode):
        raise ValueError("mode must be ScenePolicyMode")
    if not all(math.isfinite(value) for value in (min_s, max_s)) or min_s <= 0 or max_s < min_s:
        raise ValueError("invalid duration limits")
    if not proposal.accepted:
        return [SceneDecision(
            proposal.start_ms, proposal.end_ms, "rejected", proposal.reject_reason, 0
        )]
    inside = sorted({
        item.time_ms for item in transitions
        if proposal.start_ms < item.time_ms < proposal.end_ms
    })
    if not inside:
        return [SceneDecision(proposal.start_ms, proposal.end_ms, "accepted")]
    evidence = [(s.start_ms,s.end_ms) for s in speech] + list(words)
    unsafe = {point for point in inside if any(a < point < b for a,b in evidence)}
    inside_speech = bool(unsafe)
    if mode is ScenePolicyMode.WARN:
        reason = "scene_transition_inside_speech" if inside_speech else "scene_transition_inside_candidate"
        return [SceneDecision(
            proposal.start_ms, proposal.end_ms, "warning", reason, len(inside)
        )]
    min_ms, max_ms = round(min_s * 1000), round(max_s * 1000)
    # Never split a word or a continuous utterance. An independent utterance
    # separated by a safe cut can still be usable in the same VAD proposal.
    boundaries = [proposal.start_ms, *(p for p in inside if p not in unsafe), proposal.end_ms]
    decisions: list[SceneDecision] = []
    for start_ms, end_ms in zip(boundaries, boundaries[1:]):
        duration = end_ms - start_ms
        if any(start_ms < point < end_ms for point in unsafe):
            status, reason = "rejected", "scene_cut_inside_speech"
        elif not _overlaps_speech(start_ms, end_ms, speech):
            status, reason = "rejected", "scene_adjusted_no_speech"
        elif duration < min_ms:
            status, reason = "rejected", "scene_adjusted_too_short"
            # Only reallocate previously approved padding. Never extend a split
            # utterance, nor bring adjacent speech or another shot into the clip.
            if proposal.reject_reason == "short_speech_padded" and video_end_ms is not None:
                left = max([0] + [t.time_ms for t in transitions if t.time_ms <= start_ms]
                           + [b for a,b in evidence if b <= start_ms])
                right = min([video_end_ms] + [t.time_ms for t in transitions if t.time_ms >= end_ms]
                            + [a for a,b in evidence if a >= end_ms])
                if right-left >= min_ms:
                    new_start = max(left, min(start_ms,right-min_ms))
                    new_end = new_start + min_ms
                    if (new_start <= start_ms and new_end >= end_ms
                            and not any(a < edge < b for a,b in evidence for edge in (new_start,new_end))):
                        start_ms,end_ms = new_start,new_end
                        status,reason = "accepted","scene_padding_rebalanced"
        elif duration > max_ms:
            status, reason = "rejected", "scene_adjusted_too_long"
        else:
            status, reason = "accepted", "scene_split_at_silence"
        if status == "accepted" and words and end_ms - start_ms > min_ms:
            # Leave a small margin against timestamp rounding at real edits.
            # Spend silence only, maintaining the original word and VAD evidence.
            covered = [(a,b) for a,b in evidence if a < end_ms and b > start_ms]
            if start_ms in inside:
                start_ms += max(0,min(60,min(a for a,b in covered)-start_ms,end_ms-start_ms-min_ms))
            if end_ms in inside:
                end_ms -= max(0,min(60,end_ms-max(b for a,b in covered),end_ms-start_ms-min_ms))
        decisions.append(SceneDecision(start_ms, end_ms, status, reason, len(inside)))
    return decisions
