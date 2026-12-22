from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from emolabel2.scene.policy import ScenePolicyMode, SceneTransition


SCENEDETECT_VERSION = "0.7.3"


class SceneDependencyError(RuntimeError):
    pass


@dataclass(frozen=True)
class SceneConfig:
    mode: ScenePolicyMode = ScenePolicyMode.STRICT
    adaptive_threshold: float = 3.0
    content_val: float = 15.0
    fade_threshold: float = 12.0
    min_scene_len_frames: int = 15

    def __post_init__(self):
        if not isinstance(self.mode, ScenePolicyMode):
            raise ValueError("mode must be ScenePolicyMode")
        for name in ("adaptive_threshold", "content_val", "fade_threshold"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.min_scene_len_frames, bool) or not isinstance(self.min_scene_len_frames, int) or self.min_scene_len_frames < 1:
            raise ValueError("min_scene_len_frames must be a positive integer")

    def to_json(self) -> str:
        values = asdict(self)
        values["mode"] = self.mode.value
        return json.dumps(values, sort_keys=True)


def _consistent_motion(baseline, residuals, contrast, moved):
    """Conservative veto only when alignment explains change across the image."""
    return (moved and baseline >= 12 and len(residuals) == len(contrast) == 9
            and sum(c >= 14 for c in contrast) >= 6
            and max(residuals) <= 18 and sum(residuals)/9 <= min(10, baseline * .38))


def _camera_motion(previous, current, cv2):
    # Test translation and modest center zooms only at proposed adaptive cuts.
    # Blackouts, flat frames and a shared logo alone cannot establish continuity.
    def thumbnail(frame):
        return cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)

    a, b = thumbnail(previous), thumbnail(current)
    target = b[15:105, 17:143]
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    cells = [(slice(y,y+30),slice(x,x+42)) for y in range(0,90,30) for x in range(0,126,42)]
    contrast = [float(gray[cell].std()) for cell in cells]
    baseline = float(cv2.absdiff(a[15:105, 17:143],target).mean())
    if baseline < 12 or sum(c >= 14 for c in contrast) < 6:
        return False
    for scale in (1., .96, 1.04, .92, 1.08, .88, 1.12):
        image = cv2.resize(a, (round(160*scale),round(120*scale)))
        scores = cv2.matchTemplate(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),gray,cv2.TM_CCOEFF_NORMED)
        _, score, _, (x,y) = cv2.minMaxLoc(scores)
        if score < .90:
            continue
        diff = cv2.absdiff(image[y:y+90,x:x+126],target)
        errors = [float(diff[cell].mean()) for cell in cells]
        if _consistent_motion(baseline,errors,contrast,scale != 1 or abs(x-17)+abs(y-15) >= 2):
            return True
    return False


def detect_scene_transitions(source: Path, config: SceneConfig) -> list[SceneTransition]:
    from collections import deque
    import logging
    try:
        import cv2
        from scenedetect import AdaptiveDetector, ThresholdDetector, SceneManager, open_video
    except ImportError as exc:
        raise SceneDependencyError("scenedetect-headless==0.7.3 is required") from exc

    hard, fades = [], []
    first_frame = None
    history = deque(maxlen=4)  # target is two frames behind, plus one preceding frame.

    class Adaptive(AdaptiveDetector):
        def process_frame(self, timecode, frame_img):
            nonlocal first_frame
            if first_frame is None:
                first_frame = timecode
            history.append((timecode,frame_img))
            cuts = super().process_frame(timecode,frame_img)
            for cut in cuts:
                # A discarded camera move must not mask the next real cut.
                reference = hard[-1] if hard else first_frame
                if (cut - reference).frame_num < config.min_scene_len_frames:
                    continue
                if len(history) == 4 and history[1][0] == cut:
                    try:
                        if _camera_motion(history[0][1],history[1][1],cv2):
                            continue
                    except (cv2.error, AttributeError, ValueError):
                        logging.getLogger(__name__).warning("Motion check failed; retaining hard cut")
                hard.append(cut)
            return cuts

    class Fade(ThresholdDetector):
        def process_frame(self, timecode, frame_img):
            cuts = super().process_frame(timecode,frame_img)
            fades.extend(cuts)
            return cuts

        def post_process(self, timecode):
            cuts = super().post_process(timecode)
            fades.extend(cuts)
            return cuts

    manager = SceneManager()
    manager.add_detector(Adaptive(adaptive_threshold=config.adaptive_threshold,
        min_scene_len=1, min_content_val=config.content_val, window_width=2))
    manager.add_detector(Fade(threshold=config.fade_threshold,
        min_scene_len=config.min_scene_len_frames, add_final_scene=True))
    with open_video(str(source)) as video:
        if manager.detect_scenes(video=video, show_progress=False) <= 0:
            raise ValueError("No decodable frames for scene detection")
    result = []
    for cuts, kind, detector in ((hard,"hard_cut","AdaptiveDetector"),(fades,"fade","ThresholdDetector")):
        for ms in sorted({round(c.seconds*1000) for c in cuts}):
            if ms > 0:
                result.append(SceneTransition(ms,kind,detector))
    return sorted(result,key=lambda item:item.time_ms)
