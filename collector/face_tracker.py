"""Sequential, single-face Lucas-Kanade tracking. Use one instance per session."""
from dataclasses import dataclass, replace
from math import ceil, hypot, isfinite
from time import perf_counter_ns

import cv2
import numpy as np

from .config import FaceTrackerConfig
from .face_detector import Detection
from .rtp_receiver_ml import Frame


@dataclass(frozen=True)
class TrackingResult:
    frame_id: int
    timestamp_ns: int
    dt_ms: float | None
    tracking_state: str = "LOST"
    tracking_source: str = "NONE"
    track_id: int | None = None
    track_x: float | None = None
    track_y: float | None = None
    flow_points: int = 0
    displacement_x: float | None = None
    displacement_y: float | None = None
    velocity_x: float | None = None
    velocity_y: float | None = None
    tracking_ms: float = 0.0


@dataclass
class _Track:
    gray: np.ndarray
    points: np.ndarray
    x: float
    y: float
    last_detection_ns: int


def _features(gray, d, cfg):
    """Select corners inside the current YuNet box only."""
    mask = np.zeros_like(gray)
    x, y = d.bbox_x, d.bbox_y
    mask[int(y):ceil(y + d.bbox_h), int(x):ceil(x + d.bbox_w)] = 255
    return cv2.goodFeaturesToTrack(gray, maxCorners=cfg.max_points, qualityLevel=0.015,
                                   minDistance=4, mask=mask)


def _flow(track, gray, cfg):
    """Check forward/backward agreement and reject inconsistent translations."""
    opts = dict(winSize=(21, 21), maxLevel=3)
    old = track.points
    new, ok, _ = cv2.calcOpticalFlowPyrLK(track.gray, gray, old, None, **opts)
    if new is None or ok is None:
        return None
    h, w = gray.shape
    xy = new.reshape(-1, 2)
    valid = (ok.ravel() == 1) & ((xy >= 0) & (xy < (w, h))).all(axis=1)
    if valid.sum() < cfg.min_points:
        return None
    old, new = old[valid], new[valid]
    back, ok, _ = cv2.calcOpticalFlowPyrLK(gray, track.gray, new, None, **opts)
    if back is None or ok is None:
        return None
    error = np.linalg.norm((back - old).reshape(-1, 2), axis=1)
    valid = (ok.ravel() == 1) & (error < cfg.max_roundtrip_px)
    if valid.sum() < cfg.min_points:
        return None
    delta = (new[valid] - old[valid]).reshape(-1, 2)
    residual = np.linalg.norm(delta - np.median(delta, axis=0), axis=1)
    keep = residual < cfg.max_residual_px
    if keep.sum() < cfg.min_points:
        return None
    dx, dy = map(float, np.median(delta[keep], axis=0))
    if hypot(dx, dy) > cfg.max_step_px:
        return None
    return new[valid][keep], dx, dy


def _valid_face(d, w, h):
    values = (d.face_x, d.face_y, d.bbox_x, d.bbox_y, d.bbox_w, d.bbox_h)
    if any(v is None or not isfinite(v) for v in values):
        return False
    return (d.face_detected and d.face_count == 1
            and 0 <= d.bbox_x <= d.face_x < d.bbox_x + d.bbox_w <= w
            and 0 <= d.bbox_y <= d.face_y < d.bbox_y + d.bbox_h <= h)


class FaceTracker:
    def __init__(self, config=FaceTrackerConfig()):
        self.config = config
        self._track = None
        self._last_id = None
        self._last_ns = None
        self._serial = 0

    def update(self, frame: Frame, detection: Detection) -> TrackingResult:
        """Consume a paired frame and detection. Invalid pairs break continuity."""
        start = perf_counter_ns()
        fid, now = frame.frame_id, frame.timestamp_ns
        dt = None if self._last_ns is None else (now - self._last_ns) / 1e6
        ordered = self._last_id is None or (fid > self._last_id and dt > 0)
        result = TrackingResult(fid, now, dt if ordered else None)
        # Keep the last accepted time on duplicate/reversed input.
        if ordered:
            self._last_id, self._last_ns = fid, now
        paired = (fid, now) == (detection.frame_id, detection.timestamp_ns)
        if ordered and paired:
            try:
                result = self._step(frame, detection, result)
            except cv2.error:
                result = replace(result, tracking_state="LOST")
        if result.track_id is None:
            self._track = None
        return replace(result, tracking_ms=(perf_counter_ns() - start) / 1e6)

    def _step(self, frame, d, result):
        cfg = self.config
        prev = self._track
        now = frame.timestamp_ns
        if d.detection_status == "AMBIGUOUS" or d.face_count > 1 or len(d.faces) > 1:
            return replace(result, tracking_state="AMBIGUOUS")
        if prev is not None and result.dt_ms > cfg.max_gap_ms:
            return result

        detected = d.detection_status == "DETECTED"
        if not detected:
            if d.detection_status not in ("NO_FACE", "INFERENCE_ERROR"):
                return result
            if prev is None or now - prev.last_detection_ns > cfg.max_flow_only_ms * 1e6:
                return result

        data = frame.jpeg_bytes
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            return result
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or (prev is not None and prev.gray.shape != gray.shape):
            return result
        h, w = gray.shape
        if (d.image_width, d.image_height) != (w, h):
            return result

        if detected:
            if not _valid_face(d, w, h):
                return result
            seeds = _features(gray, d, cfg)
            if seeds is None or len(seeds) < cfg.min_points:
                return result
            if prev is None:
                self._serial += 1
                self._track = _Track(gray, seeds, d.face_x, d.face_y, now)
                return replace(result, tracking_state="DETECTED", tracking_source="YUNET",
                               track_id=self._serial, track_x=d.face_x, track_y=d.face_y,
                               flow_points=len(seeds))

        motion = _flow(prev, gray, cfg)
        if motion is None:
            return result
        points, dx, dy = motion
        x, y = prev.x + dx, prev.y + dy
        if not (0 <= x < w and 0 <= y < h):
            return result

        # Refresh corners only if the propagated center agrees with the box.
        # Never replace the flow estimate with a new detector measurement.
        if detected and not (d.bbox_x <= x < d.bbox_x + d.bbox_w
                             and d.bbox_y <= y < d.bbox_y + d.bbox_h):
            return result
        self._track = _Track(gray, seeds if detected else points, x, y,
                             now if detected else prev.last_detection_ns)
        seconds = result.dt_ms / 1000
        return replace(result, tracking_state="FLOW_TRACKED", tracking_source="OPTICAL_FLOW",
                       track_id=self._serial, track_x=x, track_y=y, flow_points=len(points),
                       displacement_x=dx, displacement_y=dy,
                       velocity_x=dx / seconds, velocity_y=dy / seconds)
