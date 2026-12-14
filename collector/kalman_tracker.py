"""Causal constant-velocity filter. One KalmanTracker per recording session."""
from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter_ns

import cv2
import numpy as np

from .config import KalmanConfig
from .face_detector import Detection
from .face_tracker import TrackingResult
from .rtp_receiver_ml import Frame


@dataclass(frozen=True)
class KalmanResult:
    frame_id: int
    timestamp_ns: int
    track_id: int | None
    kf_horizon_ms: float
    kf_pred_x: float | None = None
    kf_pred_y: float | None = None
    kf_x: float | None = None
    kf_y: float | None = None
    kf_vx: float | None = None
    kf_vy: float | None = None
    kf_updated: bool = False
    kf_valid: bool = False
    kf_future_x: float | None = None
    kf_future_y: float | None = None
    kalman_ms: float = 0.0


def _inside(x, y, size):
    return x is not None and y is not None and 0 <= x < size[0] and 0 <= y < size[1]


def _initialize(x, y, cfg):
    kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
    kf.measurementMatrix = np.eye(2, 4)
    kf.measurementNoiseCov = np.eye(2) * cfg.measurement_variance
    kf.errorCovPost = np.diag(np.asarray(cfg.initial_covariance, dtype=float))
    kf.statePost = np.array([[x], [y], [0.], [0.]], dtype=float)
    return kf


def _predict(kf, dt, intensity):
    # Integrate independent continuous white acceleration on the two axes.
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0], [0, 1, 0, dt],
        [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    a, b = dt**3 / 3, dt**2 / 2
    kf.processNoiseCov = intensity * np.array([
        [a, 0, b, 0], [0, a, 0, b],
        [b, 0, dt, 0], [0, b, 0, dt]])
    return kf.predict().ravel()


class KalmanTracker:
    def __init__(self, config=KalmanConfig()):
        self.config = config
        self._kf = None
        self._last_frame = None
        self._last_measurement_ns = None
        self._track_id = None
        self._size = None

    def update(self, frame: Frame, detection: Detection, tracking: TrackingResult) -> KalmanResult:
        """Tracking provides continuity only. YuNet is the sole position sensor."""
        start = perf_counter_ns()
        key = (frame.frame_id, frame.timestamp_ns)
        paired = all((item.frame_id, item.timestamp_ns) == key for item in (detection, tracking))
        result = KalmanResult(*key, tracking.track_id if paired else None, self.config.horizon_ms)
        last = self._last_frame
        ordered = last is None or (key[0] > last[0] and key[1] > last[1])
        if ordered:
            self._last_frame = key
        if paired and ordered and tracking.track_id is not None and tracking.tracking_state in (
                "DETECTED", "FLOW_TRACKED"):
            dt_ns = 0 if last is None else key[1] - last[1]
            result = self._step(result, detection, dt_ns)
        if not result.kf_valid:
            self._kf = None
        return replace(result, kalman_ms=(perf_counter_ns() - start) / 1e6)

    def _step(self, result, d, dt_ns):
        cfg = self.config
        size = (d.image_width, d.image_height)
        if not all(v and v > 0 for v in size) or d.face_count > 1 or len(d.faces) > 1:
            return result
        measured = d.detection_status == "DETECTED"
        if measured:
            if not d.face_detected or d.face_count != 1 or not _inside(d.face_x, d.face_y, size):
                return result
        elif d.detection_status not in ("NO_FACE", "INFERENCE_ERROR") or d.face_count:
            return result

        now = result.timestamp_ns
        # Restarts never inherit velocities or covariance from an earlier segment.
        restart = (self._kf is None or self._track_id != result.track_id
                   or self._size != size or dt_ns > cfg.max_gap_ms * 1e6)
        if restart:
            if not measured:
                return result
            self._kf = _initialize(d.face_x, d.face_y, cfg)
            self._track_id, self._size = result.track_id, size
        else:
            if not measured and now - self._last_measurement_ns > cfg.max_prediction_ms * 1e6:
                return result
            prior = _predict(self._kf, dt_ns / 1e9, cfg.acceleration_psd)
            px, py = map(float, prior[:2])
            if _inside(px, py, size):
                result = replace(result, kf_pred_x=px, kf_pred_y=py)
            if measured:
                self._kf.correct(np.array([[d.face_x], [d.face_y]], dtype=float))

        if measured:
            self._last_measurement_ns = now
        x, y, vx, vy = map(float, self._kf.statePost.ravel())
        if not _inside(x, y, size) or not (isfinite(vx) and isfinite(vy)):
            return result

        # A second predict() would advance OpenCV's state and covariance.
        horizon = cfg.horizon_ms / 1000
        fx, fy = x + horizon * vx, y + horizon * vy
        if not _inside(fx, fy, size):
            fx = fy = None
        return replace(result, kf_x=x, kf_y=y, kf_vx=vx, kf_vy=vy,
                       kf_updated=measured, kf_valid=True, kf_future_x=fx, kf_future_y=fy)
