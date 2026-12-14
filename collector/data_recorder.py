"""Single-writer session recorder. Use as a context manager, one instance per run."""
from __future__ import annotations

import csv
import io
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .config import (FaceDetectorConfig, FaceTrackerConfig, KalmanConfig,
                     ReceiverConfig, RecorderConfig)

if TYPE_CHECKING:
    from .face_detector import Detection
    from .face_tracker import TrackingResult
    from .kalman_tracker import KalmanResult
    from .rtp_receiver_ml import Frame, Stats


DETECTION = ("face_detected face_count face_x face_y bbox_x bbox_y bbox_w bbox_h "
             "yunet_confidence yunet_inference_ms detection_status").split()
TRACKING = ("tracking_state tracking_source track_x track_y flow_points displacement_x "
            "displacement_y velocity_x velocity_y tracking_ms").split()
KALMAN = ("kf_pred_x kf_pred_y kf_x kf_y kf_vx kf_vy kf_updated kf_valid "
          "kf_future_x kf_future_y kf_horizon_ms kalman_ms").split()
COLUMNS = (["session_id", "frame_id", "timestamp_ns", "rtp_timestamp", "elapsed_ms",
            "dt_ms", "track_id", "image_width", "image_height", "image_path", "image_saved"]
           + DETECTION + TRACKING + KALMAN + ["queue_wait_ms", "processing_ms", "recording_ms"])


def _csv_line(values):
    # csv.writer maps None to an empty cell. Preserve integer nanoseconds exactly.
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(
        int(v) if isinstance(v, bool) else v for v in values)
    return buf.getvalue().encode("utf-8")


def _json(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_new(path, data):
    """Exclusive creation. Never clean up an existing file after a name collision."""
    stream = path.open("xb")
    try:
        with stream:
            if stream.write(data) != len(data):
                raise OSError("Incomplete file write")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


class DataRecorder:
    """Pass the actual algorithm configs when they differ from the project defaults."""

    def __init__(self, config=RecorderConfig(), *, receiver=ReceiverConfig(),
                 detector=FaceDetectorConfig(), tracker=FaceTrackerConfig(), kalman=KalmanConfig(),
                 source="unspecified"):
        self.config = config
        self.session_id = "session_" + uuid4().hex
        self.directory = Path(config.raw_dir) / self.session_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self._summary_path = self.directory / "summary.json"
        self._horizon = kalman.horizon_ms
        self._started = time.monotonic_ns()
        self._first_ns = self._last_ns = self._last_id = None
        self._closed = False
        self._failed = False
        self._errors = []
        self._counts = dict(frames_recorded=0, images_saved=0, face_detected_frames=0,
                            lost_frames=0, multiple_face_frames=0, valid_kalman_frames=0)
        self.rtp_stats = None
        self.run_summary = {}
        metadata = dict(
            session_id=self.session_id, started_at=datetime.now(timezone.utc).isoformat(),
            camera_mode=config.camera_mode, scenario=config.scenario, notes=config.notes,
            software_version="0.6.0", schema_version="1.0", horizon_ms=self._horizon,
            source=source,
            save_images=config.save_images, sync_every=config.sync_every,
            algorithms=dict(receiver=asdict(receiver), detector=asdict(detector),
                            tracker=asdict(tracker), kalman=asdict(kalman)),
            timing_ms=dict(queue_wait_ms="enqueue to dequeue, supplied by caller",
                           processing_ms="processing start to completion of Kalman, supplied by caller",
                           recording_ms="record entry to CSV preparation, excluding CSV write and sync"),
            future_fields="Kalman forecasts only; no ground truth labels")
        # If the process dies before close(), never present an unfinished session as normal.
        _write_new(self._summary_path, _json(dict(session_id=self.session_id, status="incomplete")))
        (self.directory / "frames").mkdir()
        _write_new(self.directory / "metadata.json", _json(metadata))
        self._csv = (self.directory / "measurements.csv").open("xb", buffering=0)
        try:
            self._append(COLUMNS, sync=True)
        except BaseException:
            self._csv.close()
            raise

    def _append(self, values, sync):
        line = _csv_line(values)
        offset = self._csv.tell()
        try:
            if self._csv.write(line) != len(line):
                raise OSError("Incomplete CSV row")
            if sync:
                os.fsync(self._csv.fileno())
        except BaseException:
            self._csv.truncate(offset)
            raise

    def _validate(self, f, d, t, k, durations):
        key = (f.frame_id, f.timestamp_ns)
        if any((item.frame_id, item.timestamp_ns) != key for item in (d, t, k)):
            raise ValueError("Frame ID or timestamp mismatch")
        if t.track_id != k.track_id or k.kf_horizon_ms != self._horizon:
            raise ValueError("Track ID or prediction horizon mismatch")
        if self._last_id is not None and (f.frame_id <= self._last_id or f.timestamp_ns <= self._last_ns):
            raise ValueError("Duplicate or out-of-order frame")
        if any(v is not None and (not isfinite(v) or v < 0) for v in durations):
            raise ValueError("Durations must be finite and nonnegative")

    def record(self, frame: Frame, detection: Detection, tracking: TrackingResult,
               kalman: KalmanResult, *, queue_wait_ms=None, processing_ms=None):
        """Record one matched tuple. Unknown timings stay blank.

        Supply measured enqueue-to-dequeue and processing-start-to-Kalman-end intervals.
        recording_ms ends before CSV serialization, so the row can contain its own timing.
        An I/O failure stops further recording and is propagated to the caller.
        """
        start = time.perf_counter_ns()
        if self._closed or self._failed:
            raise RuntimeError("Recording is closed or failed")
        try:
            self._validate(frame, detection, tracking, kalman, (queue_wait_ms, processing_ms))
        except ValueError as exc:
            self._errors.append(f"Frame {frame.frame_id}: {exc}")
            raise
        fid, ns = frame.frame_id, frame.timestamp_ns
        elapsed = 0.0 if self._first_ns is None else (ns - self._first_ns) / 1e6
        dt = None if self._last_ns is None else (ns - self._last_ns) / 1e6
        values = [getattr(obj, name) for obj, fields in (
            (detection, DETECTION), (tracking, TRACKING), (kalman, KALMAN)) for name in fields]
        image_path = None
        image_error = None
        try:
            if self.config.save_images:
                relative = f"frames/frame_{fid:08d}.jpg"
                try:
                    _write_new(self.directory / relative, frame.jpeg_bytes)
                    image_path = relative
                except OSError as exc:
                    # Keep the failed frame's measurements if CSV storage is still available.
                    self._errors.append(f"Frame {fid} JPEG: {exc}")
                    image_error = exc
            row = [self.session_id, fid, ns, frame.rtp_timestamp, elapsed, dt, tracking.track_id,
                   detection.image_width, detection.image_height, image_path, image_path is not None,
                   *values, queue_wait_ms, processing_ms]
            row.append((time.perf_counter_ns() - start) / 1e6)
            sync = (self._counts["frames_recorded"] + 1) % self.config.sync_every == 0
            self._append(row, sync or image_error is not None)
        except BaseException as exc:
            self._failed = True
            self._errors.append(f"Frame {fid}: {type(exc).__name__}: {exc}")
            if image_path:
                (self.directory / image_path).unlink(missing_ok=True)
            raise

        if self._first_ns is None:
            self._first_ns = ns
        self._last_id, self._last_ns = fid, ns
        c = self._counts
        c["frames_recorded"] += 1
        c["images_saved"] += int(image_path is not None)
        c["face_detected_frames"] += int(detection.face_detected)
        c["lost_frames"] += int(tracking.tracking_state == "LOST")
        c["multiple_face_frames"] += int(detection.face_count > 1)
        c["valid_kalman_frames"] += int(kalman.kf_valid)
        if image_error is not None:
            self._failed = True
            raise image_error

    def _finalize(self, status, duration):
        summary = dict(session_id=self.session_id, status=status, duration_s=duration,
                       **self._counts, recording_errors=self._errors,
                       average_processed_fps=self._counts["frames_recorded"] / duration if duration else None,
                       rtp_counters=asdict(self.rtp_stats) if self.rtp_stats is not None else None)
        if self.run_summary:
            summary["pipeline"] = self.run_summary
        # Include the final summary itself in the logical byte count.
        base = sum(p.stat().st_size for p in self.directory.rglob("*")
                   if p.is_file() and p != self._summary_path)
        summary["total_bytes"] = base
        while True:
            data = _json(summary)
            if base + len(data) == summary["total_bytes"]:
                break
            summary["total_bytes"] = base + len(data)
        temp = self.directory / "summary.tmp"
        _write_new(temp, data)
        os.replace(temp, self._summary_path)

    def close(self, rtp_stats: Stats | None = None, *, error=None):
        """Close once. A failed final write leaves the incomplete marker intact."""
        if self._closed:
            return
        self._closed = True
        duration = (time.monotonic_ns() - self._started) / 1e9
        if rtp_stats is not None:
            self.rtp_stats = rtp_stats
        if error is not None and not self._failed:
            self._errors.append(f"{type(error).__name__}: {error}")
        status = "error" if self._errors else "normal"
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            status = "interrupted"
        try:
            with self._csv:
                os.fsync(self._csv.fileno())
        except OSError as exc:
            self._errors.append(f"CSV close: {exc}")
            self._finalize("error", duration)
            raise
        self._finalize(status, duration)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close(error=exc)
