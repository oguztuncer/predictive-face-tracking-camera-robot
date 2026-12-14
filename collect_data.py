"""Fixed-camera collector. Only --live can start a UDP receiver."""
import argparse
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from queue import Empty
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import monotonic_ns

from collector.config import (FaceDetectorConfig, FaceTrackerConfig, KalmanConfig,
                              ReceiverConfig, RecorderConfig)
from collector.data_recorder import DataRecorder


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Explicitly enable live UDP input")
    mode.add_argument("--offline", type=Path, metavar="PATH", help="JPEG file or directory")
    parser.add_argument("--duration", type=float, help="Session limit in seconds")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--idle-timeout", type=float, default=10., help="Seconds without a frame")
    parser.add_argument("--scenario", default="unspecified")
    parser.add_argument("--notes", default="")
    parser.add_argument("--output", type=Path, default=RecorderConfig().raw_dir)
    parser.add_argument("--jpeg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--model", type=Path, default=Path(FaceDetectorConfig().model_path))
    parser.add_argument("--confidence", type=float, default=FaceDetectorConfig().confidence)
    parser.add_argument("--horizon-ms", type=float, default=KalmanConfig().horizon_ms)
    parser.add_argument("--min-free-mb", type=int, default=100, help="Startup reserve in MiB")
    args = parser.parse_args(argv)
    for key in ("duration", "max_frames", "idle_timeout", "horizon_ms", "min_free_mb"):
        value = getattr(args, key)
        if value is not None and (not isfinite(value) or value <= 0):
            parser.error(f"{key} must be finite and positive")
    if not 0 <= args.confidence <= 1:
        parser.error("confidence must be between 0 and 1")
    return args


def preflight(args):
    if not args.model.is_file():
        raise FileNotFoundError(f"Missing YuNet model: {args.model}")
    args.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output).free < args.min_free_mb * 1024**2:
        raise OSError("Insufficient free disk space")
    with NamedTemporaryFile(dir=args.output) as probe:
        probe.write(b"ok")
        probe.flush()


def warmup(detector):
    """Check model loading and inference before opening a session or socket."""
    import cv2
    import numpy as np
    from collector.rtp_receiver_ml import Frame

    image = np.zeros((320, 320, 3), np.uint8)
    ok, data = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("JPEG warm-up failed")
    result = detector.detect(Frame(0, monotonic_ns(), None, data.tobytes()))
    if result.detection_status not in ("DETECTED", "NO_FACE", "AMBIGUOUS"):
        raise RuntimeError(f"YuNet warm-up: {result.detection_status} {result.error}")


class Replay:
    """Feed unmodified JPEGs on demand. Their timestamps describe replay time."""
    error = None
    stats = None
    label = "offline_jpeg"

    def __init__(self, path, config):
        from collector.rtp_receiver_ml import FrameQueue

        files = sorted(path.iterdir()) if path.is_dir() else [path]
        files = [p for p in files if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")]
        if not files:
            raise ValueError(f"No JPEG input: {path}")
        self.files = iter(enumerate(files, 1))
        self.frames = FrameQueue(maxsize=config.queue_capacity)

    def start(self):
        pass

    def feed_next(self):
        from collector.rtp_receiver_ml import Frame

        item = next(self.files, None)
        if item is None:
            return False
        fid, path = item
        jpeg = path.read_bytes()
        self.frames.put_nowait(Frame(fid, monotonic_ns(), None, jpeg))
        return True

    def stop(self):
        pass


def make_source(args, config):
    if args.live:
        from collector.rtp_receiver_ml import RtpReceiver
        return RtpReceiver(config)
    return Replay(args.offline, config)


def checked(frame, result):
    if (frame.frame_id, frame.timestamp_ns) != (result.frame_id, result.timestamp_ns):
        raise ValueError(f"Frame mismatch at {type(result).__name__}")
    return result


@dataclass
class Metrics:
    count: int = 0
    faces: int = 0
    wait: float = 0.
    processing: float = 0.
    total: float = 0.
    latency: float = 0.
    expired: int = 0

    def report(self, reason, pending):
        def mean(value):
            return value / self.count if self.count else None

        return dict(stop_reason=reason, discarded_on_stop=pending + self.expired, timed_frames=self.count,
                    mean_queue_wait_ms=mean(self.wait), mean_processing_ms=mean(self.processing),
                    mean_processing_recording_ms=mean(self.total),
                    mean_receiver_to_processing_end_ms=mean(self.latency))

    def display(self, elapsed, source):
        stats = source.stats
        dropped = stats.dropped if stats is not None else 0
        q = source.frames
        avg = f"{self.processing/self.count:.2f}" if self.count else "-"
        print(f"{elapsed:.1f}s | frames={self.count} face={self.faces} "
              f"fps={self.count/elapsed:.2f} fifo={q.qsize()}/{q.maxsize} "
              f"dropped={dropped} processing_ms={avg}", flush=True)


def process(frame, detector, tracker, kalman, recorder, metrics):
    start = monotonic_ns()
    detection = checked(frame, detector.detect(frame))
    tracking = checked(frame, tracker.update(frame, detection))
    estimate = checked(frame, kalman.update(frame, detection, tracking))
    end = monotonic_ns()
    wait = (frame.dequeued_ns - frame.enqueued_ns) / 1e6
    processing = (end - start) / 1e6
    recorder.record(frame, detection, tracking, estimate,
                    queue_wait_ms=wait, processing_ms=processing)
    metrics.total += (monotonic_ns() - start) / 1e6
    metrics.wait += wait
    metrics.processing += processing
    metrics.latency += (end - frame.timestamp_ns) / 1e6
    metrics.count += 1
    metrics.faces += int(detection.face_detected)


def consume(args, source, detector, tracker, kalman, recorder, metrics):
    start = monotonic_ns()
    deadline = start + args.duration * 1e9 if args.duration else None
    next_status = start + 1_000_000_000
    idle_ns = args.idle_timeout * 1e9
    idle_start = start
    while True:
        now = monotonic_ns()
        if now >= next_status:
            metrics.display((now - start) / 1e9, source)
            next_status = now + 1_000_000_000
        if source.error is not None:
            raise RuntimeError("RTP worker failed") from source.error
        if args.max_frames and metrics.count >= args.max_frames:
            return "max_frames"
        if deadline is not None and now >= deadline:
            return "duration"
        if isinstance(source, Replay) and not source.feed_next():
            return "offline_end"
        wait = min(100_000_000, idle_start + idle_ns - now, next_status - now)
        if deadline is not None:
            wait = min(wait, deadline - now)
        try:
            frame = source.frames.get(timeout=max(0, wait / 1e9))
        except Empty:
            if monotonic_ns() - idle_start >= idle_ns:
                raise TimeoutError("No complete frame within the idle timeout")
            continue
        try:
            if deadline is not None and frame.dequeued_ns >= deadline:
                metrics.expired += 1
                return "duration"
            process(frame, detector, tracker, kalman, recorder, metrics)
        finally:
            source.frames.task_done()
        idle_start = monotonic_ns()


def run(args):
    preflight(args)
    from collector.face_detector import FaceDetector
    from collector.face_tracker import FaceTracker
    from collector.kalman_tracker import KalmanTracker

    rx = ReceiverConfig()
    det = FaceDetectorConfig(model_path=str(args.model.resolve()), confidence=args.confidence)
    tr = FaceTrackerConfig()
    kf = KalmanConfig(horizon_ms=args.horizon_ms)
    rec = RecorderConfig(raw_dir=args.output, save_images=args.jpeg, camera_mode="fixed",
                         scenario=args.scenario, notes=args.notes)
    source = make_source(args, rx)
    detector = FaceDetector(det)
    warmup(detector)
    tracker, kalman = FaceTracker(tr), KalmanTracker(kf)
    metrics = Metrics()
    reason = "error"
    with DataRecorder(rec, receiver=rx, detector=det, tracker=tr, kalman=kf,
                      source="live_rtp" if args.live else source.label) as recorder:
        print(f"Session: {recorder.directory}", flush=True)
        try:
            source.start()
            reason = consume(args, source, detector, tracker, kalman, recorder, metrics)
        except KeyboardInterrupt:
            reason = "interrupted"
            raise
        except TimeoutError:
            reason = "idle_timeout"
            raise
        finally:
            try:
                source.stop()
            except Exception:
                reason = "error"
                raise
            finally:
                recorder.rtp_stats = source.stats
                pending = source.frames.qsize()
                for _ in range(pending):
                    source.frames.get_nowait()
                    source.frames.task_done()
                recorder.run_summary = metrics.report(reason, pending)
    print(f"Stop: {reason}, frames={metrics.count}, pending_discarded={pending + metrics.expired}")
    return recorder.directory


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
