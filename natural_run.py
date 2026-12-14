"""One fixed-camera run on the Pi. Only --live opens the RTP socket."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from queue import Empty
import re
import shutil
import signal
import time

import collect_data as app
from collector.face_detector import FaceDetector
from collector.face_tracker import FaceTracker
from collector.kalman_tracker import KalmanTracker
from collector.rtp_receiver_ml import Stats

BASE = Path(__file__).resolve().parent / "datasets" / "natural"
SCENARIO = "natural_desktop_activity"
SECOND = 1_000_000_000
LIMIT = 3600 * SECOND
PART = 300 * SECOND
IDLE = 10 * SECOND
MAX_RETRIES = 2
MAX_TEMP = 78
MIN_MB = 1024


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def health(path):
    temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    free = shutil.disk_usage(path).free // 2**20
    link = Path("/sys/class/net/wlan0/operstate").read_text().strip()
    if not 0 < temp < MAX_TEMP or free < MIN_MB:
        raise RuntimeError(f"Safety stop: {temp} C, {free} MiB free")
    return dict(cpu_c=temp, free_mib=free, wlan0=link)


def lock(stream):
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def delta(current, previous):
    return Stats(**{k: v - getattr(previous, k) for k, v in asdict(current).items()})


class Run:
    def __init__(self, path):
        self.path = path
        self.state = dict(recording_run_id=path.name, scenario=SCENARIO, status="starting",
                          segment_s=300, limit_s=3600, segments=[], retries=0,
                          max_temp_c=MAX_TEMP, min_free_mib=MIN_MB)
        self.args = app.parse_args(["--live", "--scenario", SCENARIO, "--jpeg",
                                    "--confidence", "0.65", "--horizon-ms", "100",
                                    "--min-free-mb", "3072", "--output", str(path)])
        self.rx = app.ReceiverConfig()
        self.det = app.FaceDetectorConfig(model_path=str(self.args.model),
                                          confidence=self.args.confidence)
        self.tr = app.FaceTrackerConfig()
        self.kf = app.KalmanConfig(horizon_ms=self.args.horizon_ms)
        self.source = app.make_source(self.args, self.rx)
        self.detector = FaceDetector(self.det)
        self.tracker = FaceTracker(self.tr)
        self.kalman = KalmanTracker(self.kf)
        self.previous = Stats()
        self.rec = None
        self.total = 0
        self.stop = False
        self.started = None

    def log(self, event, **info):
        entry = dict(time=utc(), event=event, **info)
        with (self.path / "recording.log").open("a", encoding="utf-8") as f:
            print(json.dumps(entry), file=f)

    def publish(self):
        save(self.path / "run.json", self.state)

    def open_part(self, number):
        notes = f"recording_run_id={self.path.name} segment={number} fixed camera, isolated servos"
        cfg = app.RecorderConfig(raw_dir=self.path, save_images=True, camera_mode="fixed",
                                 scenario=SCENARIO, notes=notes)
        self.metrics = app.Metrics()
        self.rec = app.DataRecorder(cfg, receiver=self.rx, detector=self.det, tracker=self.tr,
                                    kalman=self.kf, source="live_rtp")
        self.number = number
        self.state["active"] = self.rec.session_id
        self.log("open", segment=number, session=self.rec.session_id)
        self.publish()

    def close_part(self, reason, error=None):
        rec, self.rec = self.rec, None
        if rec is None:
            return
        stats = self.source.stats
        pending = 0 if reason == "rotate" else self.source.frames.qsize()
        rec.run_summary = self.metrics.report(reason, pending)
        rec.close(delta(stats, self.previous), error=error)
        self.previous = stats
        self.state["segments"].append(dict(number=self.number, session_id=rec.session_id,
                                           frames=self.metrics.count, reason=reason))
        self.state["active"] = None
        self.log("closed", **self.state["segments"][-1])
        self.publish()

    def request_stop(self, *_):
        self.stop = True

    def capture(self):
        self.started = time.monotonic_ns()
        end = self.started + LIMIT
        self.state.update(started_at=utc(), start_ns=self.started, status="recording")
        self.source.start()
        self.open_part(1)
        last = check = report = self.started
        retry_at = last + IDLE
        while True:
            now = time.monotonic_ns()
            if now >= end:
                return "duration"
            if self.stop or (self.path / "STOP").exists():
                return "user_stop"
            if self.source.error:
                raise RuntimeError("RTP worker failed") from self.source.error
            if now >= check:
                snapshot = health(self.path)
                check = now + 2 * SECOND
                if now >= report or snapshot["wlan0"] != "up":
                    self.state.update(frames=self.total, elapsed_s=(now-self.started)/SECOND,
                                      last_frame_age_s=(now-last)/SECOND, **snapshot)
                    self.log("health", **snapshot, frames=self.total, age_s=(now-last)/SECOND,
                             rtp=asdict(self.source.stats))
                    self.publish()
                    report = now + 15 * SECOND
            # Restart the same receiver only on RTP silence. NO_FACE is a valid frame.
            if now >= retry_at and self.source.frames.empty():
                if self.state["retries"] >= MAX_RETRIES:
                    raise TimeoutError("RTP silence, retry budget exhausted")
                self.source.stop()
                self.state["retries"] += 1
                self.log("retry", attempt=self.state["retries"])
                try:
                    self.source.start()
                except OSError as exc:
                    self.log("bind_failure", error=str(exc))
                    if exc.errno != 99:  # EADDRNOTAVAIL while wlan0 is down
                        raise
                retry_at = time.monotonic_ns() + IDLE
                continue
            try:
                frame = self.source.frames.get(timeout=min(0.1, (end-now)/SECOND))
            except Empty:
                continue
            try:
                # Only rotate files. Keep the same receiver, LK and Kalman state.
                if time.monotonic_ns() >= end or self.stop:
                    self.metrics.expired += 1
                    return "user_stop" if self.stop else "duration"
                number = 1 + (frame.timestamp_ns - self.started) // PART
                if number != self.number:
                    self.close_part("rotate")
                    self.open_part(number)
                if time.monotonic_ns() >= end:
                    self.metrics.expired += 1
                    return "duration"
                app.process(frame, self.detector, self.tracker, self.kalman, self.rec, self.metrics)
                last = frame.timestamp_ns
                retry_at = last + IDLE
                self.total += 1
                if self.total == 1:
                    self.state.update(frames=1, first_frame_ns=last)
                    self.log("first_frame", timestamp_ns=last)
                    self.publish()
                self.state["last_frame_ns"] = last
            finally:
                self.source.frames.task_done()

    def run(self):
        signal.signal(signal.SIGINT, self.request_stop)
        signal.signal(signal.SIGTERM, self.request_stop)
        reason, failure = "error", None
        try:
            app.preflight(self.args)
            app.warmup(self.detector)
            self.log("ready", **health(self.path))
            reason = self.capture()
        except Exception as exc:
            failure = exc
        finally:
            stopped = time.monotonic_ns()
            if self.started is not None:
                self.state["elapsed_s"] = (stopped-self.started)/SECOND
            try:
                self.source.stop()
            except Exception as exc:
                failure = failure or exc
            try:
                self.close_part("error" if failure else reason, failure)
            except Exception as exc:
                failure = failure or exc
            self.state.update(status="error" if failure else reason, finished_at=utc(),
                              frames=self.total, rtp=asdict(self.source.stats),
                              error=repr(failure) if failure else None)
            self.log("end", status=self.state["status"], error=self.state["error"], frames=self.total)
            self.publish()
        if failure:
            raise failure


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--live", required=True, metavar="RUN_ID")
    name = parser.parse_args().live
    if not re.fullmatch("run_[a-f0-9]{32}", name):
        parser.error("Invalid run id")
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / ".capture.lock").open("a") as guard:
        lock(guard)
        path = BASE / name
        path.mkdir()
        Run(path).run()


if __name__ == "__main__":
    main()
