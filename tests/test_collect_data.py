"""Offline integration tests. No test opens a network socket."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
import csv
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import collect_data as app
from collector import data_recorder, rtp_receiver_ml as rtp
from collector.config import FaceDetectorConfig, ReceiverConfig
from collector.face_detector import FaceDetector
from collector.face_tracker import FaceTracker
from collector.kalman_tracker import KalmanTracker


def jpeg(dx):
    img = np.full((240, 320, 3), 128, np.uint8)
    img[80:160, 120+dx:200+dx] = np.random.default_rng(43).integers(
        0, 256, (80, 80, 1), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def packets(fid):
    """Split a real JPEG scan into two synthetic RTP/JPEG fragments."""
    data = jpeg((fid - 1) * 2)
    pos, tables = 2, bytearray()
    while True:
        end = pos + 2 + int.from_bytes(data[pos+2:pos+4], "big")
        marker = data[pos+1]
        if marker == 0xDB:
            tables.extend(data[pos+5:end])
        if marker == 0xDA:
            break
        pos = end
    scan = data[end:-2]

    def header(offset, last):
        return (struct.pack("!BBHII", 128, 26 + 128*last, 2*fid + last, fid*3600, 7)
                + offset.to_bytes(4, "big") + bytes([1, 255, 40, 30]))

    return (header(0, 0) + bytes([0, 0, 0, 128]) + tables + scan[:500],
            header(500, 1) + scan[500:])


class PacketSource(rtp.FrameAssembler):
    label = "synthetic_rtp"
    error = None

    def __init__(self, count=1, skip=None):
        super().__init__(ReceiverConfig())
        self.count, self.skip = count, skip
        self.stopped = False

    def start(self):
        self.base = monotonic_ns() - self.count * 40_000_000
        for i in range(1, self.count + 1):
            a, b = packets(i)
            ns = self.base + i * 40_000_000
            self.feed(a, ns-10)
            if i != self.skip:
                self.feed(b, ns)

    def stop(self):
        self.finish()
        self.stopped = True


def prediction(*offsets):
    # Only model output is simulated. The detector still decodes, rescales and validates.
    boxes = [[120+x, 80*4/3, 80, 80*4/3] + [0]*10 + [.92] for x in offsets]
    return 1, np.asarray(boxes) if boxes else None


def read_session(directory):
    with (directory / "measurements.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    meta, summary = [json.loads((directory / name).read_text(encoding="utf-8"))
                     for name in ("metadata.json", "summary.json")]
    return rows, meta, summary


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.out = self.root / "out"
        self.model = self.root / "stub.onnx"
        self.model.write_bytes(b"stub")
        self.args = ["--offline", str(self.root), "--output", str(self.out),
                     "--model", str(self.model), "--max-frames", "1"]
        factory = stack.enter_context(patch("cv2.FaceDetectorYN"))
        self.net = factory.create.return_value
        self.net.detect.return_value = prediction()
        self.socket = stack.enter_context(patch("socket.socket", side_effect=AssertionError("UDP")))
        self.addCleanup(self.socket.assert_not_called)

    def run_source(self, source, *extra):
        args = app.parse_args(self.args + list(extra))
        with patch.object(app, "make_source", return_value=source):
            return app.run(args)

    def summary(self):
        return read_session(next(self.out.iterdir()))[2]

    def test_pipeline(self):
        src = PacketSource(7, skip=3)
        self.net.detect.side_effect = [prediction(), prediction(0), prediction(2),
                                       prediction(), prediction(8, -90), prediction(10)]
        events = []
        def trace(cls, method):
            original = getattr(cls, method)
            def wrapped(obj, frame, *a, **kw):
                if frame.frame_id:
                    events.append((frame.frame_id, cls.__name__))
                return original(obj, frame, *a, **kw)
            return patch.object(cls, method, wrapped)

        with trace(FaceDetector, "detect"), trace(FaceTracker, "update"), \
                trace(KalmanTracker, "update"), trace(app.DataRecorder, "record"):
            path = self.run_source(src, "--max-frames", "5", "--confidence", ".71",
                                   "--scenario", "moving_texture", "--notes", "A6")
        rows, meta, s = read_session(path)
        ids = [1, 2, 4, 5, 6]
        self.assertEqual(events, [(i, cls) for i in ids for cls in
                                 ("FaceDetector", "FaceTracker", "KalmanTracker", "DataRecorder")])
        self.assertEqual([int(r["frame_id"]) for r in rows], ids)
        self.assertEqual([r["track_id"] for r in rows], ["1","1","1","","2"])
        self.assertEqual([r["detection_status"] for r in rows],
                         ["DETECTED","DETECTED","NO_FACE","AMBIGUOUS","DETECTED"])
        self.assertEqual(rows[2]["tracking_state"], "FLOW_TRACKED")
        self.assertEqual(rows[2]["face_x"], "")
        self.assertEqual(float(rows[2]["dt_ms"]), 80)
        self.assertGreater(float(rows[1]["kf_vx"]), 0)
        self.assertEqual(rows[2]["kf_valid"], "1")
        self.assertEqual(rows[2]["kf_updated"], "0")
        self.assertEqual(rows[2]["kf_pred_x"], rows[2]["kf_x"])
        self.assertEqual(rows[3]["kf_future_x"], "")
        self.assertEqual(rows[4]["kf_pred_x"], "")
        for i, row in zip(ids, rows):
            self.assertEqual(int(row["timestamp_ns"]), src.base + i*40_000_000)
            self.assertEqual(int(row["rtp_timestamp"]), i*3600)
            self.assertEqual(row["session_id"], s["session_id"])
            self.assertEqual(float(row["kf_horizon_ms"]), 100.)
            data = (path / row["image_path"]).read_bytes()
            self.assertEqual(cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape, (240,320,3))
        self.assertEqual(meta["session_id"], s["session_id"])
        self.assertEqual(meta["source"], "synthetic_rtp")
        self.assertEqual(meta["camera_mode"], "fixed")
        self.assertEqual(meta["notes"], "A6")
        self.assertEqual(meta["scenario"], "moving_texture")
        self.assertEqual(meta["algorithms"]["detector"]["confidence"], .71)
        self.assertEqual(s["frames_recorded"], s["images_saved"])
        self.assertEqual(s["valid_kalman_frames"], 4)
        self.assertEqual(s["multiple_face_frames"], 1)
        self.assertEqual(s["rtp_counters"]["incomplete"], 1)
        self.assertEqual(s["pipeline"]["stop_reason"], "max_frames")
        self.assertEqual(s["pipeline"]["discarded_on_stop"], 1)
        self.assertTrue(src.stopped and src.frames.empty())
        print("Synthetic RTP:", json.dumps(s))

    def test_exact_timing_boundaries(self):
        src = PacketSource()
        with patch.object(rtp, "time") as clock:
            clock.monotonic_ns.side_effect = [12_000_000, 19_000_000]
            for p in packets(1):
                src.feed(p, 5_000_000)
            frame = src.frames.get_nowait()
        metrics = app.Metrics()
        with app.DataRecorder(app.RecorderConfig(raw_dir=self.out)) as r:
            with patch.object(app, "monotonic_ns", side_effect=[20_000_000, 31_000_000, 35_000_000]):
                app.process(frame, FaceDetector(FaceDetectorConfig(model_path=str(self.model))),
                            FaceTracker(), KalmanTracker(), r, metrics)
        row = read_session(r.directory)[0][0]
        self.assertEqual(float(row["queue_wait_ms"]), 7)
        self.assertEqual(float(row["processing_ms"]), 11)
        self.assertEqual(metrics.total, 15)
        self.assertEqual(metrics.latency, 26)

    def test_overflow_and_shutdown(self):
        src = PacketSource(18)
        _, _, s = read_session(self.run_source(src))
        self.assertEqual(s["rtp_counters"]["dropped"], 2)
        self.assertEqual(s["pipeline"]["discarded_on_stop"], 15)
        self.assertEqual(s["frames_recorded"], 1)

    def test_offline_replay_and_options(self):
        for name in ("b.jpg", "a.jpg"):
            (self.root / name).write_bytes(jpeg(0))
        args = app.parse_args(self.args + ["--no-jpeg", "--max-frames", "4", "--horizon-ms", "125"])
        rows, meta, s = read_session(app.run(args))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["image_saved"], "0")
        self.assertEqual(rows[0]["rtp_timestamp"], "")
        self.assertEqual(meta["horizon_ms"], 125)
        self.assertEqual(meta["algorithms"]["kalman"]["horizon_ms"], 125)
        self.assertEqual(s["pipeline"]["stop_reason"], "offline_end")

    def test_duration_and_status(self):
        output = io.StringIO()
        with redirect_stdout(output):
            directory = self.run_source(PacketSource(1), "--duration", "1.15", "--max-frames", "2")
        s = read_session(directory)[2]
        self.assertEqual(s["pipeline"]["stop_reason"], "duration")
        self.assertEqual(s["frames_recorded"], 1)
        self.assertGreaterEqual(s["duration_s"], 1.14)
        self.assertIn("fifo=0/16", output.getvalue())
        print(output.getvalue().splitlines()[1])

    def test_no_data(self):
        src = PacketSource(0)
        with self.assertRaises(TimeoutError):
            self.run_source(src, "--idle-timeout", ".02")
        self.assertTrue(src.stopped)
        s = self.summary()
        self.assertEqual(s["pipeline"]["stop_reason"], "idle_timeout")
        self.assertEqual(s["status"], "error")
        self.assertEqual(s["frames_recorded"], 0)

    def test_interrupt(self):
        src = PacketSource(2)
        self.net.detect.side_effect = [prediction(), prediction(), KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_source(src, "--max-frames", "2")
        self.assertTrue(src.stopped)
        self.assertEqual(self.summary()["status"], "interrupted")
        self.assertEqual(self.summary()["frames_recorded"], 1)

    def test_write_failure(self):
        original = data_recorder._write_new
        def fail_jpeg(path, data):
            if path.suffix == ".jpg":
                raise OSError("disk full")
            original(path, data)
        src = PacketSource(2)
        with patch.object(data_recorder, "_write_new", fail_jpeg), self.assertRaises(OSError):
            self.run_source(src)
        self.assertTrue(src.stopped)
        self.assertEqual(self.summary()["status"], "error")
        self.assertEqual(self.summary()["images_saved"], 0)

    def test_unexpected_exception(self):
        src = PacketSource()
        with patch.object(FaceTracker, "update", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                self.run_source(src)
        self.assertTrue(src.stopped)
        self.assertEqual(self.summary()["status"], "error")

    def test_mismatched_result(self):
        src = PacketSource()
        original = FaceTracker.update
        def mismatch(*args):
            return replace(original(*args), timestamp_ns=7)
        with patch.object(FaceTracker, "update", mismatch), self.assertRaises(ValueError):
            self.run_source(src)
        self.assertTrue(src.stopped)
        self.assertEqual(self.summary()["frames_recorded"], 0)

    def test_preflight(self):
        src = PacketSource()
        with self.assertRaises(FileNotFoundError):
            self.run_source(src, "--model", str(self.root / "missing"))
        with self.assertRaises(OSError):
            self.run_source(src, "--min-free-mb", "999999999")
        with patch.object(app, "NamedTemporaryFile", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                self.run_source(src)
        self.net.detect.side_effect = cv2.error("bad model")
        with self.assertRaises(RuntimeError):
            self.run_source(src)
        self.assertFalse(list(self.out.iterdir()))
        self.assertFalse(hasattr(src, "base"))

    def test_cli_guard(self):
        with redirect_stderr(io.StringIO()):
            for args in ([], ["--liv"], self.args + ["--live"], self.args + ["--confidence", "nan"],
                         self.args + ["--duration", "-1"], self.args + ["--max-frames", "0"]):
                with self.assertRaises(SystemExit):
                    app.parse_args(args)


class RealYuNetIntegration(unittest.TestCase):
    def test_real_model(self):
        with TemporaryDirectory() as tmp, patch("socket.socket", side_effect=AssertionError("UDP")):
            root = Path(tmp)
            original = Path("datasets/offline/test_frame.jpg")
            photo = original.is_file()
            data = original.read_bytes() if photo else jpeg(0)
            for i in range(2):
                (root / f"{i}.jpg").write_bytes(data)
            args = app.parse_args(["--offline", str(root), "--output", str(root / "out")])
            path = app.run(args)
            rows, meta, s = read_session(path)
            self.assertEqual(s["status"], "normal")
            self.assertEqual(s["frames_recorded"], 2)
            self.assertEqual(s["images_saved"], 2)
            self.assertEqual(meta["source"], "offline_jpeg")
            for row in rows:
                self.assertIn(row["detection_status"], ("NO_FACE", "DETECTED", "AMBIGUOUS"))
                self.assertEqual((path / row["image_path"]).read_bytes(), data)
                self.assertGreater(float(row["yunet_inference_ms"]), 0.)
                print("Real YuNet:", original.name if photo else "synthetic", row["frame_id"],
                      row["detection_status"], row["yunet_confidence"], row["tracking_state"],
                      row["kf_valid"], row["yunet_inference_ms"])
            print("Real replay:", json.dumps(s))
