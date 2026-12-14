"""Offline recorder tests. All session directories live under a temporary root."""
import csv
import errno
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from collector import data_recorder as recorder
from collector.config import KalmanConfig, RecorderConfig
from collector.face_detector import Detection, Face
from collector.face_tracker import TrackingResult
from collector.kalman_tracker import KalmanResult
from collector.rtp_receiver_ml import Frame, Stats


JPEG = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))[1].tobytes()
START = 9_007_199_254_740_993  # Above the exact-integer range of float64.


def sample(i=1, count=1):
    ns = START + (i - 1) * 40_125_000
    frame = Frame(i, ns, 9000 + i, JPEG)
    status = {0: "NO_FACE", 1: "DETECTED", 2: "AMBIGUOUS"}[count]
    face = Face(80.5, 60., 60.5, 40., 40., 40., .95)
    faces = (face, replace(face, face_x=30.5, bbox_x=10.5))[:count]
    d = Detection(i, ns, status, 160, 120, 12.5, faces, face_detected=bool(count),
                  face_count=count, **(vars(face) if count == 1 else {}))
    t = TrackingResult(i, ns, None, "AMBIGUOUS" if count == 2 else "LOST", tracking_ms=.7)
    k = KalmanResult(i, ns, None, 100., kalman_ms=.1)
    if count == 1:
        t = replace(t, track_id=7, tracking_state="DETECTED", tracking_source="YUNET",
                    track_x=80.5, track_y=60., flow_points=18)
        k = replace(k, track_id=7, kf_valid=True, kf_updated=True,
                    kf_x=80.5, kf_y=60., kf_vx=0., kf_vy=0., kf_future_x=80.5, kf_future_y=60.)
    return frame, d, t, k


def rows(r):
    with (r.directory / "measurements.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(r, name="summary"):
    return json.loads((r.directory / (name + ".json")).read_text(encoding="utf-8"))


class RecorderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.config = RecorderConfig(raw_dir=Path(temp.name), scenario="horizontal",
                                     notes="Yatay, sabit kamera \u00f6l\u00e7\u00fcm\u00fc")

    def make(self, **settings):
        r = recorder.DataRecorder(replace(self.config, **settings))
        self.addCleanup(r.close)
        return r

    def test_session(self):
        with self.make() as a, self.make() as b:
            self.assertNotEqual(a.session_id, b.session_id)
            self.assertEqual(a.directory.name, a.session_id)
            self.assertEqual(read_json(a)["status"], "incomplete")
            self.assertEqual({p.name for p in a.directory.iterdir()},
                             {"metadata.json", "measurements.csv", "summary.json", "frames"})

    def test_schema_and_types(self):
        with self.make() as r:
            r.record(*sample(), queue_wait_ms=1.25, processing_ms=16.)
        row, = rows(r)
        self.assertEqual(len(row), 47)
        self.assertEqual(list(row), recorder.COLUMNS)
        self.assertEqual(row["session_id"], r.session_id)
        self.assertEqual(int(row["timestamp_ns"]), START)
        self.assertEqual(int(row["rtp_timestamp"]), 9001)
        self.assertEqual(float(row["face_x"]), 80.5)
        self.assertEqual(row["kf_valid"], "1")
        self.assertEqual(float(row["kf_vx"]), 0.)
        self.assertEqual(float(row["queue_wait_ms"]), 1.25)
        self.assertEqual(float(row["processing_ms"]), 16.)
        self.assertGreaterEqual(float(row["recording_ms"]), 0)
        self.assertFalse(any("target" in name or "label" in name for name in row))

    def test_time_gaps_and_missing_timings(self):
        with self.make() as r:
            for i in (1, 3, 4):
                r.record(*sample(i))
        a, b, c = rows(r)
        self.assertEqual((a["dt_ms"], a["queue_wait_ms"], a["processing_ms"]), ("", "", ""))
        self.assertEqual(float(b["dt_ms"]), 80.25)
        self.assertEqual(float(c["dt_ms"]), 40.125)
        self.assertEqual(float(c["elapsed_ms"]), 120.375)

    def test_mismatches(self):
        with self.make() as r:
            for index in (1, 2, 3):
                for key in ("frame_id", "timestamp_ns"):
                    parts = list(sample())
                    parts[index] = replace(parts[index], **{key: 9})
                    with self.assertRaises(ValueError):
                        r.record(*parts)
            f, d, t, k = sample()
            with self.assertRaises(ValueError):
                r.record(f, d, t, replace(k, track_id=99))
        self.assertFalse(rows(r))
        self.assertFalse(list((r.directory / "frames").iterdir()))

    def test_original_jpeg(self):
        with self.make() as r:
            r.record(*sample(57))
        row, = rows(r)
        self.assertEqual(row["image_path"], "frames/frame_00000057.jpg")
        self.assertEqual((r.directory / row["image_path"]).read_bytes(), JPEG)
        self.assertEqual(row["image_saved"], "1")

    def test_missing_and_lost(self):
        with self.make() as r:
            r.record(*sample(1, 0))
        row, = rows(r)
        self.assertEqual((row["detection_status"], row["tracking_state"]), ("NO_FACE", "LOST"))
        for key in ("track_id", "face_x", "bbox_w", "track_x", "velocity_y", "kf_x", "kf_future_x"):
            self.assertEqual(row[key], "")
        self.assertEqual(row["image_saved"], "1")

    def test_multiple_faces(self):
        with self.make() as r:
            r.record(*sample(1, 2))
        row, = rows(r)
        self.assertEqual((row["tracking_state"], row["face_count"], row["face_x"]),
                         ("AMBIGUOUS", "2", ""))

    def test_duplicates_and_order(self):
        with self.make() as r:
            r.record(*sample(2))
            for i in (2, 1):
                with self.assertRaises(ValueError):
                    r.record(*sample(i))
            with self.assertRaises(ValueError):
                r.record(*(replace(obj, timestamp_ns=START) for obj in sample(3)))
        self.assertEqual(len(rows(r)), 1)
        self.assertEqual(len(read_json(r)["recording_errors"]), 3)

    def test_session_collision(self):
        with patch.object(recorder, "uuid4") as uid:
            uid.return_value.hex = "same"
            with self.make() as r:
                r.record(*sample())
            original = read_json(r)
            with self.assertRaises(FileExistsError):
                self.make()
            self.assertEqual(read_json(r), original)

    def test_image_collision(self):
        with self.make() as r:
            path = r.directory / "frames/frame_00000001.jpg"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                r.record(*sample())
            self.assertEqual(path.read_bytes(), b"existing")
        self.assertEqual(rows(r)[0]["image_saved"], "0")

    def test_metadata(self):
        with recorder.DataRecorder(self.config, kalman=KalmanConfig(horizon_ms=125)) as r:
            m = read_json(r, "metadata")
            self.assertEqual(m["horizon_ms"], 125)
            self.assertEqual(m["notes"], self.config.notes)
            self.assertEqual(m["camera_mode"], "fixed")
            self.assertEqual(m["scenario"], "horizontal")
            self.assertEqual(m["algorithms"]["detector"]["confidence"], .65)
            self.assertEqual(m["algorithms"]["kalman"]["horizon_ms"], 125)
            for key in ("schema_version", "software_version", "started_at"):
                self.assertTrue(m[key])
            with self.assertRaises(ValueError):
                r.record(*sample())

    def test_summary(self):
        with self.make() as r:
            for i, count in enumerate((1, 0, 2), 1):
                r.record(*sample(i, count))
            r.close(Stats(received=4, completed=3, incomplete=1))
        s = read_json(r)
        self.assertEqual(s["status"], "normal")
        self.assertEqual(s["rtp_counters"]["incomplete"], 1)
        self.assertEqual(s["frames_recorded"], 3)
        self.assertEqual(s["images_saved"], 3)
        self.assertEqual(s["face_detected_frames"], 2)
        self.assertEqual(s["multiple_face_frames"], 1)
        self.assertEqual(s["lost_frames"], 1)
        self.assertEqual(s["valid_kalman_frames"], 1)
        self.assertAlmostEqual(s["average_processed_fps"], 3 / s["duration_s"])
        self.assertEqual(s["total_bytes"], sum(p.stat().st_size for p in r.directory.rglob("*")
                                              if p.is_file()))

    def test_images_disabled(self):
        with self.make(save_images=False) as r:
            r.record(*sample())
        row, = rows(r)
        self.assertEqual((row["image_path"], row["image_saved"]), ("", "0"))
        self.assertFalse(list((r.directory / "frames").iterdir()))
        self.assertIsNone(read_json(r)["rtp_counters"])

    def test_full_disk_during_jpeg(self):
        with self.make() as r:
            with patch.object(os, "fsync", side_effect=[OSError(errno.ENOSPC, "full"), None]):
                with self.assertRaises(OSError):
                    r.record(*sample())
            with self.assertRaises(RuntimeError):
                r.record(*sample(2))
        self.assertFalse(list((r.directory / "frames").iterdir()))
        self.assertEqual(rows(r)[0]["image_saved"], "0")
        self.assertEqual(read_json(r)["status"], "error")
        self.assertEqual(read_json(r)["images_saved"], 0)

    def test_csv_failure_rollback(self):
        with self.make(sync_every=1) as r:
            r.record(*sample())
            with patch.object(os, "fsync", side_effect=[None, OSError(errno.ENOSPC, "full")]):
                with self.assertRaises(OSError):
                    r.record(*sample(2))
        self.assertEqual(len(rows(r)), 1)
        self.assertFalse((r.directory / "frames/frame_00000002.jpg").exists())
        self.assertEqual(read_json(r)["status"], "error")

    def test_periodic_sync(self):
        with self.make(save_images=False, sync_every=2) as r:
            with patch.object(os, "fsync", wraps=os.fsync) as sync:
                r.record(*sample())
                sync.assert_not_called()
                r.record(*sample(2))
                sync.assert_called_once()
            self.assertEqual(len(rows(r)), 2)

    def test_interrupt(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.make() as r:
                r.record(*sample())
                raise KeyboardInterrupt
        self.assertTrue(r._csv.closed)
        self.assertEqual(read_json(r)["status"], "interrupted")
        self.assertEqual(len(rows(r)), 1)

    def test_unwritable_summary(self):
        r = self.make()
        with patch.object(recorder, "_write_new", side_effect=OSError(errno.ENOSPC, "full")):
            with self.assertRaises(OSError):
                r.close()
        self.assertTrue(r._csv.closed)
        self.assertEqual(read_json(r)["status"], "incomplete")

    def test_safe_close(self):
        r = self.make()
        r.close()
        r.close()
        self.assertTrue(r._csv.closed)
        self.assertEqual(read_json(r)["frames_recorded"], 0)
        with self.assertRaises(RuntimeError):
            r.record(*sample())
