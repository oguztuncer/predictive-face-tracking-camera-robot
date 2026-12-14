"""Real LK on translated JPEG textures. Only the detector measurements are simulated."""
from dataclasses import replace
from math import hypot
import unittest

import cv2
import numpy as np

from collector.config import FaceTrackerConfig
from collector.face_detector import Detection, Face
from collector.face_tracker import FaceTracker
from collector.rtp_receiver_ml import Frame


TEXTURE = np.random.default_rng(43).integers(0, 256, (80, 80), dtype=np.uint8)


def sample(fid, ms, dx=0, dy=0, status="DETECTED", blank=False):
    image = np.full((240, 320), 128, np.uint8)
    if not blank:
        image[80+dy:160+dy, 120+dx:200+dx] = TEXTURE
    jpeg = cv2.imencode(".jpg", image)[1].tobytes()
    ns = 9_000_000_000_000 + round(ms * 1e6)
    frame = Frame(fid, ns, fid, jpeg)
    detection = Detection(fid, ns, status, 320, 240)
    face = Face(160+dx, 120+dy, 120+dx, 80+dy, 80, 80, 0.93)
    if status == "DETECTED":
        detection = replace(detection, face_detected=True, face_count=1, faces=(face,),
                            **vars(face))
    elif status == "AMBIGUOUS":
        other = Face(60, 120, 20, 80, 80, 80, 0.98)
        detection = replace(detection, face_detected=True, face_count=2, faces=(face, other))
    return frame, detection


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = FaceTracker()

    def step(self, *args, **kwargs):
        return self.tracker.update(*sample(*args, **kwargs))

    def assert_lost(self, result):
        self.assertEqual(result.tracking_state, "LOST")
        for field in ("track_id", "track_x", "track_y", "velocity_x", "velocity_y",
                      "displacement_x", "displacement_y"):
            self.assertIsNone(getattr(result, field))

    def test_start(self):
        r = self.step(1, 0)
        self.assertEqual((r.tracking_state, r.tracking_source), ("DETECTED", "YUNET"))
        self.assertEqual((r.track_x, r.track_y), (160, 120))
        self.assertGreaterEqual(r.flow_points, 5)
        self.assertIsNone(r.velocity_x)
        self.assertIsNone(r.dt_ms)

    def check_motion(self, dx, dy, ms):
        first = self.step(1, 0)
        r = self.step(2, ms, dx, dy)
        self.assertEqual(r.track_id, first.track_id)
        self.assertEqual(r.tracking_source, "OPTICAL_FLOW")
        error = hypot(r.displacement_x - dx, r.displacement_y - dy)
        print(f"LK ({dx},{dy}) dt={r.dt_ms} ms: ({r.displacement_x:.6f},"
              f"{r.displacement_y:.6f}) error={error:.6f} px "
              f"velocity=({r.velocity_x:.3f},{r.velocity_y:.3f}) px/s points={r.flow_points}")
        self.assertLess(error, 0.2)
        self.assertEqual(r.dt_ms, ms)
        self.assertAlmostEqual(r.velocity_x, r.displacement_x * 1000 / ms)
        self.assertAlmostEqual(r.velocity_y, r.displacement_y * 1000 / ms)

    def test_horizontal(self):
        self.check_motion(7, 0, 40)

    def test_vertical(self):
        self.check_motion(0, -5, 62.5)

    def test_diagonal(self):
        self.check_motion(-6, 4, 33.25)

    def test_variable_velocity_and_skipped_id(self):
        self.step(1, 0)
        a = self.step(2, 20, 4)
        b = self.step(5, 100, 8)
        self.assertAlmostEqual(a.velocity_x, 200, delta=2)
        self.assertAlmostEqual(b.velocity_x, 50, delta=2)

    def test_detection_dropout_expires(self):
        self.tracker = FaceTracker(FaceTrackerConfig(max_flow_only_ms=80))
        self.step(1, 0)
        for i, status in enumerate(("NO_FACE", "INFERENCE_ERROR"), 1):
            r = self.step(i+1, i*40, i*3, status=status)
            self.assertEqual(r.tracking_state, "FLOW_TRACKED")
            self.assertAlmostEqual(r.track_x, 160+i*3, delta=0.2)
        self.assert_lost(self.step(4, 81, 7, status="NO_FACE"))

    def test_not_enough_points(self):
        self.assert_lost(self.step(1, 0, blank=True))

    def test_unreliable_flow(self):
        self.step(1, 0)
        self.assert_lost(self.step(2, 40, status="NO_FACE", blank=True))

    def test_ambiguity(self):
        first = self.step(1, 0)
        r = self.step(2, 40, status="AMBIGUOUS")
        self.assertEqual(r.tracking_state, "AMBIGUOUS")
        self.assertIsNone(r.track_id)
        self.assertIsNone(r.track_x)
        self.assertNotEqual(first.track_id, self.step(3, 80).track_id)

    def test_reacquisition(self):
        first = self.step(1, 0)
        self.assert_lost(self.step(2, 40, blank=True))
        r = self.step(3, 80)
        self.assertGreater(r.track_id, first.track_id)
        self.assertIsNone(r.velocity_x)

    def test_long_gap(self):
        self.step(1, 0)
        r = self.step(2, 151)
        self.assert_lost(r)
        self.assertEqual(r.dt_ms, 151)
        self.assert_lost(self.step(3, 180, status="NO_FACE"))

    def test_identity_and_separate_measurements(self):
        self.step(1, 0)
        f, d = sample(2, 47, 5)
        biased = replace(d, face_x=169, bbox_x=129,
                         faces=(replace(d.faces[0], face_x=169, bbox_x=129),))
        r = self.tracker.update(f, biased)
        self.assertEqual((r.frame_id, r.timestamp_ns), (f.frame_id, f.timestamp_ns))
        self.assertGreaterEqual(r.tracking_ms, 0)
        self.assertAlmostEqual(r.track_x, 165, delta=0.2)
        self.assertEqual(biased.face_x, 169)

    def test_mismatched_pairs(self):
        f, d = sample(1, 0)
        self.assert_lost(self.tracker.update(f, replace(d, timestamp_ns=1)))
        f, d = sample(2, 40)
        self.assert_lost(self.tracker.update(f, replace(d, frame_id=3)))

    def test_bad_jpeg(self):
        self.step(1, 0)
        f, d = sample(2, 40)
        self.assert_lost(self.tracker.update(replace(f, jpeg_bytes=b"broken"), d))
        self.assert_lost(self.step(3, 80, status="NO_FACE"))

    def test_order(self):
        self.step(2, 50)
        for fid, ms in ((1, 60), (2, 60), (3, 50), (3, 40)):
            r = self.step(fid, ms)
            self.assert_lost(r)
            self.assertIsNone(r.dt_ms)
        self.assert_lost(self.step(4, 70, status="NO_FACE"))
