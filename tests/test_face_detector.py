"""Offline YuNet tests. Geometry fixtures are synthetic model outputs."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from collector.config import FaceDetectorConfig
from collector.face_detector import FaceDetector
from collector.rtp_receiver_ml import Frame


def row(x, y, w, h):
    return [x, y, w, h] + [0] * 10 + [0.91]


JPEG = cv2.imencode(".jpg", np.zeros((240, 640, 3), np.uint8))[1].tobytes()
FRAME = Frame(37, 987654321012345, 42, JPEG)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        with patch("cv2.FaceDetectorYN") as factory:
            self.model = factory.create.return_value
            self.detector = FaceDetector(FaceDetectorConfig(model_path=__file__, input_size=(320, 160)))
            self.assertEqual(factory.create.call_args.args[2:4], ((320, 160), 0.65))

    def measure(self, *rows):
        self.model.detect.return_value = (1, np.array(rows) if rows else None)
        return self.detector.detect(FRAME)

    def test_center_and_scale(self):
        d = self.measure(row(10, 20, 31, 41))
        self.assertEqual(self.model.detect.call_args.args[0].shape, (160, 320, 3))
        self.assertEqual((d.image_width, d.image_height), (640, 240))
        self.assertEqual((d.bbox_x, d.bbox_y, d.bbox_w, d.bbox_h), (20, 30, 62, 61.5))
        self.assertEqual((d.face_x, d.face_y), (51, 60.75))
        self.assertEqual(d.yunet_confidence, 0.91)
        self.assertEqual(d.detection_status, "DETECTED")

    def test_clipping(self):
        d = self.measure(row(-10, 140, 40, 40))
        self.assertEqual((d.face_x, d.face_y), (30, 225))

    def test_identity_and_no_face(self):
        d = self.measure()
        self.assertEqual((d.frame_id, d.timestamp_ns), (FRAME.frame_id, FRAME.timestamp_ns))
        self.assertEqual((d.detection_status, d.face_count, d.face_detected), ("NO_FACE", 0, False))
        self.assertIsNone(d.face_x)
        self.assertIsNone(d.bbox_w)

    def test_ambiguous(self):
        d = self.measure(row(10, 10, 10, 10), row(100, 20, 30, 30))
        self.assertEqual((d.detection_status, d.face_count, d.face_detected), ("AMBIGUOUS", 2, True))
        self.assertEqual([f.face_x for f in d.faces], [30, 230])
        self.assertIsNone(d.face_x)
        self.assertIsNone(d.yunet_confidence)

    def test_invalid_jpeg(self):
        for data in (b"", b"bad", bytes.fromhex("ffd800ffd9")):
            d = self.detector.detect(Frame(2, 3, 4, data))
            self.assertEqual(d.detection_status, "INVALID_JPEG")
            self.assertIsNone(d.image_width)
        self.model.detect.assert_not_called()

    def test_missing_model(self):
        d = FaceDetector(FaceDetectorConfig(model_path="")).detect(FRAME)
        self.assertEqual(d.detection_status, "MODEL_MISSING")

    def test_load_failure(self):
        with patch("cv2.FaceDetectorYN") as factory:
            factory.create.side_effect = cv2.error("broken")
            d = FaceDetector(FaceDetectorConfig(model_path=__file__)).detect(FRAME)
            self.assertEqual(d.detection_status, "MODEL_ERROR")

    def test_inference_failure(self):
        self.model.detect.side_effect = cv2.error("failed")
        d = self.detector.detect(FRAME)
        self.assertEqual(d.detection_status, "INFERENCE_ERROR")
        self.assertIsNone(d.face_y)


class RealModelTest(unittest.TestCase):
    def test_blank_image(self):
        d = FaceDetector().detect(FRAME)
        self.assertEqual(d.detection_status, "NO_FACE", d.error)
        self.assertGreaterEqual(d.yunet_inference_ms, 0)
        print(f"Synthetic black JPEG: {d.detection_status}, {d.yunet_inference_ms:.3f} ms")
