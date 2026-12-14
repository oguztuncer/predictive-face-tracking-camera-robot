"""Per-frame CPU YuNet inference. No tracking or target selection."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .config import FaceDetectorConfig
from .rtp_receiver_ml import Frame


@dataclass(frozen=True)
class Face:
    face_x: float
    face_y: float
    bbox_x: float
    bbox_y: float
    bbox_w: float
    bbox_h: float
    yunet_confidence: float


@dataclass(frozen=True)
class Detection:
    frame_id: int
    timestamp_ns: int
    detection_status: str
    image_width: int | None = None
    image_height: int | None = None
    yunet_inference_ms: float | None = None
    faces: tuple[Face, ...] = ()
    error: str | None = None
    face_detected: bool = False
    face_count: int = 0
    face_x: float | None = None
    face_y: float | None = None
    bbox_x: float | None = None
    bbox_y: float | None = None
    bbox_w: float | None = None
    bbox_h: float | None = None
    yunet_confidence: float | None = None


def _scale_face(row, sx, sy, width, height):
    """Clip continuous box edges before computing the visible center."""
    x, y, w, h = map(float, row[:4])
    left, top = max(0., x * sx), max(0., y * sy)
    right, bottom = min(width, (x + w) * sx), min(height, (y + h) * sy)
    if right <= left or bottom <= top:
        return None
    return Face((left + right) / 2, (top + bottom) / 2, left, top,
                right - left, bottom - top, float(row[-1]))


class FaceDetector:
    def __init__(self, config=FaceDetectorConfig()):
        self.config = config
        self._model = None
        self._load_error = None
        try:
            if not Path(config.model_path).is_file():
                self._load_error = ("MODEL_MISSING", str(config.model_path))
                return
            self._model = cv2.FaceDetectorYN.create(
                str(config.model_path), "", config.input_size, config.confidence,
                0.3, 5000, cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
            if self._model is None:
                raise RuntimeError("YuNet initialization failed")
        except (cv2.error, OSError, RuntimeError, AttributeError) as exc:
            self._load_error = ("MODEL_ERROR", str(exc))

    def detect(self, frame: Frame) -> Detection:
        identity = (frame.frame_id, frame.timestamp_ns)
        data = frame.jpeg_bytes
        if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
            return Detection(*identity, "INVALID_JPEG")
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            return Detection(*identity, "INVALID_JPEG", error=str(exc))
        if image is None:
            return Detection(*identity, "INVALID_JPEG")

        height, width = image.shape[:2]
        if self._load_error:
            status, message = self._load_error
            return Detection(*identity, status, width, height, error=message)

        iw, ih = self.config.input_size
        try:
            resized = cv2.resize(image, (iw, ih))
            start = perf_counter_ns()
            _, rows = self._model.detect(resized)
            elapsed = (perf_counter_ns() - start) / 1e6
            faces = []
            if rows is not None:
                for row in rows:
                    if len(row) < 15 or not np.isfinite(row).all():
                        raise ValueError("Invalid YuNet output")
                    face = _scale_face(row, width / iw, height / ih, width, height)
                    if face is not None:
                        faces.append(face)
        except (cv2.error, RuntimeError, ValueError, TypeError, OverflowError) as exc:
            return Detection(*identity, "INFERENCE_ERROR", width, height, error=str(exc))

        # Only a unique detection can populate the scalar measurement fields.
        count = len(faces)
        status = "NO_FACE" if not count else "DETECTED" if count == 1 else "AMBIGUOUS"
        fields = asdict(faces[0]) if count == 1 else {}
        return Detection(*identity, status, width, height, elapsed, tuple(faces),
                         face_detected=bool(count), face_count=count, **fields)
