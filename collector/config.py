"""Collector settings for the fixed-camera experiment."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class ReceiverConfig:
    bind_ip: str = "127.0.0.1"
    port: int = 5004
    source_ip: str = "127.0.0.1"
    queue_capacity: int = 16
    frame_timeout_ms: int = 250
    max_scan_bytes: int = 512 * 1024

    def __post_init__(self):
        if min(self.queue_capacity, self.frame_timeout_ms, self.max_scan_bytes) <= 0:
            raise ValueError("Capacity, timeout and scan limit must be positive")


@dataclass(frozen=True)
class FaceDetectorConfig:
    model_path: str = "models/face_detection_yunet_2023mar.onnx"
    input_size: tuple[int, int] = (320, 320)  # width, height
    confidence: float = 0.65

    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        if len(self.input_size) != 2 or any(type(n) is not int or n <= 0 for n in self.input_size):
            raise ValueError("Expected positive integer width and height")


@dataclass(frozen=True)
class FaceTrackerConfig:
    max_gap_ms: float = 150
    max_flow_only_ms: float = 350
    min_points: int = 5
    max_points: int = 40
    max_roundtrip_px: float = 1.5
    max_residual_px: float = 4
    max_step_px: float = 100

    def __post_init__(self):
        if not (type(self.min_points) is type(self.max_points) is int
                and 1 <= self.min_points <= self.max_points):
            raise ValueError("Expected 1 <= min_points <= max_points")
        limits = (self.max_gap_ms, self.max_roundtrip_px, self.max_residual_px, self.max_step_px)
        if any(not isfinite(v) or v <= 0 for v in limits):
            raise ValueError("Gap and distance limits must be finite and positive")
        if not isfinite(self.max_flow_only_ms) or self.max_flow_only_ms < 0:
            raise ValueError("Flow-only duration must be finite and nonnegative")


@dataclass(frozen=True)
class KalmanConfig:
    measurement_variance: float = 9.0  # px^2 per coordinate
    acceleration_psd: float = 100.0  # white acceleration intensity, px^2/s^3
    initial_covariance: tuple[float, ...] = (16., 16., 400., 400.)  # diagonal
    max_prediction_ms: float = 350.0  # since last YuNet measurement
    max_gap_ms: float = 150.0  # between consecutive frames
    horizon_ms: float = 100.0

    def __post_init__(self):
        positive = (self.measurement_variance, self.max_gap_ms, self.horizon_ms)
        if any(not isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Measurement variance, frame gap and horizon must be positive")
        if len(self.initial_covariance) != 4 or any(
                not isfinite(v) or v < 0 for v in self.initial_covariance):
            raise ValueError("Expected four finite nonnegative initial variances")
        if any(not isfinite(v) or v < 0 for v in (self.acceleration_psd, self.max_prediction_ms)):
            raise ValueError("Process noise and prediction duration must be finite and nonnegative")


@dataclass(frozen=True)
class RecorderConfig:
    raw_dir: Path = Path(__file__).resolve().parents[1] / "datasets" / "raw"
    save_images: bool = True
    sync_every: int = 25  # CSV rows between fsync calls
    camera_mode: str = "fixed"
    scenario: str = "unspecified"
    notes: str = ""

    def __post_init__(self):
        if self.camera_mode not in ("fixed", "moving"):
            raise ValueError("Expected fixed or moving camera")
        if type(self.sync_every) is not int or self.sync_every < 1:
            raise ValueError("sync_every must be a positive integer")
