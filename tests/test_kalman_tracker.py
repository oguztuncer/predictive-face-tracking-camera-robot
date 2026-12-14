"""Offline Kalman tests: synthetic pixel measurements, no camera or image decoding."""
from dataclasses import replace
import unittest

import numpy as np

from collector.config import KalmanConfig
from collector.face_detector import Detection, Face
from collector.face_tracker import TrackingResult
from collector.kalman_tracker import KalmanTracker
from collector.rtp_receiver_ml import Frame


def sample(i, ms, xy=(200., 300.), track_id=1):
    ns = 9_000_000_000_000 + round(ms * 1e6)
    frame = Frame(i, ns, i, b"")
    detection = Detection(i, ns, "NO_FACE", 1280, 720)
    if xy is not None:
        x, y = map(float, xy)
        face = Face(x, y, x-20, y-20, 40., 40., 0.9)
        detection = replace(detection, detection_status="DETECTED", face_detected=True,
                            face_count=1, faces=(face,), **vars(face))
    # Deliberately different from the measurement. Never use this as a second sensor.
    tracking = TrackingResult(i, ns, None, "FLOW_TRACKED", "OPTICAL_FLOW", track_id,
                              track_x=11., track_y=12., velocity_x=-500., velocity_y=90.)
    return frame, detection, tracking


class KalmanTests(unittest.TestCase):
    def setUp(self):
        self.k = KalmanTracker()

    def step(self, *args, **kwargs):
        return self.k.update(*sample(*args, **kwargs))

    def assert_invalid(self, r):
        self.assertFalse(r.kf_valid)
        self.assertFalse(r.kf_updated)
        for value in (r.kf_x, r.kf_y, r.kf_vx, r.kf_vy, r.kf_future_x, r.kf_future_y):
            self.assertIsNone(value)

    def test_initialize(self):
        f, d, t = sample(1, 0)
        r = self.k.update(f, d, replace(t, tracking_state="DETECTED", tracking_source="YUNET"))
        self.assertTrue(r.kf_valid and r.kf_updated)
        self.assertIsNone(r.kf_pred_x)
        self.assertEqual((r.kf_x, r.kf_y, r.kf_vx, r.kf_vy), (200, 300, 0, 0))

    def test_stationary(self):
        for i in range(25):
            r = self.step(i, 42*i)
            self.assertEqual((r.kf_x, r.kf_y, r.kf_vx, r.kf_vy), (200, 300, 0, 0))

    def motion(self, vx, vy):
        for i in range(101):
            xy = (200 + vx*i*.04, 300 + vy*i*.04)
            r = self.step(i, i*40, xy)
        np.testing.assert_allclose([r.kf_x, r.kf_y], xy, atol=0.05)
        np.testing.assert_allclose([r.kf_vx, r.kf_vy], [vx, vy], atol=0.05)
        return r

    def test_horizontal(self):
        self.motion(70, 0)

    def test_vertical(self):
        self.motion(0, -45)

    def test_diagonal(self):
        self.motion(46, 32)

    def test_horizon_100ms(self):
        r = self.motion(50, -40)
        self.assertEqual(r.kf_horizon_ms, 100)
        np.testing.assert_allclose([r.kf_future_x, r.kf_future_y], [405, 136], atol=.05)

    def test_variable_dt(self):
        self.step(1, 0)
        prev = self.step(2, 50, (205, 303))
        for i, ms in enumerate((7.125, 85, 110, 27.5), 3):
            now = prev.timestamp_ns + round(ms*1e6)
            r = self.step(i, (now - 9_000_000_000_000)/1e6, None)
            self.assertAlmostEqual(r.kf_pred_x, prev.kf_x + prev.kf_vx * ms/1000)
            self.assertAlmostEqual(r.kf_pred_y, prev.kf_y + prev.kf_vy * ms/1000)
            prev = r

    def test_single_correction_and_prior(self):
        self.k = KalmanTracker(KalmanConfig(acceleration_psd=0, measurement_variance=4,
                                            initial_covariance=(9, 9, 100, 100)))
        self.step(1, 0)
        args = sample(2, 100, (214, 300))
        r = self.k.update(*args)
        self.assertEqual(r.kf_pred_x, 200)
        # Pxx = 9 + .1^2 * 100 = 10; Kx = 10 / (10 + 4).
        self.assertAlmostEqual(r.kf_x, 210)
        self.assertEqual(args, sample(2, 100, (214, 300)))

    def test_prediction_only(self):
        self.assert_invalid(self.step(1, 0, None))
        self.step(2, 40)
        self.step(3, 80, (210, 310))
        r = self.step(4, 120, None)
        self.assertTrue(r.kf_valid and not r.kf_updated)
        self.assertEqual((r.kf_x, r.kf_y), (r.kf_pred_x, r.kf_pred_y))
        self.assertTrue(self.step(5, 160).kf_updated)

    def test_expiry(self):
        self.k = KalmanTracker(KalmanConfig(max_prediction_ms=80))
        self.step(1, 0)
        self.assertTrue(self.step(2, 80, None).kf_valid)
        self.assert_invalid(self.step(3, 81, None))
        self.assertIsNone(self.step(4, 110).kf_pred_x)

    def test_change_id(self):
        self.step(1, 0)
        self.step(2, 40, (210, 310))
        r = self.step(3, 80, (500, 100), track_id=2)
        self.assertEqual((r.track_id, r.kf_x, r.kf_vx, r.kf_pred_x), (2, 500, 0, None))

    def test_gap(self):
        self.step(1, 0)
        self.assert_invalid(self.step(2, 151, None))
        self.step(3, 200)
        self.assertIsNone(self.step(4, 400).kf_pred_x)

    def test_ambiguous(self):
        self.step(1, 0)
        f, d, t = sample(2, 40)
        self.assert_invalid(self.k.update(f, replace(d, detection_status="AMBIGUOUS", face_count=2), t))
        self.assert_invalid(self.step(3, 80, None))

    def test_lost(self):
        self.step(1, 0)
        f, d, t = sample(2, 40)
        self.assert_invalid(self.k.update(f, d, replace(t, tracking_state="LOST", track_id=None)))
        self.assert_invalid(self.step(3, 80, None))

    def test_future_is_read_only(self):
        other = KalmanTracker(KalmanConfig(horizon_ms=250))
        for i in range(25):
            args = sample(i, i*35, None if i == 12 else (200+i, 300-i))
            a, b = self.k.update(*args), other.update(*args)
            self.assertEqual((a.kf_pred_x, a.kf_pred_y, a.kf_x, a.kf_y, a.kf_vx, a.kf_vy),
                             (b.kf_pred_x, b.kf_pred_y, b.kf_x, b.kf_y, b.kf_vx, b.kf_vy))
            np.testing.assert_array_equal(self.k._kf.statePost.ravel(),
                                          [a.kf_x, a.kf_y, a.kf_vx, a.kf_vy])
            self.assertAlmostEqual(b.kf_future_x, b.kf_x + .25*b.kf_vx)
        self.assertNotEqual(a.kf_future_x, b.kf_future_x)

    def test_pairing_and_order(self):
        f, d, t = sample(10, 5)
        r = self.k.update(f, d, t)
        self.assertEqual((r.frame_id, r.timestamp_ns), (f.frame_id, f.timestamp_ns))
        self.assertGreaterEqual(r.kalman_ms, 0)
        self.assert_invalid(self.k.update(f, d, t))
        self.assert_invalid(self.step(11, 4))
        f, d, t = sample(12, 20)
        self.assert_invalid(self.k.update(f, replace(d, timestamp_ns=2), t))
        f, d, t = sample(13, 40)
        self.assert_invalid(self.k.update(f, d, replace(t, frame_id=12)))

    def test_invalid_position(self):
        self.assert_invalid(self.step(1, 0, (np.nan, 100)))
        self.assert_invalid(self.step(2, 40, (1280, 55)))

    def test_invalid_config(self):
        for kwargs in (dict(acceleration_psd=-1), dict(horizon_ms=0),
                       dict(initial_covariance=(1, 2)), dict(measurement_variance=0)):
            with self.assertRaises(ValueError):
                KalmanConfig(**kwargs)


def metrics(errors):
    """Coordinate-wise MAE and RMSE, pooled over all x and y errors in pixels."""
    errors = np.asarray(errors)
    return np.mean(np.abs(errors)), np.sqrt(np.mean(errors**2))


def experiment(trajectory, times, noise):
    k = KalmanTracker()
    errors = {name: [] for name in ("raw", "filtered", "hold100", "velocity100", "kf100")}
    previous = None
    for i, ms in enumerate(times):
        t = ms / 1000
        truth = trajectory(t)
        z = truth + noise[i]
        r = k.update(*sample(i, ms, z))
        if i >= 20:  # same warm-up and evaluation frames for every estimator
            velocity = (z - previous) / ((ms - times[i-1]) / 1000)
            future = trajectory(t + .1)  # analytical truth, used only for scoring
            errors["raw"].append(z - truth)
            errors["filtered"].append([r.kf_x, r.kf_y] - truth)
            errors["hold100"].append(z - future)
            errors["velocity100"].append(z + .1*velocity - future)
            errors["kf100"].append([r.kf_future_x, r.kf_future_y] - future)
        previous = z
    return errors


class SyntheticBenchmark(unittest.TestCase):
    def test_noisy_measurements_and_forecasts(self):
        rng = np.random.default_rng(43)
        trajectories = {
            "stationary": lambda t: np.array([500., 300.]),
            "linear": lambda t: np.array([200 + 65*t, 500 - 32*t]),
            "turning": lambda t: np.array([500 + 100*np.sin(1.5*t), 300 + 55*np.cos(2*t)]),
        }
        pooled = {}
        for name, path in trajectories.items():
            times = np.cumsum(rng.integers(25, 56, size=260))
            errors = experiment(path, times, rng.normal(0., 3., (260, 2)))
            for method, values in errors.items():
                self.assertEqual(len(values), 240)
                self.assertTrue(np.isfinite(values).all())
                pooled.setdefault(method, []).extend(values)
            self.report(name, errors)
            if name in ("stationary", "linear"):
                self.assertTrue(all(a < b for a, b in zip(metrics(errors["filtered"]),
                                                         metrics(errors["raw"]))))
        self.report("pooled", pooled)

    @staticmethod
    def report(name, errors):
        print(name, "MAE/RMSE (px)", " ".join(
            f"{method}={mae:.4f}/{rmse:.4f}" for method, values in errors.items()
            for mae, rmse in [metrics(values)]))
