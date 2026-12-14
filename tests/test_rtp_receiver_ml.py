"""Offline tests. Run from camera_robot_ml with python -m unittest discover -s tests -v."""
import struct
import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import cv2
import numpy as np

from collector.config import ReceiverConfig
from collector.rtp_receiver_ml import FrameAssembler, RtpReceiver


# Generate a real 4:2:0 JPEG and split it into two RTP fragments.
image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
encoded = cv2.imencode(".jpg", image)[1]
raw = encoded.tobytes()
pos = 2
tables = bytearray()
while True:
    marker = raw[pos + 1]
    end = pos + 2 + int.from_bytes(raw[pos + 2:pos + 4], "big")
    if marker == 0xDB:
        tables.extend(raw[pos + 5:end])
    if marker == 0xDA:
        scan = raw[end:-2]
        break
    pos = end


def packets(ts):
    def header(last, off):
        return (struct.pack("!BBHII", 128, 26 + 128 * last, last, ts, 42)
                + off.to_bytes(4, "big") + bytes([1, 255, 4, 4]))
    first = header(0, 0) + bytes([0, 0, 0, 128]) + tables + scan[:10]
    return first, header(1, 10) + scan[10:]


def send(receiver, ts):
    a, b = packets(ts)
    receiver.feed(a, ts * 100)
    receiver.feed(b, ts * 100 + 7)


class TestReceiver(unittest.TestCase):
    def test_frame(self):
        r = FrameAssembler()
        send(r, 55)
        f = r.frames.get_nowait()
        self.assertEqual((f.frame_id, f.timestamp_ns, f.rtp_timestamp), (1, 5507, 55))
        self.assertEqual(f.jpeg_bytes[-len(scan)-2:-2], scan)
        decoded = cv2.imdecode(np.frombuffer(f.jpeg_bytes, np.uint8), 1)
        np.testing.assert_array_equal(decoded, cv2.imdecode(encoded, 1))
        with self.assertRaises(FrozenInstanceError):
            f.frame_id = 9

    def test_fifo_drop_newest(self):
        r = FrameAssembler(ReceiverConfig(queue_capacity=2))
        for ts in (10, 20, 30):
            send(r, ts)
        self.assertEqual(r.frames.get_nowait().rtp_timestamp, 10)
        send(r, 40)
        self.assertEqual([r.frames.get_nowait().frame_id for _ in range(2)], [2, 4])
        s = r.stats
        self.assertEqual((s.received, s.completed, s.dropped), (4, 4, 1))

    def test_timeout_and_late_fragment(self):
        r = FrameAssembler()
        a, b = packets(3)
        r.feed(a, 0)
        r.feed(b, 250_000_000)
        self.assertEqual(r.stats.incomplete, 1)
        self.assertEqual(r.stats.rejected_packets, 1)
        self.assertTrue(r.frames.empty())

    def test_bad_offset_and_recovery(self):
        r = FrameAssembler()
        a, b = packets(1)
        r.feed(a, 1)
        r.feed(b[:15] + bytes([11]) + b[16:], 2)
        send(r, 2)
        self.assertEqual(r.frames.get_nowait().frame_id, 2)
        self.assertEqual(r.stats.incomplete, 1)

    def test_invalid(self):
        r = FrameAssembler(ReceiverConfig(max_scan_bytes=12))
        r.feed(b"bad", 0)
        r.feed(packets(1)[0][:30], 1)
        send(r, 2)
        self.assertEqual(r.stats.invalid, 2)
        self.assertEqual(r.stats.rejected_packets, 1)
        self.assertTrue(r.frames.empty())
        with self.assertRaises(ValueError):
            ReceiverConfig(queue_capacity=0)

    def test_wrong_timestamp(self):
        r = FrameAssembler()
        r.feed(packets(1)[0], 1)
        r.feed(packets(2)[1], 2)
        r.finish()
        self.assertTrue(r.frames.empty())
        self.assertEqual(r.stats.incomplete, 1)

    @patch("socket.socket")
    def test_lifecycle(self, factory):
        sock = factory.return_value
        sock.recvfrom.side_effect = TimeoutError
        r = RtpReceiver()
        r.stop()
        r.start()
        try:
            with self.assertRaises(RuntimeError):
                r.start()
        finally:
            r.stop()
        r.stop()
        sock.__exit__.assert_called_once()
        sock.bind.side_effect = OSError("busy")
        with self.assertRaises(OSError):
            r.start()
        sock.close.assert_called_once()
