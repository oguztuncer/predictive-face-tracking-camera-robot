"""Single-source RTP/JPEG receiver. Importing this module opens no sockets."""
import socket
import struct
import threading
import time
from dataclasses import dataclass, field, replace
from queue import Full, Queue

import cv2
import numpy as np

from .config import ReceiverConfig


@dataclass(frozen=True, slots=True)
class Frame:
    frame_id: int
    timestamp_ns: int  # Arrival of final packet, before decoding
    rtp_timestamp: int | None  # absent for offline JPEG replay
    jpeg_bytes: bytes
    enqueued_ns: int | None = field(default=None, compare=False)
    dequeued_ns: int | None = field(default=None, compare=False)


class FrameQueue(Queue):
    """Timestamp both operations under Queue's mutex, after any blocking wait."""

    def _put(self, frame):
        super()._put(replace(frame, enqueued_ns=time.monotonic_ns(), dequeued_ns=None))

    def _get(self):
        frame = super()._get()
        return replace(frame, dequeued_ns=time.monotonic_ns())


@dataclass
class Stats:
    received: int = 0  # Recognizable frame starts (offset zero)
    completed: int = 0  # Decodable frames, including queue drops
    invalid: int = 0
    incomplete: int = 0
    dropped: int = 0  # Queue full only
    rejected_packets: int = 0


def _segment(marker, data):
    return bytes([255, marker]) + struct.pack("!H", len(data) + 2) + data


def _standard_dht():
    # Extract standard Huffman tables once from a synthetic JPEG.
    ok, buf = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8),
                           [cv2.IMWRITE_JPEG_OPTIMIZE, 0])
    if not ok:
        raise RuntimeError("JPEG encoder unavailable")
    data = buf.tobytes()
    pos = 2
    tables = []
    while pos + 4 <= len(data) and data[pos + 1] != 0xDA:
        size = int.from_bytes(data[pos + 2:pos + 4], "big")
        if data[pos + 1] == 0xC4:
            tables.append(data[pos:pos + size + 2])
        pos += size + 2
    if not tables:
        raise RuntimeError("Missing standard JPEG tables")
    return b"".join(tables)


_DHT = _standard_dht()


def _jpeg(tables, kind, width, height, scan):
    # Rebuild only JPEG headers. Keep the original compressed scan unchanged.
    sof = struct.pack("!BHHB", 8, height, width, 3)
    sof += bytes([1, 0x22 if kind else 0x21, 0, 2, 17, 1, 3, 17, 1])
    quant = bytes([0]) + tables[:64] + bytes([1]) + tables[64:]
    sos = bytes([3, 1, 0, 2, 17, 3, 17, 0, 63, 0])
    return (bytes.fromhex("ffd8") + _segment(0xDB, quant) + _segment(0xC0, sof)
            + _DHT + _segment(0xDA, sos) + bytes(scan) + bytes.fromhex("ffd9"))


class FrameAssembler:
    """One producer. Accept ordered fragments of the robot's RTP/JPEG profile."""

    def __init__(self, config=ReceiverConfig()):
        self.config = config
        self.frames = FrameQueue(maxsize=config.queue_capacity)
        self._stats = Stats()
        self._key = None
        self._lock = threading.Lock()

    @property
    def stats(self):
        with self._lock:
            return replace(self._stats)

    def _discard(self):
        if self._key is not None:
            self._stats.incomplete += 1
            self._key = None

    def expire(self, now_ns=None):
        with self._lock:
            self._expire(time.monotonic_ns() if now_ns is None else now_ns)

    def _expire(self, now):
        if self._key is not None and now - self._start >= self.config.frame_timeout_ms * 1_000_000:
            self._discard()

    def finish(self):
        with self._lock:
            self._discard()

    def feed(self, packet, arrival_ns):
        with self._lock:
            self._expire(arrival_ns)
            self._parse(packet, arrival_ns)

    def _parse(self, p, now):
        stats = self._stats
        if len(p) < 20 or p[0] != 0x80 or p[1] & 127 != 26:
            stats.rejected_packets += 1
            return
        ts, ssrc = struct.unpack_from("!II", p, 4)
        offset = int.from_bytes(p[13:16], "big")
        kind, q, w, h = p[16:20]
        key = (ssrc, ts, kind, q, w, h)
        start = 20
        if offset == 0:
            self._discard()
            stats.received += 1
            if (kind not in (0, 1) or q != 255 or not w or not h
                    or p[20:24] != bytes([0, 0, 0, 128]) or len(p) <= 152):
                stats.invalid += 1
                return
            self._key = key
            self._start = now
            self._tables = p[24:152]
            self._scan = bytearray()
            start = 152
        elif self._key != key:
            stats.rejected_packets += 1
            return

        if offset != len(self._scan):
            stats.rejected_packets += 1
            self._discard()
            return
        if len(p) <= start or offset + len(p) - start > self.config.max_scan_bytes:
            stats.invalid += 1
            self._key = None
            return
        self._scan.extend(p[start:])
        if not p[1] & 128:
            return

        self._key = None
        jpeg = _jpeg(self._tables, kind, w * 8, h * 8, self._scan)
        try:
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            decoded = None
        if decoded is None or decoded.shape[:2] != (h * 8, w * 8):
            stats.invalid += 1
            return
        stats.completed += 1
        frame = Frame(stats.received, now, ts, jpeg)
        try:
            self.frames.put_nowait(frame)
        except Full:
            # Drop newest. Never overwrite queued records or reuse their IDs.
            stats.dropped += 1


class RtpReceiver(FrameAssembler):
    """Explicit lifecycle. Stop before restarting. Pending frames remain available."""

    def __init__(self, config=ReceiverConfig()):
        super().__init__(config)
        self._stop = threading.Event()
        self._lifecycle = threading.Lock()
        self._thread = None
        self.error = None

    def start(self):
        with self._lifecycle:
            if self._thread is not None:
                raise RuntimeError("Call stop before starting again")
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.settimeout(0.05)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 512 * 1024)
                sock.bind((self.config.bind_ip, self.config.port))
                self._stop.clear()
                self.error = None
                worker = threading.Thread(target=self._run, args=(sock,), name="rtp-ml")
                worker.start()
                self._thread = worker
            except BaseException:
                sock.close()
                raise

    def _run(self, sock):
        try:
            with sock:
                while not self._stop.is_set():
                    try:
                        data, addr = sock.recvfrom(65535)
                    except socket.timeout:
                        self.expire()
                        continue
                    now = time.monotonic_ns()
                    if addr[0] == self.config.source_ip:
                        self.feed(data, now)
                    else:
                        self.expire(now)
        except Exception as exc:
            self.error = exc
        finally:
            self.finish()

    def stop(self):
        with self._lifecycle:
            if self._thread is not None:
                self._stop.set()
                self._thread.join()
                self._thread = None
                if self.error is not None:
                    raise RuntimeError("RTP receiver failed") from self.error
