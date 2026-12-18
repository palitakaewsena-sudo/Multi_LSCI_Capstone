"""Arduino Uno 120 Hz Multimodal Sync serial protocol client (sync_120hz_8ms_exp.ino)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

SYNC_BYTE_1 = 0xAA
SYNC_BYTE_2 = 0x55
PACKET_SIZE = 8

CMD_START = bytes([0x01])
CMD_STOP = bytes([0x02])
CMD_CAM_OK = bytes([0x03])
CMD_CAM_ERR = bytes([0x04])


@dataclass
class ArduinoPacket:
    frame_id_16: int
    channel_id: int
    ir: int
    hr: int
    spo2: int
    timestamp: float


def parse_arduino_packets(buf: bytearray, now_fn=time.perf_counter) -> list[ArduinoPacket]:
    """Decode all complete 8-byte 0xAA 0x55 packets from a mutable byte buffer in-place.

    Packet format (from sync_120hz_8ms_exp.ino):
      [0] 0xAA  [1] 0x55  [2] frm_hi  [3] frm_lo  [4] channel(0..3)  [5] IR  [6] HR  [7] SpO2
    """
    packets: list[ArduinoPacket] = []
    while len(buf) >= PACKET_SIZE:
        if buf[0] != SYNC_BYTE_1 or buf[1] != SYNC_BYTE_2:
            # Resync to next 0xAA byte
            try:
                next_aa = buf.index(SYNC_BYTE_1, 1)
                del buf[:next_aa]
            except ValueError:
                buf.clear()
                break
            continue

        frm = (buf[2] << 8) | buf[3]
        ch = buf[4]
        ir = buf[5]
        hr = buf[6]
        spo2 = buf[7]
        del buf[:PACKET_SIZE]

        if ch <= 3:
            packets.append(
                ArduinoPacket(
                    frame_id_16=frm,
                    channel_id=ch,
                    ir=ir,
                    hr=hr,
                    spo2=spo2,
                    timestamp=now_fn(),
                )
            )
    return packets


def list_serial_ports() -> list[tuple[str, str]]:
    """Return list of (device, description) for available COM ports."""
    try:
        from serial.tools import list_ports

        return [(p.device, p.description) for p in list_ports.comports()]
    except Exception:
        return []


def auto_detect_arduino_port() -> Optional[str]:
    """Best-effort COM port selection preferring Arduino / CH340 / USB Serial devices."""
    ports = list_serial_ports()
    for dev, desc in ports:
        low = desc.lower()
        if any(tok in low for tok in ("arduino", "ch340", "usb serial", "ttyacm", "uno")):
            return dev
    return ports[0][0] if ports else None


class ArduinoSyncClient:
    """Thread-safe serial client for sync_120hz_8ms_exp.ino with cancellable handshake & fault tracking."""

    def __init__(
        self,
        port: Optional[str] = None,
        baud_rate: int = 115200,
        handshake_timeout_s: float = 5.0,
        on_error: Optional[Callable[[str], None]] = None,
        serial_factory: Optional[Callable[..., object]] = None,
    ):
        self.port = port
        self.baud_rate = baud_rate
        self.handshake_timeout_s = handshake_timeout_s
        self._on_error = on_error
        self._serial_factory = serial_factory
        self._ser = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._packets: deque[ArduinoPacket] = deque(maxlen=4096)
        self._packets_by_id: dict[int, ArduinoPacket] = {}
        self._id_order: deque[int] = deque()
        self._max_index_size: int = 512
        self._latest: Optional[ArduinoPacket] = None
        self._error: Optional[str] = None
        self.connected_port: Optional[str] = None

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._error

    def cancel(self) -> None:
        """Request immediate cancellation of an ongoing connect() or reader loop."""
        self._stop_event.set()

    def connect(self, stop_event: Optional[threading.Event] = None) -> str:
        self._stop_event.clear()
        with self._lock:
            self._error = None

        def _is_cancelled() -> bool:
            return self._stop_event.is_set() or (stop_event is not None and stop_event.is_set())

        if _is_cancelled():
            raise InterruptedError("Arduino connection cancelled.")

        if self._serial_factory is None:
            import serial

            serial_ctor = serial.Serial
        else:
            serial_ctor = self._serial_factory

        target = self.port or auto_detect_arduino_port()
        if not target:
            raise RuntimeError("No Arduino COM port detected.")

        if _is_cancelled():
            raise InterruptedError("Arduino connection cancelled.")

        # Short read/write timeouts guarantee handshake cancel responds in < 0.15 s
        try:
            self._ser = serial_ctor(target, self.baud_rate, timeout=0.08, write_timeout=0.3)
        except TypeError:
            # Support simplified test doubles that only accept (port, baud, timeout=...)
            self._ser = serial_ctor(target, self.baud_rate, timeout=0.08)
        self.connected_port = target

        # Wait for Arduino Uno reset + READY banner, polling stop_event every slice
        deadline = time.perf_counter() + self.handshake_timeout_s
        ready = False
        try:
            while time.perf_counter() < deadline:
                if _is_cancelled():
                    raise InterruptedError("Arduino handshake cancelled.")
                raw_line = self._ser.readline()
                if _is_cancelled():
                    raise InterruptedError("Arduino handshake cancelled.")
                if raw_line:
                    line = raw_line.decode("ascii", errors="ignore").strip()
                    if "READY" in line:
                        ready = True
                        break
            if not ready:
                # Allow proceeding if Arduino was already booted without DTR reset
                if hasattr(self._ser, "reset_input_buffer"):
                    self._ser.reset_input_buffer()
        except Exception:
            try:
                if self._ser is not None:
                    self._ser.close()
            except Exception:
                pass
            self._ser = None
            self.connected_port = None
            raise

        return target

    def send_camera_status(self, ok: bool) -> None:
        """Send CMD_CAM_OK (0x03) or CMD_CAM_ERR (0x04) to update the Arduino status LED."""
        ser = self._ser
        if ser is None:
            return
        try:
            ser.write(CMD_CAM_OK if ok else CMD_CAM_ERR)
            ser.flush()
        except Exception:
            pass

    def flush_buffers(self) -> None:
        """Clear serial input buffer and all queued/indexed packets before CMD_START."""
        ser = self._ser
        if ser is not None and hasattr(ser, "reset_input_buffer"):
            try:
                ser.reset_input_buffer()
            except Exception:
                pass
        with self._lock:
            self._packets.clear()
            self._packets_by_id.clear()
            self._id_order.clear()
            self._latest = None

    def start_triggering(self) -> None:
        if self._ser is None:
            raise RuntimeError("Arduino is not connected.")
        self.flush_buffers()
        self._ser.write(CMD_START)
        self._ser.flush()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="ArduinoReader", daemon=True)
        self._thread.start()

    def stop_triggering(self) -> None:
        self._stop_event.set()
        ser = self._ser
        if ser is not None:
            try:
                ser.write(CMD_STOP)
                ser.flush()
            except Exception:
                pass
        t = self._thread
        if t is not None:
            t.join(timeout=0.3)
            if not t.is_alive():
                self._thread = None

    def close(self) -> None:
        self._stop_event.set()
        ser = self._ser
        if ser is not None:
            try:
                ser.write(CMD_STOP)
                ser.flush()
            except Exception:
                pass
            self._ser = None
            try:
                ser.close()
            except Exception:
                pass
        t = self._thread
        if t is not None:
            t.join(timeout=0.3)
            if not t.is_alive():
                self._thread = None
        self.connected_port = None

    def _index_packets_locked(self, pkts: list[ArduinoPacket]) -> None:
        for p in pkts:
            fid = int(p.frame_id_16) & 0xFFFF
            if fid not in self._packets_by_id:
                self._id_order.append(fid)
            self._packets_by_id[fid] = p
        while len(self._id_order) > self._max_index_size:
            old_fid = self._id_order.popleft()
            self._packets_by_id.pop(old_fid, None)

    def push_packets_for_test(self, pkts: list[ArduinoPacket]) -> None:
        """Inject decoded packets directly into queue & 16-bit lookup table (for unit tests)."""
        with self._lock:
            self._packets.extend(pkts)
            self._index_packets_locked(pkts)
            if pkts:
                self._latest = pkts[-1]

    def pop_packet_by_frame_id(self, frame_id_16: int) -> Optional[ArduinoPacket]:
        """Look up and pop the exact ArduinoPacket matching a 16-bit hardware frame_count.

        Handles 16-bit (65535 -> 0) wrap-around safely and evicts stale older entries
        without consuming future packets if the requested packet has not arrived yet.
        """
        target = int(frame_id_16) & 0xFFFF
        with self._lock:
            pkt = self._packets_by_id.pop(target, None)
            if pkt is None:
                return None
            # Evict older entries strictly behind target in modulo-65536 arithmetic
            while self._id_order:
                oldest = self._id_order[0]
                if oldest == target:
                    self._id_order.popleft()
                    break
                dist_behind = (target - oldest) & 0xFFFF
                if 0 < dist_behind < 32768:
                    self._id_order.popleft()
                    self._packets_by_id.pop(oldest, None)
                else:
                    break
            return pkt

    def pop_packet(self) -> Optional[ArduinoPacket]:
        with self._lock:
            if self._packets:
                return self._packets.popleft()
            if self._error is not None:
                return None
            return self._latest

    def _reader_loop(self) -> None:
        buf = bytearray()
        err_streak = 0
        while not self._stop_event.is_set():
            ser = self._ser
            if ser is None:
                break
            try:
                chunk = ser.read(64)
                err_streak = 0
                if chunk:
                    buf.extend(chunk)
                    pkts = parse_arduino_packets(buf)
                    if len(buf) > 4096:
                        del buf[:-8]
                    if pkts:
                        with self._lock:
                            self._packets.extend(pkts)
                            self._index_packets_locked(pkts)
                            self._latest = pkts[-1]
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                err_streak += 1
                is_fatal_serial = (
                    isinstance(exc, OSError)
                    or "serial" in type(exc).__name__.lower()
                    or err_streak >= 3
                )
                if is_fatal_serial:
                    err_msg = str(exc) or type(exc).__name__
                    with self._lock:
                        self._error = err_msg
                        self._latest = None
                    if self._on_error is not None:
                        try:
                            self._on_error(err_msg)
                        except Exception:
                            pass
                    break
                time.sleep(0.01)
