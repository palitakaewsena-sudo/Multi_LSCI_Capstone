"""Arduino Uno 120 Hz Multimodal Sync serial protocol client (sync_120hz_8ms_exp.ino)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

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
    """Thread-safe serial client for sync_120hz_8ms_exp.ino."""

    def __init__(
        self,
        port: Optional[str] = None,
        baud_rate: int = 115200,
        handshake_timeout_s: float = 5.0,
    ):
        self.port = port
        self.baud_rate = baud_rate
        self.handshake_timeout_s = handshake_timeout_s
        self._ser = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._packets: deque[ArduinoPacket] = deque(maxlen=4096)
        self._latest: Optional[ArduinoPacket] = None
        self.connected_port: Optional[str] = None

    def connect(self) -> str:
        import serial

        target = self.port or auto_detect_arduino_port()
        if not target:
            raise RuntimeError("No Arduino COM port detected.")

        self._ser = serial.Serial(target, self.baud_rate, timeout=0.2)
        self.connected_port = target

        # Wait for Arduino Uno reset + READY banner
        deadline = time.perf_counter() + self.handshake_timeout_s
        ready = False
        while time.perf_counter() < deadline:
            line = self._ser.readline().decode("ascii", errors="ignore").strip()
            if "READY" in line:
                ready = True
                break
        if not ready:
            # Allow proceeding if Arduino was already booted without DTR reset
            self._ser.reset_input_buffer()
        return target

    def send_camera_status(self, ok: bool) -> None:
        """Send CMD_CAM_OK (0x03) or CMD_CAM_ERR (0x04) to update the Arduino status LED."""
        if self._ser is None:
            return
        try:
            self._ser.write(CMD_CAM_OK if ok else CMD_CAM_ERR)
            self._ser.flush()
        except Exception:
            pass

    def start_triggering(self) -> None:
        if self._ser is None:
            raise RuntimeError("Arduino is not connected.")
        self._ser.reset_input_buffer()
        self._ser.write(CMD_START)
        self._ser.flush()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop_triggering(self) -> None:
        self._stop_event.set()
        if self._ser is not None:
            try:
                self._ser.write(CMD_STOP)
                self._ser.flush()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def close(self) -> None:
        self.stop_triggering()
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        self.connected_port = None

    def pop_packet(self) -> Optional[ArduinoPacket]:
        with self._lock:
            if self._packets:
                return self._packets.popleft()
            return self._latest

    def _reader_loop(self) -> None:
        buf = bytearray()
        while not self._stop_event.is_set() and self._ser is not None:
            try:
                chunk = self._ser.read(64)
                if chunk:
                    buf.extend(chunk)
                    pkts = parse_arduino_packets(buf)
                    if pkts:
                        with self._lock:
                            self._packets.extend(pkts)
                            self._latest = pkts[-1]
            except Exception:
                time.sleep(0.02)
