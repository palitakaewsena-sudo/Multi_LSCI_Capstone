"""Webcam Test FrameSource for live ROI, hand-stability, and recording trials without Thorlabs hardware."""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread

from dashboard.core.models import CameraSettings, ChannelConfig, FramePacket
from dashboard.core.sources.base import FrameSource, retire_worker_thread
from dashboard.core.sources.replay_source import _synthetic_cppg_sample


def _open_webcam_capture(device_index: int) -> cv2.VideoCapture:
    """Open local webcam with DirectShow on Windows for fast startup and low latency."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(int(device_index), cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(int(device_index))


class _WebcamWorker(QThread):
    def __init__(self, owner: "WebcamSource"):
        super().__init__(owner)
        self._owner = owner

    def run(self) -> None:
        self._owner._capture_loop()


class WebcamSource(FrameSource):
    """Live laptop/USB webcam source simulating 4 monochrome LSCI channels for ROI & UI testing."""

    def __init__(
        self,
        device_index: int = 0,
        channels: list[ChannelConfig] | None = None,
        target_width: int = 640,
        target_height: int = 480,
        target_fps: float = 30.0,
        capture_factory: Optional[Callable[[int], object]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.device_index = int(device_index)
        self._channels = list(channels) if channels else [
            ChannelConfig(0, 786),
            ChannelConfig(1, 520),
            ChannelConfig(2, 787),
            ChannelConfig(3, 1064),
        ]
        self._target_width = int(target_width)
        self._target_height = int(target_height)
        self._target_fps = max(5.0, float(target_fps))
        self._capture_factory = capture_factory or _open_webcam_capture

        self._worker: Optional[_WebcamWorker] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._dark_capture_remaining: int = 0
        self._dark_buffers: dict[int, list[np.ndarray]] = {}
        self._synthetic_hr_bpm: float = 72.0

    @property
    def loaded_channels(self) -> list[tuple[int, int]]:
        return [(ch.channel_id, ch.wavelength_nm) for ch in self._channels]

    def is_running(self) -> bool:
        try:
            return self._worker is not None and self._worker.isRunning()
        except RuntimeError:
            return False

    def start_stream(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._has_retired_worker = False
        self._worker = _WebcamWorker(self)
        self._worker.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        worker = self._worker
        self._worker = None
        if worker is not None:
            stopped_cleanly = retire_worker_thread(worker, wait_ms=300, owner=self)
            if not stopped_cleanly:
                self._has_retired_worker = True
        try:
            self.status_changed.emit("Webcam Stopped")
        except RuntimeError:
            pass

    def apply_camera_settings(self, settings: CameraSettings) -> None:
        self.status_changed.emit(
            f"Webcam Test Mode (บันทึกค่า Exp={settings.exposure_time_us} µs, Gain={settings.gain} ไว้ใช้กับกล้องจริง)"
        )

    def capture_dark_frames(self, num_frames: int = 120) -> None:
        with self._lock:
            self._dark_buffers.clear()
            self._dark_capture_remaining = max(8, int(num_frames))
        self.status_changed.emit(f"กำลังเก็บ Dark Frame จากเว็บแคม ({num_frames} เฟรม)...")

    def _capture_loop(self) -> None:
        cap = None
        try:
            cap = self._capture_factory(self.device_index)
            if self._stop_event.is_set():
                return
            if cap is None or not cap.isOpened():
                self.error_occurred.emit(
                    f"ไม่สามารถเปิดกล้องเว็บแคม (Cam {self.device_index}) ได้ — "
                    "ตรวจสอบว่ามีกล้องเชื่อมต่ออยู่และไม่ได้ถูกโปรแกรมอื่นใช้งาน"
                )
                return

            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._target_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._target_height)
                cap.set(cv2.CAP_PROP_FPS, self._target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._target_width)
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._target_height)
            self.status_changed.emit(
                f"Webcam Test Active: Cam {self.device_index} ({actual_w}×{actual_h} Grayscale)"
            )

            t0 = time.perf_counter()
            frame_id = 0
            fail_streak = 0

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    fail_streak += 1
                    if fail_streak >= 30:
                        self.error_occurred.emit(
                            f"สัญญาณจากกล้องเว็บแคม (Cam {self.device_index}) ขาดหาย"
                        )
                        break
                    time.sleep(0.01)
                    continue
                fail_streak = 0

                if frame.ndim == 3:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = frame
                if gray.dtype != np.uint8:
                    gray = gray.astype(np.uint8, copy=False)

                now = time.perf_counter()
                elapsed = now - t0
                ir, hr, spo2 = _synthetic_cppg_sample(elapsed, self._synthetic_hr_bpm)

                # Dispatch synchronized grayscale frame across configured channels
                # so Single, Quad 2x2, 4-Laser NIR-iPPG, and 30 fps/ch recording stay smooth.
                for ch in self._channels:
                    if self._stop_event.is_set():
                        break
                    ch_id = ch.channel_id

                    with self._lock:
                        rem = self._dark_capture_remaining
                    if rem > 0:
                        self._dark_buffers.setdefault(ch_id, []).append(gray.astype(np.float32))
                        with self._lock:
                            self._dark_capture_remaining -= 1
                            done_dark = self._dark_capture_remaining == 0
                        if done_dark:
                            for cid, stack in self._dark_buffers.items():
                                if len(stack) >= 2:
                                    std_map = np.std(np.stack(stack, axis=0), axis=0).astype(np.float32)
                                    self.dark_frame_captured.emit(cid, std_map)
                            self._dark_buffers.clear()
                            self.status_changed.emit("เก็บ Dark Frame (Webcam Test) เสร็จสิ้น")

                    pkt = FramePacket(
                        frame_id=frame_id,
                        timestamp=elapsed,
                        channel_id=ch_id,
                        wavelength_nm=ch.wavelength_nm,
                        image=gray,
                        ir=ir,
                        hr=hr,
                        spo2=spo2,
                        source_name=f"webcam:{self.device_index}",
                    )
                    self._dispatch_frame(pkt)
                    frame_id += 1
        except Exception as exc:
            if not self._stop_event.is_set():
                try:
                    self.error_occurred.emit(f"Webcam error: {exc}")
                except RuntimeError:
                    pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
