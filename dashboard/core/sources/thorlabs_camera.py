"""Direct Thorlabs CS135MUN + Arduino Uno 120 Hz live hardware FrameSource."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread

from dashboard.config_manager import REPO_ROOT
from dashboard.core.models import ArduinoSettings, CameraSettings, ChannelConfig, FramePacket
from dashboard.core.sources.arduino_sync import ArduinoSyncClient, list_serial_ports
from dashboard.core.sources.base import FrameSource

SDK_PKG_DIR = REPO_ROOT / "Camera_SDK" / "camera_sdk"
SDK_DLL_DIR = REPO_ROOT / "Camera_SDK" / "dll"
_DLL_HANDLES: list = []


@dataclass
class HardwareDiagnostics:
    sdk_dir_exists: bool
    dll_dir_exists: bool
    dll_count: int
    sdk_importable: bool
    detected_cameras: list[str]
    serial_ports: list[tuple[str, str]]
    error: Optional[str] = None


def register_thorlabs_sdk() -> tuple[bool, str]:
    """Add repo Camera_SDK python package and native DLL folder to current process."""
    if not SDK_PKG_DIR.is_dir() or not SDK_DLL_DIR.is_dir():
        return False, f"Camera_SDK not found at {SDK_PKG_DIR}"

    if str(SDK_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(SDK_PKG_DIR))

    dll_str = str(SDK_DLL_DIR)
    if dll_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = dll_str + os.pathsep + os.environ.get("PATH", "")

    if hasattr(os, "add_dll_directory"):
        try:
            _DLL_HANDLES.append(os.add_dll_directory(dll_str))
        except Exception:
            pass

    return True, dll_str


def probe_thorlabs_hardware() -> HardwareDiagnostics:
    """Safely check SDK DLLs, connected Thorlabs cameras, and COM ports."""
    dlls = list(SDK_DLL_DIR.glob("*.dll")) if SDK_DLL_DIR.is_dir() else []
    ports = list_serial_ports()

    ok, msg = register_thorlabs_sdk()
    if not ok:
        return HardwareDiagnostics(
            sdk_dir_exists=SDK_PKG_DIR.is_dir(),
            dll_dir_exists=SDK_DLL_DIR.is_dir(),
            dll_count=len(dlls),
            sdk_importable=False,
            detected_cameras=[],
            serial_ports=ports,
            error=msg,
        )

    try:
        from thorlabs_tsi_sdk.tl_camera import TLCameraSDK

        with TLCameraSDK() as sdk:
            cams = list(sdk.discover_available_cameras())
        return HardwareDiagnostics(
            sdk_dir_exists=True,
            dll_dir_exists=True,
            dll_count=len(dlls),
            sdk_importable=True,
            detected_cameras=cams,
            serial_ports=ports,
        )
    except Exception as exc:
        return HardwareDiagnostics(
            sdk_dir_exists=True,
            dll_dir_exists=True,
            dll_count=len(dlls),
            sdk_importable=False,
            detected_cameras=[],
            serial_ports=ports,
            error=str(exc),
        )


class _HardwareWorker(QThread):
    def __init__(self, owner: "ThorlabsArduinoSource"):
        super().__init__(owner)
        self._owner = owner

    def run(self) -> None:
        self._owner._capture_loop()


class ThorlabsArduinoSource(FrameSource):
    """Direct CS135MUN camera acquisition synchronized with Arduino Uno 120 Hz trigger."""

    def __init__(
        self,
        camera_settings: CameraSettings,
        arduino_settings: ArduinoSettings,
        channels: list[ChannelConfig],
        parent=None,
    ):
        super().__init__(parent)
        self._cam_cfg = camera_settings
        self._ard_cfg = arduino_settings
        self._channels = channels
        self._wl_map = {ch.channel_id: ch.wavelength_nm for ch in channels}

        self._stop_event = threading.Event()
        self._worker: Optional[_HardwareWorker] = None
        self._dark_capture_remaining: int = 0
        self._dark_buffers: dict[int, list[np.ndarray]] = {}
        self._pending_settings: Optional[CameraSettings] = None
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def apply_camera_settings(self, settings: CameraSettings) -> None:
        with self._lock:
            self._cam_cfg = settings
            self._pending_settings = settings
        self.status_changed.emit(
            f"Camera settings queued (Exp={settings.exposure_time_us} µs, Gain={settings.gain})"
        )

    def set_arduino_settings(self, settings: ArduinoSettings) -> None:
        with self._lock:
            self._ard_cfg = settings

    def capture_dark_frames(self, num_frames: int = 30) -> None:
        with self._lock:
            self._dark_buffers.clear()
            self._dark_capture_remaining = max(5, int(num_frames))
        self.status_changed.emit(f"Capturing {num_frames} dark frames for FPN calibration...")

    def start_stream(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._worker = _HardwareWorker(self)
        self._worker.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.wait(4000)
            self._worker = None
        self.status_changed.emit("Hardware Disconnected")

    def _configure_camera_instance(self, camera, cfg: CameraSettings, use_hw_trigger: bool) -> None:
        from thorlabs_tsi_sdk.tl_camera_enums import OPERATION_MODE, TRIGGER_POLARITY

        camera.exposure_time_us = int(cfg.exposure_time_us)
        if camera.gain_range.max > 0:
            g = int(np.clip(cfg.gain, camera.gain_range.min, camera.gain_range.max))
            camera.gain = g
        camera.image_poll_timeout_ms = int(cfg.image_poll_timeout_ms)
        camera.frames_per_trigger_zero_for_unlimited = 1 if use_hw_trigger else 0

        if use_hw_trigger:
            camera.operation_mode = OPERATION_MODE.HARDWARE_TRIGGERED
            camera.trigger_polarity = TRIGGER_POLARITY.ACTIVE_LOW
        else:
            camera.operation_mode = OPERATION_MODE.SOFTWARE_TRIGGERED

        # Apply Binning and ROI within sensor bounds
        try:
            bx = int(np.clip(cfg.bin_x, camera.binx_range.min, camera.binx_range.max))
            by = int(np.clip(cfg.bin_y, camera.biny_range.min, camera.biny_range.max))
            camera.binx = bx
            camera.biny = by
        except Exception:
            pass
        try:
            max_w = camera.sensor_width_pixels
            max_h = camera.sensor_height_pixels
            x0 = int(np.clip(cfg.roi_x, 0, max_w - 16))
            y0 = int(np.clip(cfg.roi_y, 0, max_h - 16))
            x1 = int(np.clip(x0 + cfg.roi_w - 1, x0 + 15, max_w - 1))
            y1 = int(np.clip(y0 + cfg.roi_h - 1, y0 + 15, max_h - 1))
            camera.roi = (x0, y0, x1, y1)
        except Exception:
            pass

    def _capture_loop(self) -> None:
        ok, msg = register_thorlabs_sdk()
        if not ok:
            self.error_occurred.emit(msg)
            return

        try:
            from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
        except Exception as exc:
            self.error_occurred.emit(f"Failed to load Thorlabs SDK: {exc}")
            return

        arduino: Optional[ArduinoSyncClient] = None
        use_hw_trigger = "Hardware" in self._cam_cfg.trigger_mode

        try:
            with TLCameraSDK() as sdk:
                cams = sdk.discover_available_cameras()
                if not cams:
                    self.error_occurred.emit(
                        "No Thorlabs camera detected. Close ThorImageCAM and check USB 3.0 cable."
                    )
                    return

                serial_no = self._cam_cfg.serial_number or cams[0]
                if serial_no not in cams:
                    serial_no = cams[0]

                with sdk.open_camera(serial_no) as camera:
                    if use_hw_trigger:
                        try:
                            arduino = ArduinoSyncClient(
                                port=self._ard_cfg.port,
                                baud_rate=self._ard_cfg.baud_rate,
                                handshake_timeout_s=self._ard_cfg.handshake_timeout_s,
                            )
                            connected_port = arduino.connect()
                            self.status_changed.emit(
                                f"Connected: {camera.model} ({serial_no}) + Arduino ({connected_port})"
                            )
                        except Exception as exc:
                            self.status_changed.emit(
                                f"Arduino unavailable ({exc}) — falling back to Software Trigger"
                            )
                            use_hw_trigger = False
                            arduino = None

                    self._configure_camera_instance(camera, self._cam_cfg, use_hw_trigger)
                    # Use generous ring buffer (32..128 frames) to prevent drops at 120 Hz
                    buf_frames = int(np.clip(self._cam_cfg.frame_buffer_size // 32, 32, 128))
                    camera.arm(buf_frames)

                    if use_hw_trigger and arduino is not None:
                        arduino.send_camera_status(True)
                        arduino.start_triggering()
                    else:
                        camera.issue_software_trigger()
                        self.status_changed.emit(
                            f"Live (Software Trigger): {camera.model} ({serial_no})"
                        )

                    t0 = time.perf_counter()
                    frame_id = 0
                    bit_shift = max(0, camera.bit_depth - 8)

                    while not self._stop_event.is_set():
                        # Apply live exposure/gain updates safely
                        with self._lock:
                            pending = self._pending_settings
                            self._pending_settings = None
                        if pending is not None:
                            try:
                                camera.exposure_time_us = int(pending.exposure_time_us)
                                if camera.gain_range.max > 0:
                                    camera.gain = int(
                                        np.clip(pending.gain, camera.gain_range.min, camera.gain_range.max)
                                    )
                            except Exception:
                                pass

                        frame = camera.get_pending_frame_or_null()
                        if frame is None:
                            continue

                        raw = np.copy(frame.image_buffer)
                        img8 = (raw >> bit_shift).astype(np.uint8) if bit_shift > 0 else raw.astype(np.uint8)

                        ard_pkt = arduino.pop_packet() if arduino is not None else None
                        if ard_pkt is not None:
                            ch_id = ard_pkt.channel_id
                            ir = float(ard_pkt.ir)
                            hr = float(ard_pkt.hr)
                            spo2 = float(ard_pkt.spo2)
                        else:
                            ch_id = frame_id % max(len(self._channels), 1)
                            ir, hr, spo2 = 0.0, 0.0, 0.0

                        # Dark frame calibration collection
                        with self._lock:
                            rem = self._dark_capture_remaining
                        if rem > 0:
                            self._dark_buffers.setdefault(ch_id, []).append(img8.astype(np.float32))
                            with self._lock:
                                self._dark_capture_remaining -= 1
                                done_dark = self._dark_capture_remaining == 0
                            if done_dark:
                                for cid, stack in self._dark_buffers.items():
                                    if len(stack) >= 2:
                                        std_map = np.std(np.stack(stack, axis=0), axis=0).astype(np.float32)
                                        self.dark_frame_captured.emit(cid, std_map)
                                self.status_changed.emit("Dark Frame FPN calibration complete.")

                        pkt = FramePacket(
                            frame_id=frame_id,
                            timestamp=time.perf_counter() - t0,
                            channel_id=ch_id,
                            wavelength_nm=self._wl_map.get(ch_id, 0),
                            image=img8,
                            ir=ir,
                            hr=hr,
                            spo2=spo2,
                            source_name=f"thorlabs:{serial_no}",
                        )
                        self.frame_ready.emit(pkt)
                        frame_id += 1

                    camera.disarm()
        except Exception as exc:
            if arduino is not None:
                arduino.send_camera_status(False)
            self.error_occurred.emit(f"Hardware capture error: {exc}")
        finally:
            if arduino is not None:
                arduino.close()
