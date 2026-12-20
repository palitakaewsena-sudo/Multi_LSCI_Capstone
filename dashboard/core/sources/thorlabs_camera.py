"""Direct Thorlabs CS135MUN + Arduino Uno 120–240 Hz live hardware FrameSource."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from dashboard.config_manager import REPO_ROOT
from dashboard.core.models import ArduinoSettings, CameraSettings, ChannelConfig, FramePacket
from dashboard.core.sources.arduino_sync import ArduinoSyncClient, list_serial_ports
from dashboard.core.sources.base import FrameSource, retire_worker_thread

SDK_PKG_DIR = REPO_ROOT / "Camera_SDK" / "camera_sdk"
SDK_DLL_DIR = REPO_ROOT / "Camera_SDK" / "dll"
_DLL_HANDLES: list = []

# TLCameraSDK is a process-wide singleton: only one capture session may own it at a time.
# A stopped session whose native calls (discover/open/dispose take 2-5 s) are still unwinding in a
# retired worker holds this lock, so the next start waits for it instead of failing with
# "TLCameraSDK is already in use".
_SDK_SESSION_LOCK = threading.Lock()


@dataclass
class HardwareDiagnostics:
    sdk_dir_exists: bool
    dll_dir_exists: bool
    dll_count: int
    sdk_importable: bool
    detected_cameras: list[str]
    serial_ports: list[tuple[str, str]]
    error: Optional[str] = None


def detect_arduino_sync_gap(
    prev_fid16: Optional[int],
    curr_fid16: int,
    prev_ch: Optional[int],
    curr_ch: int,
    num_channels: int = 4,
) -> tuple[bool, str]:
    """Detect dropped Arduino trigger packets or out-of-order channel cycling.

    Returns (is_mismatch, reason_message).
    """
    if prev_fid16 is None or prev_ch is None:
        return False, ""

    delta = (int(curr_fid16) - int(prev_fid16)) & 0xFFFF
    expected_ch = (int(prev_ch) + 1) % max(1, int(num_channels))

    if delta != 1:
        missed = max(1, delta - 1) if delta > 1 else 0
        if delta == 0:
            return True, f"Arduino ซ้ำเฟรม (frame_id={curr_fid16}) — ตรวจสอบการซิงก์ Trigger"
        return True, f"เฟรมหลุดซิงก์ Arduino ข้าม {missed} เฟรม (ID {prev_fid16} -> {curr_fid16})"

    if num_channels > 1 and int(curr_ch) != expected_ch:
        return True, f"ลำดับช่องเลเซอร์หลุดซิงก์ (คาด CH{expected_ch} แต่ได้ CH{curr_ch})"

    return False, ""


def register_thorlabs_sdk() -> tuple[bool, str]:
    """Add repo Camera_SDK python package and native DLL folder to current process."""
    if not SDK_PKG_DIR.is_dir() or not SDK_DLL_DIR.is_dir():
        return False, f"Camera_SDK not found at {SDK_PKG_DIR}"

    if str(SDK_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(SDK_PKG_DIR))

    dll_str = str(SDK_DLL_DIR)
    if dll_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = dll_str + os.pathsep + os.environ.get("PATH", "")

    if hasattr(os, "add_dll_directory") and not _DLL_HANDLES:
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


class HardwareProbeWorker(QThread):
    """Non-blocking background worker running probe_thorlabs_hardware()."""

    finished_probe = Signal(object)  # HardwareDiagnostics

    def __init__(self, parent=None):
        super().__init__(parent)

    def run(self) -> None:
        diag = probe_thorlabs_hardware()
        self.finished_probe.emit(diag)


class _HardwareWorker(QThread):
    def __init__(self, owner: "ThorlabsArduinoSource"):
        super().__init__(owner)
        self._owner = owner

    def run(self) -> None:
        self._owner._capture_loop()


class ThorlabsArduinoSource(FrameSource):
    """Direct CS135MUN camera acquisition synchronized with Arduino Uno 120–240 Hz trigger."""

    sync_warning = Signal(bool, str)  # (is_mismatch, message)
    link_warning = Signal(bool, str)  # (is_degraded, message) USB link below SuperSpeed

    def __init__(
        self,
        camera_settings: CameraSettings,
        arduino_settings: ArduinoSettings,
        channels: list[ChannelConfig],
        target_fps: int = 120,
        no_frame_timeout_s: float = 4.5,
        stop_wait_ms: int = 250,
        sdk_factory: Optional[Callable[[], object]] = None,
        arduino_factory: Optional[Callable[..., ArduinoSyncClient]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._cam_cfg = camera_settings
        self._ard_cfg = arduino_settings
        self._channels = channels
        self._target_fps = max(1, int(target_fps))
        self._no_frame_timeout_s = max(0.2, float(no_frame_timeout_s))
        self._stop_wait_ms = max(50, int(stop_wait_ms))
        self._sdk_factory = sdk_factory
        self._arduino_factory = arduino_factory
        self._wl_map = {ch.channel_id: ch.wavelength_nm for ch in channels}

        self._stop_event = threading.Event()
        self._worker: Optional[_HardwareWorker] = None
        self._active_arduino: Optional[ArduinoSyncClient] = None
        self._dark_capture_remaining: int = 0
        self._dark_buffers: dict[int, list[np.ndarray]] = {}
        self._pending_settings: Optional[CameraSettings] = None
        self._lock = threading.Lock()
        self.sync_mismatch_count: int = 0
        self.dropped_camera_frames: int = 0
        self.sync_matched_frames: int = 0
        self.sync_fallback_frames: int = 0

    def get_sync_stats(self) -> dict[str, int]:
        """Return a thread-safe snapshot of hardware frame synchronization counters."""
        with self._lock:
            return {
                "dropped_camera_frames": int(self.dropped_camera_frames),
                "sync_matched_frames": int(self.sync_matched_frames),
                "sync_fallback_frames": int(self.sync_fallback_frames),
                "sync_mismatch_count": int(self.sync_mismatch_count),
            }

    def is_running(self) -> bool:
        try:
            return self._worker is not None and self._worker.isRunning()
        except RuntimeError:
            return False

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
        self._has_retired_worker = False
        with self._lock:
            self.sync_mismatch_count = 0
            self.dropped_camera_frames = 0
            self.sync_matched_frames = 0
            self.sync_fallback_frames = 0
        self._worker = _HardwareWorker(self)
        self._worker.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        with self._lock:
            ard = self._active_arduino
        if ard is not None:
            try:
                ard.cancel()
            except Exception:
                pass
        worker = self._worker
        self._worker = None
        if worker is not None:
            stopped_cleanly = retire_worker_thread(worker, wait_ms=self._stop_wait_ms, owner=self)
            if not stopped_cleanly:
                self._has_retired_worker = True
        try:
            self.status_changed.emit("Hardware Disconnected")
        except RuntimeError:
            pass

    def _configure_camera_instance(self, camera, cfg: CameraSettings, use_hw_trigger: bool) -> None:
        try:
            from thorlabs_tsi_sdk.tl_camera_enums import OPERATION_MODE, TRIGGER_POLARITY
        except Exception:
            OPERATION_MODE = None
            TRIGGER_POLARITY = None

        camera.exposure_time_us = int(cfg.exposure_time_us)
        if getattr(getattr(camera, "gain_range", None), "max", 0) > 0:
            g = int(np.clip(cfg.gain, camera.gain_range.min, camera.gain_range.max))
            if g != int(cfg.gain):
                self.status_changed.emit(
                    f"Gain {cfg.gain} อยู่นอกช่วงของกล้อง ({camera.gain_range.min}-{camera.gain_range.max}) — ปรับเป็น {g}"
                )
            camera.gain = g
        camera.image_poll_timeout_ms = int(cfg.image_poll_timeout_ms)
        camera.frames_per_trigger_zero_for_unlimited = 1 if use_hw_trigger else 0

        if OPERATION_MODE is not None and TRIGGER_POLARITY is not None:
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
        if self._sdk_factory is None:
            ok, msg = register_thorlabs_sdk()
            if not ok:
                if not self._stop_event.is_set():
                    self.error_occurred.emit(msg)
                return

            try:
                from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
            except Exception as exc:
                if not self._stop_event.is_set():
                    self.error_occurred.emit(f"Failed to load Thorlabs SDK: {exc}")
                return
            sdk_ctor = TLCameraSDK
        else:
            sdk_ctor = self._sdk_factory

        arduino: Optional[ArduinoSyncClient] = None
        use_hw_trigger = "Hardware" in self._cam_cfg.trigger_mode

        # Wait (cancellably) for any previous session still releasing the SDK
        wait_t0 = time.perf_counter()
        announced = False
        while not _SDK_SESSION_LOCK.acquire(timeout=0.1):
            if self._stop_event.is_set():
                return
            if not announced and (time.perf_counter() - wait_t0) > 0.3:
                announced = True
                self.status_changed.emit("รอกล้องปล่อยการเชื่อมต่อรอบก่อนหน้า...")
            if (time.perf_counter() - wait_t0) > 30.0:
                self.error_occurred.emit("กล้อง Thorlabs ยังถูกล็อกจากรอบก่อนหน้า (รอเกิน 30 วินาที)")
                return
        try:
            self._capture_session(sdk_ctor, arduino, use_hw_trigger)
        finally:
            _SDK_SESSION_LOCK.release()

    def _capture_session(self, sdk_ctor, arduino: Optional[ArduinoSyncClient], use_hw_trigger: bool) -> None:
        self.status_changed.emit("กำลังเชื่อมต่อกล้อง Thorlabs (ใช้เวลา ~5 วินาที)...")
        try:
            with sdk_ctor() as sdk:
                if self._stop_event.is_set():
                    return
                cams = sdk.discover_available_cameras()
                if self._stop_event.is_set():
                    return
                if not cams:
                    self.error_occurred.emit(
                        "No Thorlabs camera detected. Close ThorImageCAM and check USB 3.0 cable."
                    )
                    return

                serial_no = self._cam_cfg.serial_number or cams[0]
                if serial_no not in cams:
                    serial_no = cams[0]

                with sdk.open_camera(serial_no) as camera:
                    if self._stop_event.is_set():
                        return
                    try:
                        usb_type = int(getattr(camera, "usb_port_type", 2))
                    except Exception:
                        usb_type = 2
                    if usb_type < 2:
                        self.link_warning.emit(
                            True,
                            "กล้องเชื่อมต่อแบบ USB 2.0 (ไม่ใช่ USB 3.0) — ความเร็วจะตกเหลือ ~100 fps; "
                            "ถอดแล้วเสียบใหม่ในพอร์ต USB 3.0 (สีน้ำเงิน) และตรวจสายอย่างใช้ Hub",
                        )
                    else:
                        self.link_warning.emit(False, "")
                    if use_hw_trigger:
                        try:
                            ard_ctor = self._arduino_factory or ArduinoSyncClient
                            arduino = ard_ctor(
                                port=self._ard_cfg.port,
                                baud_rate=self._ard_cfg.baud_rate,
                                handshake_timeout_s=self._ard_cfg.handshake_timeout_s,
                            )
                            with self._lock:
                                self._active_arduino = arduino
                            connected_port = arduino.connect(stop_event=self._stop_event)
                            if self._stop_event.is_set():
                                return
                            self.status_changed.emit(
                                f"Connected: {camera.model} ({serial_no}) + Arduino ({connected_port})"
                            )
                        except InterruptedError:
                            return
                        except Exception as exc:
                            if self._stop_event.is_set():
                                return
                            self.status_changed.emit(
                                f"Arduino unavailable ({exc}) — falling back to Software Trigger"
                            )
                            use_hw_trigger = False
                            with self._lock:
                                self._active_arduino = None
                            arduino = None

                    if self._stop_event.is_set():
                        return

                    self._configure_camera_instance(camera, self._cam_cfg, use_hw_trigger)
                    # Generous ring buffer (64..256 frames) to absorb OS scheduling jitter up to 240 fps
                    min_buf = 256 if self._target_fps >= 180 else 128
                    buf_frames = int(np.clip(max(self._cam_cfg.frame_buffer_size // 16, min_buf), 64, 256))
                    camera.arm(buf_frames)

                    if use_hw_trigger and arduino is not None:
                        # Flush any stale camera frames & serial bytes BEFORE Arduino starts triggering
                        for _ in range(32):
                            if camera.get_pending_frame_or_null() is None:
                                break
                        if hasattr(arduino, "flush_buffers"):
                            arduino.flush_buffers()
                        arduino.send_camera_status(True)
                        arduino.start_triggering()
                    else:
                        camera.issue_software_trigger()
                        self.status_changed.emit(
                            f"Live (Software Trigger): {camera.model} ({serial_no})"
                        )

                    t0 = time.perf_counter()
                    last_frame_t = t0
                    frame_id = 0
                    prev_hw_fc: Optional[int] = None
                    first_ts_ns: Optional[int] = None
                    last_ir, last_hr, last_spo2 = 0.0, 0.0, 0.0
                    bit_shift = max(0, int(getattr(camera, "bit_depth", 8)) - 8)
                    shift_buf: Optional[np.ndarray] = None
                    n_channels = max(len(self._channels), 1)
                    last_ard_fid16: Optional[int] = None
                    last_ard_ch: Optional[int] = None
                    last_sync_warn_t: float = 0.0
                    consecutive_good_sync: int = 0
                    sync_alarm_active: bool = False
                    ard_err_reported: bool = False

                    while not self._stop_event.is_set():
                        # Apply live exposure/gain updates safely
                        with self._lock:
                            pending = self._pending_settings
                            self._pending_settings = None
                        if pending is not None:
                            try:
                                camera.exposure_time_us = int(pending.exposure_time_us)
                                if getattr(getattr(camera, "gain_range", None), "max", 0) > 0:
                                    camera.gain = int(
                                        np.clip(pending.gain, camera.gain_range.min, camera.gain_range.max)
                                    )
                            except Exception:
                                pass

                        poll_t0 = time.perf_counter()
                        frame = camera.get_pending_frame_or_null()
                        if frame is None:
                            if self._stop_event.is_set():
                                break
                            now_poll = time.perf_counter()
                            if (now_poll - last_frame_t) >= self._no_frame_timeout_s:
                                self.error_occurred.emit(
                                    f"กล้องไม่ส่งเฟรมใหม่นานเกิน {self._no_frame_timeout_s:.1f} วินาที — "
                                    "ตรวจสอบสาย USB 3.0 หรือสัญญาณ Trigger"
                                )
                                break
                            if (now_poll - poll_t0) < 0.002:
                                time.sleep(0.002)
                            continue

                        now_t = time.perf_counter()
                        last_frame_t = now_t

                        # Single-allocation conversion from SDK buffer to immutable uint8 image
                        src_buf = frame.image_buffer
                        if bit_shift > 0:
                            if shift_buf is None or shift_buf.shape != src_buf.shape or shift_buf.dtype != src_buf.dtype:
                                shift_buf = np.empty_like(src_buf)
                            np.right_shift(src_buf, bit_shift, out=shift_buf)
                            img8 = shift_buf.astype(np.uint8, copy=True)
                        else:
                            img8 = np.array(src_buf, dtype=np.uint8, copy=True)

                        # Track hardware frame_count & nanosecond timestamp (verified on CS135MUN)
                        raw_fc = getattr(frame, "frame_count", None)
                        hw_fc = int(raw_fc) if (raw_fc is not None and int(raw_fc) > 0) else (frame_id + 1)
                        cam_drop = 0
                        if prev_hw_fc is not None and hw_fc > (prev_hw_fc + 1):
                            cam_drop = hw_fc - prev_hw_fc - 1
                            with self._lock:
                                self.dropped_camera_frames += cam_drop
                        prev_hw_fc = hw_fc

                        raw_ts_ns = getattr(frame, "time_stamp_relative_ns_or_null", None)
                        if raw_ts_ns is not None:
                            ts_ns_i = int(raw_ts_ns)
                            if first_ts_ns is None:
                                first_ts_ns = ts_ns_i
                            pkt_ts = max(0.0, (ts_ns_i - first_ts_ns) / 1e9)
                        else:
                            pkt_ts = now_t - t0

                        # Deterministic channel from hardware frame_count (Arduino starts frameCounter=1 -> CH0)
                        det_ch = (hw_fc - 1) % n_channels
                        expected_fid16 = hw_fc & 0xFFFF

                        ard_pkt = None
                        if use_hw_trigger and arduino is not None:
                            if hasattr(arduino, "pop_packet_by_frame_id"):
                                ard_pkt = arduino.pop_packet_by_frame_id(expected_fid16)
                            else:
                                ard_pkt = arduino.pop_packet()
                        elif arduino is not None:
                            ard_pkt = arduino.pop_packet()

                        if arduino is not None and arduino.last_error and not ard_err_reported:
                            ard_err_reported = True
                            sync_alarm_active = True
                            last_sync_warn_t = now_t
                            self.sync_warning.emit(
                                True,
                                f"Arduino ขาดการเชื่อมต่อ ({arduino.last_error}) — ใช้ลำดับช่องสำรองตาม frame_count",
                            )

                        if ard_pkt is not None:
                            with self._lock:
                                self.sync_matched_frames += 1
                            ch_id = ard_pkt.channel_id
                            ir = float(ard_pkt.ir)
                            hr = float(ard_pkt.hr)
                            spo2 = float(ard_pkt.spo2)
                            last_ir, last_hr, last_spo2 = ir, hr, spo2

                            if cam_drop > 0:
                                consecutive_good_sync = 0
                                if not sync_alarm_active or (now_t - last_sync_warn_t) >= 1.0:
                                    sync_alarm_active = True
                                    last_sync_warn_t = now_t
                                    self.sync_warning.emit(
                                        True,
                                        f"กล้องข้าม {cam_drop} เฟรม (frame_count={hw_fc}) — คงลำดับช่องเลเซอร์ตรงตามฮาร์ดแวร์",
                                    )
                            elif n_channels > 1 and int(ch_id) != det_ch:
                                with self._lock:
                                    self.sync_mismatch_count += 1
                                consecutive_good_sync = 0
                                if not sync_alarm_active or (now_t - last_sync_warn_t) >= 1.0:
                                    sync_alarm_active = True
                                    last_sync_warn_t = now_t
                                    self.sync_warning.emit(
                                        True,
                                        f"ช่องเลเซอร์ไม่ตรง frame_count (คาด CH{det_ch} แต่ Arduino ส่ง CH{ch_id})",
                                    )
                            else:
                                mismatch, reason = detect_arduino_sync_gap(
                                    last_ard_fid16,
                                    ard_pkt.frame_id_16,
                                    last_ard_ch,
                                    ard_pkt.channel_id,
                                    num_channels=n_channels,
                                )
                                if mismatch and cam_drop == 0:
                                    with self._lock:
                                        self.sync_mismatch_count += 1
                                    consecutive_good_sync = 0
                                    if not sync_alarm_active or (now_t - last_sync_warn_t) >= 1.0:
                                        sync_alarm_active = True
                                        last_sync_warn_t = now_t
                                        self.sync_warning.emit(True, reason)
                                else:
                                    consecutive_good_sync += 1
                                    if sync_alarm_active and consecutive_good_sync >= n_channels * 15:
                                        sync_alarm_active = False
                                        self.sync_warning.emit(False, "")
                            last_ard_fid16 = ard_pkt.frame_id_16
                            last_ard_ch = ard_pkt.channel_id
                        else:
                            # Deterministic fallback: channel stays locked to (frame_count - 1) % 4
                            ch_id = det_ch
                            ir, hr, spo2 = last_ir, last_hr, last_spo2
                            if use_hw_trigger and arduino is not None:
                                with self._lock:
                                    self.sync_fallback_frames += 1
                                if frame_id > n_channels and not ard_err_reported:
                                    with self._lock:
                                        self.sync_mismatch_count += 1
                                    consecutive_good_sync = 0
                                    if not sync_alarm_active or (now_t - last_sync_warn_t) >= 1.0:
                                        sync_alarm_active = True
                                        last_sync_warn_t = now_t
                                        self.sync_warning.emit(
                                            True,
                                            "แพ็กเก็ต Arduino มาช้า/ขาด — ใช้ลำดับช่องสำรองจาก frame_count",
                                        )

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
                            frame_id=hw_fc if use_hw_trigger else frame_id,
                            timestamp=pkt_ts,
                            channel_id=ch_id,
                            wavelength_nm=self._wl_map.get(ch_id, 0),
                            image=img8,
                            ir=ir,
                            hr=hr,
                            spo2=spo2,
                            source_name=f"thorlabs:{serial_no}",
                        )
                        self._dispatch_frame(pkt)
                        frame_id += 1

                    try:
                        camera.disarm()
                    except Exception:
                        pass
        except Exception as exc:
            if arduino is not None:
                arduino.send_camera_status(False)
            if not self._stop_event.is_set():
                try:
                    self.error_occurred.emit(f"Hardware capture error: {exc}")
                except RuntimeError:
                    pass
        finally:
            with self._lock:
                self._active_arduino = None
            if arduino is not None:
                arduino.close()
