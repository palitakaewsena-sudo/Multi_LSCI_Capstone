#!/usr/bin/env python3
"""One-command lab bench diagnostic for Thorlabs CS135MUN + Arduino + 4-Laser Sync.

Usage (from project root):
    .\\.venv\\Scripts\\python.exe dashboard\\hardware_check.py
    .\\.venv\\Scripts\\python.exe dashboard\\hardware_check.py --port COM5 --exposure 6000 --gain 1 --duration 5
    .\\.venv\\Scripts\\python.exe dashboard\\hardware_check.py --software-only
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# Ensure project root is importable when run directly
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure UTF-8 console output on Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from dashboard.config_manager import load_app_config
from dashboard.core.models import ArduinoSettings, CameraSettings, ChannelConfig, FramePacket
from dashboard.core.sources.arduino_sync import auto_detect_arduino_port, list_serial_ports
from dashboard.core.sources.thorlabs_camera import ThorlabsArduinoSource, probe_thorlabs_hardware


@dataclass
class ChannelAudit:
    channel_id: int
    wavelength_nm: int
    frames: int = 0
    mean_sum: float = 0.0
    max_val: int = 0
    clip_pct_sum: float = 0.0

    @property
    def mean_intensity(self) -> float:
        return self.mean_sum / self.frames if self.frames > 0 else 0.0

    @property
    def clip_pct(self) -> float:
        return self.clip_pct_sum / self.frames if self.frames > 0 else 0.0

    def status_text(self) -> str:
        if self.frames == 0:
            return "ไม่ได้รับเฟรม (เช็กสาย Trigger / ซิงก์)"
        if self.clip_pct > 2.0:
            return f"สว่างเกิน/อิ่มตัว (Clip {self.clip_pct:.1f}%) — ลด Exposure หรือกำลังเลเซอร์"
        if self.mean_intensity < 8.0:
            return f"มืดมาก (Mean {self.mean_intensity:.1f}) — เช็กเลเซอร์ช่องนี้หรือเพิ่ม Exposure/Gain"
        return "ปกติ (พร้อมวัด)"


@dataclass
class HardwareCheckReport:
    mode: str
    duration_s: float
    total_frames: int = 0
    measured_fps: float = 0.0
    dt_avg_ms: float = 0.0
    dt_max_ms: float = 0.0
    usb_degraded: bool = False
    usb_message: str = ""
    errors: list[str] = field(default_factory=list)
    sync_warnings: list[str] = field(default_factory=list)
    sync_stats: dict[str, int] = field(default_factory=dict)
    channels: dict[int, ChannelAudit] = field(default_factory=dict)
    pulse_samples: int = 0
    last_ir: float = 0.0
    last_hr: float = 0.0
    last_spo2: float = 0.0

    @property
    def overall_status(self) -> str:
        if self.errors or self.total_frames == 0:
            return "FAIL"
        if self.usb_degraded:
            return "WARN"
        if self.sync_stats.get("dropped_camera_frames", 0) > 0:
            return "WARN"
        if self.sync_stats.get("sync_mismatch_count", 0) > max(2, int(self.total_frames * 0.02)):
            return "WARN"
        for ch in self.channels.values():
            if ch.frames == 0 or ch.mean_intensity < 8.0 or ch.clip_pct > 2.0:
                return "WARN"
        return "PASS"


def run_hardware_check(
    port: Optional[str] = None,
    exposure_us: int = 6000,
    gain: int = 0,
    roi_w: int = 520,
    roi_h: int = 680,
    duration_s: float = 3.0,
    software_only: bool = False,
    sdk_factory=None,
    arduino_factory=None,
    channels: Optional[list[ChannelConfig]] = None,
) -> HardwareCheckReport:
    """Run live hardware trigger + 4-laser sync diagnostic using ThorlabsArduinoSource."""
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance()
    created_app = False
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QCoreApplication(sys.argv[:1])
        created_app = True

    cfg = load_app_config()
    ch_list = channels or cfg.channels
    if not ch_list:
        ch_list = [
            ChannelConfig(0, 786),
            ChannelConfig(1, 520),
            ChannelConfig(2, 787),
            ChannelConfig(3, 1064),
        ]

    trigger_mode = "Software Trigger" if software_only else "Hardware (Arduino 120 Hz)"
    cam_cfg = CameraSettings(
        expected_model=cfg.camera.expected_model,
        serial_number=cfg.camera.serial_number,
        exposure_time_us=int(exposure_us),
        gain=int(np.clip(gain, 0, 3)),
        bin_x=1,
        bin_y=1,
        roi_x=0,
        roi_y=0,
        roi_w=int(roi_w),
        roi_h=int(roi_h),
        trigger_mode=trigger_mode,
        frame_buffer_size=2048,
        image_poll_timeout_ms=250,
    )
    ard_cfg = ArduinoSettings(
        port=port or cfg.arduino.port,
        baud_rate=115200,
        trigger_rate_hz=120,
        handshake_timeout_s=5.0,
        reset_wait_s=2.0,
    )

    report = HardwareCheckReport(
        mode=trigger_mode,
        duration_s=duration_s,
        channels={c.channel_id: ChannelAudit(c.channel_id, c.wavelength_nm) for c in ch_list},
    )

    lock = threading.Lock()
    timestamps: list[float] = []
    first_frame_event = threading.Event()

    def _on_frame(pkt: FramePacket) -> None:
        img = pkt.image
        mean_val = float(np.mean(img))
        max_val = int(np.max(img))
        clip_pct = float(np.mean(img >= 250) * 100.0)
        with lock:
            report.total_frames += 1
            timestamps.append(float(pkt.timestamp))
            audit = report.channels.get(pkt.channel_id)
            if audit is None:
                audit = ChannelAudit(pkt.channel_id, pkt.wavelength_nm)
                report.channels[pkt.channel_id] = audit
            audit.frames += 1
            audit.mean_sum += mean_val
            if max_val > audit.max_val:
                audit.max_val = max_val
            audit.clip_pct_sum += clip_pct
            if pkt.ir > 0 or pkt.hr > 0 or pkt.spo2 > 0:
                report.pulse_samples += 1
                report.last_ir = float(pkt.ir)
                report.last_hr = float(pkt.hr)
                report.last_spo2 = float(pkt.spo2)
        first_frame_event.set()

    src = ThorlabsArduinoSource(
        camera_settings=cam_cfg,
        arduino_settings=ard_cfg,
        channels=ch_list,
        target_fps=120,
        sdk_factory=sdk_factory,
        arduino_factory=arduino_factory,
        no_frame_timeout_s=max(4.0, duration_s + 1.0),
    )
    src.set_frame_sink(_on_frame)
    src.error_occurred.connect(lambda msg: report.errors.append(msg))
    src.link_warning.connect(
        lambda degraded, msg: (
            setattr(report, "usb_degraded", bool(degraded)),
            setattr(report, "usb_message", msg),
        )
    )
    src.sync_warning.connect(
        lambda mismatch, msg: report.sync_warnings.append(msg) if mismatch and msg else None
    )

    try:
        src.start_stream()

        # Wait up to 8s for camera + Arduino handshake and first frame
        wait_deadline = time.perf_counter() + 8.0
        while not first_frame_event.is_set() and time.perf_counter() < wait_deadline:
            app.processEvents()
            if report.errors or not src.is_running():
                break
            time.sleep(0.02)

        if first_frame_event.is_set() and not report.errors:
            t_collect_end = time.perf_counter() + max(0.5, duration_s)
            while time.perf_counter() < t_collect_end:
                app.processEvents()
                if report.errors or not src.is_running():
                    break
                time.sleep(0.02)

        report.sync_stats = src.get_sync_stats()
    finally:
        src.stop_stream()
        app.processEvents()
        if created_app:
            app.quit()

    with lock:
        if len(timestamps) >= 2:
            diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
            pos_diffs = diffs[diffs > 0]
            span = timestamps[-1] - timestamps[0]
            if span > 0:
                report.measured_fps = (len(timestamps) - 1) / span
            if pos_diffs.size > 0:
                report.dt_avg_ms = float(np.mean(pos_diffs) * 1000.0)
                report.dt_max_ms = float(np.max(pos_diffs) * 1000.0)

    return report


def print_report(report: HardwareCheckReport, exposure_us: int) -> None:
    print("\n============================================================")
    print("  ผลการตรวจหน้างาน: กล้อง Thorlabs + Arduino + เลเซอร์ 4 ช่อง")
    print("============================================================")
    print(f"  โหมดที่ทดสอบ   : {report.mode}")
    print(f"  Exposure ที่ใช้ : {exposure_us} us (เฟิร์มแวร์ 120 Hz ปิดเลเซอร์ที่ 7500 us)")
    if exposure_us > 7000 and "Hardware" in report.mode:
        print("  [คำเตือน] Exposure เกิน 7000 us — อาจติดช่วงเลเซอร์ดับที่ 7.5 ms!")

    if report.usb_degraded:
        print(f"  [คำเตือน USB]  : {report.usb_message}")
    else:
        print("  การเชื่อมต่อ USB: ปกติ (USB 3.0)")

    print(
        f"  ความเร็วจริง    : {report.total_frames} เฟรม | {report.measured_fps:.1f} fps "
        f"(ห่างเฉลี่ย {report.dt_avg_ms:.2f} ms, สูงสุด {report.dt_max_ms:.2f} ms)"
    )

    st = report.sync_stats
    if st:
        print(
            f"  สถิติซิงก์เฟรม   : จับคู่ตรง={st.get('sync_matched_frames', 0)}, "
            f"สำรอง={st.get('sync_fallback_frames', 0)}, "
            f"CamDrop={st.get('dropped_camera_frames', 0)}, "
            f"SyncErr={st.get('sync_mismatch_count', 0)}"
        )

    if report.pulse_samples > 0:
        print(
            f"  เซนเซอร์ชีพจร   : รับข้อมูลแล้ว ({report.pulse_samples} ตัวอย่าง) | "
            f"IR={report.last_ir:.0f}, HR={report.last_hr:.0f} BPM, SpO2={report.last_spo2:.0f}%"
        )
    else:
        print("  เซนเซอร์ชีพจร   : ยังไม่มีค่า IR/HR/SpO2 (ปกติหากยังไม่ได้หนีบนิ้วหรือไม่ได้ต่อ MOD-PULSE)")

    print("\n  --- สถานะแสงรายช่อง (CH0 - CH3) ---")
    for ch_id in sorted(report.channels):
        ch = report.channels[ch_id]
        print(
            f"  CH{ch.channel_id} ({ch.wavelength_nm:4d} nm) : "
            f"{ch.frames:4d} เฟรม | Mean={ch.mean_intensity:5.1f} | Max={ch.max_val:3d} | "
            f"Clip={ch.clip_pct:4.1f}% | {ch.status_text()}"
        )

    if report.errors:
        print("\n  --- ข้อผิดพลาดที่พบ ---")
        for err in report.errors:
            print(f"  - {err}")

    status = report.overall_status
    print("\n============================================================")
    if status == "PASS":
        print("  สรุปผล: PASS — ระบบพร้อมบันทึกข้อมูลจริง 100%")
    elif status == "WARN":
        print("  สรุปผล: WARN — ระบบทำงานได้ แต่มีจุดควรตรวจตามคำเตือนด้านบนก่อนอัดจริง")
    else:
        print("  สรุปผล: FAIL — ยังไม่พร้อมอัดจริง กรุณาแก้ข้อผิดพลาดด้านบนก่อน")
    print("============================================================\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ตรวจความพร้อมกล้อง Thorlabs CS135MUN + Arduino + เลเซอร์ 4 ช่องก่อนเริ่มอัดจริง"
    )
    parser.add_argument("--port", type=str, default=None, help="ระบุพอร์ต COM ของ Arduino (เว้นว่างเพื่อค้นหาอัตโนมัติ)")
    parser.add_argument("--exposure", type=int, default=6000, help="ค่า Exposure หน่วย us (แนะนำ <= 6000 สำหรับ 120 Hz)")
    parser.add_argument("--gain", type=int, default=0, help="ค่า Gain ของกล้อง CS135MUN (0..3)")
    parser.add_argument("--width", type=int, default=520, help="ความกว้าง ROI (พิกเซล)")
    parser.add_argument("--height", type=int, default=680, help="ความสูง ROI (พิกเซล)")
    parser.add_argument("--duration", type=float, default=3.0, help="ระยะเวลาทดสอบรับภาพ (วินาที)")
    parser.add_argument(
        "--software-only",
        action="store_true",
        help="ทดสอบเฉพาะกล้องด้วย Software Trigger โดยไม่ต่อ Arduino",
    )
    args = parser.parse_args()

    print("============================================================")
    print("  STEP 1: ตรวจสอบอุปกรณ์ที่เชื่อมต่อ (กล้อง + พอร์ต COM)")
    print("============================================================")
    diag = probe_thorlabs_hardware()
    print(f"  Thorlabs SDK  : {'พร้อมใช้' if diag.sdk_importable else 'ไม่พร้อม'} (DLL={diag.dll_count})")
    print(f"  กล้องที่พบ     : {diag.detected_cameras if diag.detected_cameras else 'ไม่พบกล้อง'}")

    ports = list_serial_ports()
    if ports:
        print("  พอร์ต COM ที่พบ:")
        for p, desc in ports:
            print(f"    - {p}: {desc}")
    else:
        print("  พอร์ต COM ที่พบ: ไม่มี")

    auto_port = args.port or auto_detect_arduino_port()
    if not args.software_only:
        print(f"  พอร์ต Arduino  : {auto_port or 'ไม่พบ (จะลองสลับไป Software Trigger อัตโนมัติ)'}")

    if not diag.detected_cameras:
        print("\n[FAIL] ไม่พบกล้อง Thorlabs — ตรวจสาย USB 3.0 และปิดโปรแกรม ThorImageCAM ก่อนลองใหม่")
        return 1

    print("\n============================================================")
    print(f"  STEP 2: ทดสอบยิง Trigger และซิงก์เฟรมจริง ({args.duration:.1f} วินาที)...")
    print("============================================================")
    report = run_hardware_check(
        port=auto_port,
        exposure_us=args.exposure,
        gain=args.gain,
        roi_w=args.width,
        roi_h=args.height,
        duration_s=args.duration,
        software_only=args.software_only,
    )
    print_report(report, exposure_us=args.exposure)
    return 0 if report.overall_status in ("PASS", "WARN") else 1


if __name__ == "__main__":
    raise SystemExit(main())
