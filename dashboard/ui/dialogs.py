"""Modal clinical dialogs: Subject Metadata (PDPA/IRB), System Settings (Live Apply), and Open-Folder helper."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from dashboard.core.models import AppConfig, PatientInfo, max_safe_exposure_us
from dashboard.core.sources.arduino_sync import list_serial_ports
from dashboard.ui.icons import icon_size, svg_icon
from dashboard.ui.theme import COLORS


def open_folder_in_explorer(folder: str | Path) -> None:
    """Open a directory in Windows Explorer / OS file manager."""
    target = Path(folder)
    if target.is_file():
        target = target.parent
    if not target.exists():
        return
    try:
        if sys.platform == "win32":
            os.startfile(str(target))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception:
        pass


def show_saved_folder_dialog(parent, title: str, message: str, folder: str | Path) -> None:
    """Completion dialog with a 1-click 'เปิดโฟลเดอร์' (Open Folder) button."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Information)
    box.setWindowTitle(title)
    box.setText(message)
    open_btn = box.addButton("เปิดโฟลเดอร์", QMessageBox.ActionRole)
    open_btn.setIcon(svg_icon("external_link", COLORS["icon_default"], 14))
    box.addButton("ตกลง", QMessageBox.AcceptRole)
    box.exec()
    if box.clickedButton() == open_btn:
        open_folder_in_explorer(folder)


class PatientInfoDialog(QDialog):
    """Modal dialog for PDPA/IRB-compliant Subject ID, site, protocol, and demographics."""

    SITE_PRESETS = [
        "ปลายนิ้ว (Fingertip)",
        "ฝ่ามือ (Palm)",
        "หลังมือ (Dorsum)",
        "ท้องแขน (Forearm)",
        "Phantom (Flow Tube)",
    ]
    CONDITION_PRESETS = [
        "Baseline (พักปกติ)",
        "Post-Occlusion (หลังรัดแขน)",
        "Post-Exercise (หลังออกกำลังกาย)",
        "Flow 1 mm/s",
        "Flow 2 mm/s",
        "Flow 5 mm/s",
        "No Flow (Static)",
    ]

    def __init__(self, patient: PatientInfo, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ข้อมูลผู้เข้ารับการวัด (Subject Metadata / PDPA)")
        self.setModal(True)
        self.setMinimumWidth(470)
        self._patient = patient

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(9)

        self.sid_edit = QLineEdit(patient.subject_id)
        self.sid_edit.setPlaceholderText("เช่น S01, HN-001 (แนะนำสำหรับงานวิจัย/PDPA)")
        form.addRow("รหัสอาสาสมัคร (Subject ID):", self.sid_edit)

        self.name_edit = QLineEdit(patient.full_name)
        self.name_edit.setPlaceholderText("ชื่อ-นามสกุล (ไม่บังคับหากใส่ Subject ID)")
        form.addRow("ชื่อ-นามสกุล:", self.name_edit)

        self.age_spin = QSpinBox()
        self.age_spin.setRange(1, 120)
        self.age_spin.setValue(patient.age if patient.age > 0 else 22)
        form.addRow("อายุ (ปี):", self.age_spin)

        self.weight_spin = QDoubleSpinBox()
        self.weight_spin.setRange(10.0, 250.0)
        self.weight_spin.setDecimals(1)
        self.weight_spin.setValue(patient.weight_kg if patient.weight_kg > 0 else 60.0)
        form.addRow("น้ำหนัก (kg):", self.weight_spin)

        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(50.0, 230.0)
        self.height_spin.setDecimals(1)
        self.height_spin.setValue(patient.height_cm if patient.height_cm > 0 else 168.0)
        form.addRow("ส่วนสูง (cm):", self.height_spin)

        self.site_combo = QComboBox()
        self.site_combo.setEditable(True)
        self.site_combo.addItems(self.SITE_PRESETS)
        if patient.measurement_site:
            self.site_combo.setCurrentText(patient.measurement_site)
        form.addRow("ตำแหน่งที่วัด:", self.site_combo)

        self.cond_combo = QComboBox()
        self.cond_combo.setEditable(True)
        self.cond_combo.addItems(self.CONDITION_PRESETS)
        if patient.protocol_condition:
            self.cond_combo.setCurrentText(patient.protocol_condition)
        form.addRow("เงื่อนไขการวัด:", self.cond_combo)

        self.notes_edit = QLineEdit(patient.notes or "ปกติ")
        self.notes_edit.setPlaceholderText("หมายเหตุเพิ่มเติม")
        form.addRow("หมายเหตุ:", self.notes_edit)

        self.anon_chk = QCheckBox("ใช้รหัส Subject ID ตั้งชื่อโฟลเดอร์แทนชื่อจริง (PDPA)")
        self.anon_chk.setChecked(patient.anonymize_folder)
        form.addRow("", self.anon_chk)

        root.addLayout(form)

        # Footer: Clear (New Subject) on left | Cancel & Save on right
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        clear_btn = QPushButton("ล้างข้อมูล (ผู้วัดคนใหม่)")
        clear_btn.setIcon(svg_icon("eraser", COLORS["icon_default"], 14))
        clear_btn.setIconSize(icon_size(14))
        clear_btn.clicked.connect(self._on_clear_fields)
        btn_row.addWidget(clear_btn)

        btn_row.addStretch(1)

        cancel_btn = QPushButton("ยกเลิก")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("บันทึก")
        save_btn.setProperty("accent", "primary")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    def _on_clear_fields(self) -> None:
        self.sid_edit.clear()
        self.name_edit.clear()
        self.age_spin.setValue(22)
        self.weight_spin.setValue(60.0)
        self.height_spin.setValue(168.0)
        self.site_combo.setCurrentIndex(0)
        self.cond_combo.setCurrentIndex(0)
        self.notes_edit.setText("ปกติ")
        self.anon_chk.setChecked(True)
        self.sid_edit.setFocus()

    def _on_save(self) -> None:
        if not (self.sid_edit.text().strip() or self.name_edit.text().strip()):
            QMessageBox.warning(
                self,
                "ข้อมูลไม่ครบ",
                "กรุณากรอกรหัสอาสาสมัคร (Subject ID) หรือชื่อ-นามสกุลอย่างน้อย 1 ช่อง",
            )
            return
        self.accept()

    def get_patient_info(self) -> PatientInfo:
        return PatientInfo(
            subject_id=self.sid_edit.text().strip(),
            full_name=self.name_edit.text().strip(),
            age=int(self.age_spin.value()),
            weight_kg=float(self.weight_spin.value()),
            height_cm=float(self.height_spin.value()),
            measurement_site=self.site_combo.currentText().strip() or "ปลายนิ้ว (Fingertip)",
            protocol_condition=self.cond_combo.currentText().strip() or "Baseline (พักปกติ)",
            anonymize_folder=self.anon_chk.isChecked(),
            notes=self.notes_edit.text().strip() or "ปกติ",
        )


class SystemSettingsDialog(QDialog):
    """Modal dialog for camera (Exposure/Gain/Binning/ROI), Arduino 120 Hz, and recording config."""

    live_applied = Signal(object, bool)  # (AppConfig, fpn_enabled)

    def __init__(self, cfg: AppConfig, fpn_enabled: bool = True, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ตั้งค่าระบบ (Camera / Arduino 120 Hz / Recording)")
        self.setModal(True)
        self.setMinimumWidth(500)
        self._cfg = cfg

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(9)

        self.exp_spin = QSpinBox()
        self.exp_spin.setRange(100, 100000)
        self.exp_spin.setSingleStep(500)
        self.exp_spin.setValue(cfg.camera.exposure_time_us)
        self.exp_spin.setSuffix(" µs")
        self.exp_spin.valueChanged.connect(self._update_exp_hint)
        form.addRow("Exposure Time:", self.exp_spin)

        self.exp_hint = QLabel()
        self.exp_hint.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11.5px;")
        form.addRow("", self.exp_hint)

        self.gain_spin = QSpinBox()
        self.gain_spin.setRange(0, 3)
        self.gain_spin.setValue(min(max(int(cfg.camera.gain), 0), 3))
        self.gain_spin.setToolTip("CS135MUN รองรับ Gain 0–3")
        form.addRow("Camera Gain (0–3):", self.gain_spin)

        self.bin_combo = QComboBox()
        self.bin_combo.addItem("1×1 (Full Resolution)", 1)
        self.bin_combo.addItem("2×2 (Higher Sensitivity / Faster)", 2)
        self.bin_combo.setCurrentIndex(1 if cfg.camera.bin_x >= 2 else 0)
        form.addRow("Sensor Binning:", self.bin_combo)

        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(10, 240)
        self.fps_spin.setValue(cfg.acquisition.target_fps)
        self.fps_spin.setSuffix(" Hz")
        self.fps_spin.valueChanged.connect(lambda _: self._update_exp_hint(self.exp_spin.value()))
        form.addRow("Target FPS (4 Lasers):", self.fps_spin)
        self._update_exp_hint(self.exp_spin.value())

        self.dur_spin = QSpinBox()
        self.dur_spin.setRange(5, 300)
        self.dur_spin.setValue(cfg.acquisition.duration_s)
        self.dur_spin.setSuffix(" วินาที")
        form.addRow("ความยาวการบันทึก:", self.dur_spin)

        # Sensor ROI (X, Y, W, H)
        roi_pos_row = QHBoxLayout()
        self.roi_x_spin = QSpinBox()
        self.roi_x_spin.setRange(0, 1216)
        self.roi_x_spin.setValue(min(max(int(cfg.camera.roi_x), 0), 1216))
        self.roi_x_spin.setPrefix("X: ")
        self.roi_y_spin = QSpinBox()
        self.roi_y_spin.setRange(0, 960)
        self.roi_y_spin.setValue(min(max(int(cfg.camera.roi_y), 0), 960))
        self.roi_y_spin.setPrefix("Y: ")
        roi_pos_row.addWidget(self.roi_x_spin)
        roi_pos_row.addWidget(self.roi_y_spin)
        form.addRow("Sensor Offset (X, Y):", roi_pos_row)

        roi_size_row = QHBoxLayout()
        self.roi_w_spin = QSpinBox()
        self.roi_w_spin.setRange(64, 1280)
        self.roi_w_spin.setValue(min(max(int(cfg.camera.roi_w), 64), 1280))
        self.roi_w_spin.setPrefix("W: ")
        self.roi_h_spin = QSpinBox()
        self.roi_h_spin.setRange(64, 1024)
        self.roi_h_spin.setValue(min(max(int(cfg.camera.roi_h), 64), 1024))
        self.roi_h_spin.setPrefix("H: ")
        roi_size_row.addWidget(self.roi_w_spin)
        roi_size_row.addWidget(self.roi_h_spin)
        form.addRow("Sensor Size (W, H ≤ 1280×1024):", roi_size_row)

        self.trigger_combo = QComboBox()
        self.trigger_combo.addItems(["Hardware (Arduino 120 Hz)", "Software (Free Run)"])
        self.trigger_combo.setCurrentText(cfg.camera.trigger_mode)
        self.trigger_combo.currentTextChanged.connect(lambda _: self._update_exp_hint(self.exp_spin.value()))
        form.addRow("Trigger Mode:", self.trigger_combo)
        self._update_exp_hint(self.exp_spin.value())

        port_row = QHBoxLayout()
        self.com_combo = QComboBox()
        port_row.addWidget(self.com_combo, 1)
        ref_btn = QPushButton()
        ref_btn.setProperty("role", "icon_btn")
        ref_btn.setFixedSize(28, 28)
        ref_btn.setIcon(svg_icon("refresh", COLORS["icon_default"], 14))
        ref_btn.setIconSize(icon_size(14))
        ref_btn.setToolTip("รีเฟรชรายการ COM Port")
        ref_btn.clicked.connect(self._refresh_ports)
        port_row.addWidget(ref_btn)
        form.addRow("Arduino COM Port:", port_row)
        self._refresh_ports()

        self.codec_combo = QComboBox()
        self.codec_combo.addItems(["FFV1", "MJPG"])
        self.codec_combo.setCurrentText(cfg.acquisition.video_codec)
        form.addRow("Video Codec:", self.codec_combo)

        self.fpn_chk = QCheckBox("เปิดใช้งาน Dark Frame FPN Correction")
        self.fpn_chk.setChecked(fpn_enabled)
        form.addRow(self.fpn_chk)

        root.addLayout(form)

        # Footer: Live Apply | Cancel | Save
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        apply_btn = QPushButton("ปรับใช้ทันที (Apply)")
        apply_btn.setToolTip("ส่งค่า Exposure / Gain เข้ากล้องสดทันทีโดยไม่ปิดหน้าต่างนี้")
        apply_btn.clicked.connect(self._on_apply_live)
        btn_row.addWidget(apply_btn)

        btn_row.addStretch(1)

        cancel_btn = QPushButton("ยกเลิก")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("บันทึกการตั้งค่า")
        save_btn.setProperty("accent", "primary")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

    def _update_exp_hint(self, val: int) -> None:
        ms = val / 1000.0
        target_fps = int(self.fps_spin.value()) if hasattr(self, "fps_spin") else int(self._cfg.acquisition.target_fps)
        is_hw = (
            "Hardware" in self.trigger_combo.currentText()
            if hasattr(self, "trigger_combo")
            else "Hardware" in str(self._cfg.camera.trigger_mode)
        )
        period_us, safe_us = max_safe_exposure_us(target_fps)
        if is_hw:
            safe_us = min(safe_us, 7000)
        safe_ms = safe_us / 1000.0
        if val <= safe_us:
            hw_tag = " · เลเซอร์ 120 Hz ดับที่ 7.5 ms" if is_hw else ""
            note = f"เหมาะกับ {target_fps} Hz (≤ {safe_us:,} µs / {safe_ms:.2f} ms{hw_tag})"
            col = COLORS["text_muted"]
        else:
            if is_hw and val > 7000:
                note = "เกิน 7,000 µs — เลเซอร์ 120 Hz จะดับที่ 7.50 ms ก่อนชัตเตอร์ปิดและอาจหลุดซิงก์"
                col = COLORS["alarm_high"]
            else:
                note = f"เกิน {safe_us:,} µs — อาจทำให้ FPS ต่ำกว่า {target_fps} Hz (คาบ {period_us:,} µs)"
                col = COLORS["alarm_med"]
        self.exp_hint.setText(f"= {ms:.2f} ms — {note}")
        self.exp_hint.setStyleSheet(f"color: {col}; font-size: 11.5px;")

    def _refresh_ports(self) -> None:
        self.com_combo.clear()
        self.com_combo.addItem("Auto-detect Arduino", None)
        for dev, desc in list_serial_ports():
            self.com_combo.addItem(f"{dev} — {desc}", dev)
            if self._cfg.arduino.port == dev:
                self.com_combo.setCurrentIndex(self.com_combo.count() - 1)

    def _on_apply_live(self) -> None:
        cfg, fpn_en = self.apply_to_config()
        self.live_applied.emit(cfg, fpn_en)

    def apply_to_config(self) -> tuple[AppConfig, bool]:
        bin_val = int(self.bin_combo.currentData() or 1)
        self._cfg.camera.exposure_time_us = int(self.exp_spin.value())
        self._cfg.camera.gain = int(self.gain_spin.value())
        self._cfg.camera.bin_x = bin_val
        self._cfg.camera.bin_y = bin_val
        self._cfg.camera.roi_x = int(self.roi_x_spin.value())
        self._cfg.camera.roi_y = int(self.roi_y_spin.value())
        self._cfg.camera.roi_w = int(self.roi_w_spin.value())
        self._cfg.camera.roi_h = int(self.roi_h_spin.value())
        self._cfg.camera.trigger_mode = self.trigger_combo.currentText()
        self._cfg.acquisition.target_fps = int(self.fps_spin.value())
        self._cfg.acquisition.duration_s = int(self.dur_spin.value())
        self._cfg.acquisition.video_codec = self.codec_combo.currentText()
        self._cfg.arduino.port = self.com_combo.currentData()
        return self._cfg, self.fpn_chk.isChecked()
