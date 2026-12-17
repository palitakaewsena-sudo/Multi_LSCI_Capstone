"""Tab 1: Neutral-Gray Lab Acquisition Console (Icon-First Clean Sidebar + cPPG & 4-Laser NIR-iPPG)."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from dashboard.config_manager import (
    REPO_ROOT,
    discover_dataset_folders,
    save_app_config,
)
from dashboard.core.alarms import AlarmManager, AlarmPriority
from dashboard.core.models import AppConfig, FramePacket, PatientInfo, RealtimeMetrics
from dashboard.core.processing.realtime_engine import RealtimeMetricsEngine
from dashboard.core.processing.recorder import SessionRecorder, save_snapshot_to_path
from dashboard.core.sources.base import FrameSource
from dashboard.core.sources.replay_source import ReplaySource, load_dark_std_map, scan_dataset_videos
from dashboard.core.sources.thorlabs_camera import (
    ThorlabsArduinoSource,
    probe_thorlabs_hardware,
)
from dashboard.ui.dialogs import (
    PatientInfoDialog,
    SystemSettingsDialog,
    open_folder_in_explorer,
)
from dashboard.ui.icons import icon_size, svg_icon, svg_pixmap
from dashboard.ui.theme import COLORS, style_pyqtgraph_plot
from dashboard.ui.widgets.roi_viewport import TABULAR_FONT, RoiViewport

LASER_PEN_STYLES = {
    0: Qt.SolidLine,
    1: Qt.DashLine,
    2: Qt.DotLine,
    3: Qt.DashDotLine,
}


def _laser_color(ch_id: int) -> str:
    keys = {0: "laser_786", 1: "laser_520", 2: "laser_787", 3: "laser_1064"}
    return COLORS.get(keys.get(ch_id, "accent_cyan"), COLORS["accent_cyan"])


def _divider() -> QFrame:
    line = QFrame()
    line.setProperty("role", "divider")
    line.setFrameShape(QFrame.HLine)
    return line


def _icon_btn(ico_name: str, tooltip: str, size_px: int = 28, ico_px: int = 15) -> QPushButton:
    btn = QPushButton()
    btn.setProperty("role", "icon_btn")
    btn.setFixedSize(size_px, size_px)
    btn.setIcon(svg_icon(ico_name, COLORS["icon_default"], ico_px))
    btn.setIconSize(icon_size(ico_px))
    btn.setToolTip(tooltip)
    return btn


class LiveTab(QWidget):
    """Clean neutral-gray laboratory acquisition console with icon-driven compact controls."""

    status_message = Signal(str)
    dataset_ready_for_analysis = Signal(str)
    hardware_status_updated = Signal(str, str, str, str)  # cam_txt, cam_lvl, sen_txt, sen_lvl
    roi_updated = Signal(int, int, int, int)

    def __init__(self, config: AppConfig, alarm_mgr: Optional[AlarmManager] = None, parent=None):
        super().__init__(parent)
        self.cfg = config
        self.alarm_mgr = alarm_mgr or AlarmManager()
        self.patient = PatientInfo()
        out_p = Path(self.cfg.acquisition.output_dir)
        self.storage_dir = out_p if out_p.is_absolute() else (REPO_ROOT / out_p)
        self._last_snap_dir = self.storage_dir / "snapshots"
        self.engine = RealtimeMetricsEngine(max_history=360, spatial_window=7)
        self.recorder = SessionRecorder(
            output_dir=self.storage_dir,
            codec=self.cfg.acquisition.video_codec,
            fps_per_channel=max(1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)),
        )

        self._source: Optional[FrameSource] = None
        self._last_metrics: Optional[RealtimeMetrics] = None
        self._rec_start_wall: Optional[float] = None
        self._last_saved_session: Optional[Path] = None
        self._stacked_lasers = False
        self._replay_paused = False
        self._muted_labels: list[QLabel] = []
        self._section_icons: list[tuple[QLabel, str]] = []

        self._build_ui()
        self._populate_datasets()
        self._update_sidebar_text()
        self._update_start_button_state()
        self.refresh_device_status(silent=True)
        self._check_timing_alarm()

        # 30 Hz UI redraw timer decoupled from 120 Hz acquisition
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._on_ui_tick)
        self._ui_timer.start()

    # ------------------------------------------------------------------
    # Clean 2-Zone Layout (Icon-First Controls, Fits 1366x768 Without Scrollbar)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_sidebar())
        outer.addWidget(self._build_monitor_area(), 1)

    def _section_header(self, ico_name: str, title: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        ico = QLabel()
        ico.setStyleSheet("background: transparent;")
        ico.setPixmap(svg_pixmap(ico_name, COLORS["icon_default"], 15))
        self._section_icons.append((ico, ico_name))
        row.addWidget(ico)

        lbl = QLabel(title)
        lbl.setStyleSheet("background: transparent; font-weight: 700;")
        row.addWidget(lbl)
        row.addStretch(1)
        return row

    def _build_sidebar(self) -> QFrame:
        sb = QFrame()
        sb.setProperty("role", "sidebar")
        sb.setFixedWidth(292)

        lay = QVBoxLayout(sb)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # ---- 1. Subject ----
        r1 = self._section_header("user", "ผู้เข้ารับการวัด")
        self.edit_patient_btn = _icon_btn("edit", "แก้ไขข้อมูลผู้เข้ารับการวัด")
        self.edit_patient_btn.clicked.connect(self._open_patient_dialog)
        r1.addWidget(self.edit_patient_btn)
        lay.addLayout(r1)

        self.patient_name_lbl = QLabel("ยังไม่ได้ระบุชื่อ")
        self.patient_name_lbl.setStyleSheet("background: transparent; font-size: 14px; font-weight: 700;")
        lay.addWidget(self.patient_name_lbl)

        self.patient_meta_lbl = QLabel("อายุ -- ปี  ·  -- kg  ·  -- cm")
        self._muted_labels.append(self.patient_meta_lbl)
        lay.addWidget(self.patient_meta_lbl)
        lay.addWidget(_divider())

        # ---- 2. Settings & Storage (Icon Buttons — Zero Text Clipping) ----
        r2 = self._section_header("sliders", "การตั้งค่า")
        self.edit_settings_btn = _icon_btn("settings", "ตั้งค่าระบบ (Camera / Arduino 120 Hz)")
        self.edit_settings_btn.clicked.connect(self._open_settings_dialog)
        r2.addWidget(self.edit_settings_btn)

        self.change_dir_btn = _icon_btn("folder", "เปลี่ยนโฟลเดอร์ปลายทางบันทึกข้อมูล")
        self.change_dir_btn.clicked.connect(self._change_storage_dir)
        r2.addWidget(self.change_dir_btn)
        lay.addLayout(r2)

        self.settings_summary_lbl = QLabel()
        self.settings_summary_lbl.setStyleSheet("background: transparent; font-size: 12.5px;")
        lay.addWidget(self.settings_summary_lbl)

        self.storage_lbl = QLabel()
        self.storage_lbl.setWordWrap(True)
        self._muted_labels.append(self.storage_lbl)
        lay.addWidget(self.storage_lbl)
        lay.addWidget(_divider())

        # ---- 3. Signal Source & Stream ----
        lay.addLayout(self._section_header("video", "แหล่งสัญญาณ"))

        self.source_mode_combo = QComboBox()
        self.source_mode_combo.addItems(["วิดีโอตัวอย่าง (Replay)", "กล้องจริง (CS135MUN + Arduino)"])
        self.source_mode_combo.currentIndexChanged.connect(self._on_source_mode_changed)
        lay.addWidget(self.source_mode_combo)

        ds_row = QHBoxLayout()
        ds_row.setSpacing(6)
        self.dataset_combo = QComboBox()
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_combo_changed)
        ds_row.addWidget(self.dataset_combo, 1)
        self.browse_ds_btn = _icon_btn("folder_open", "เลือกโฟลเดอร์ชุดข้อมูลอื่น", size_px=30, ico_px=15)
        self.browse_ds_btn.clicked.connect(self._browse_dataset)
        ds_row.addWidget(self.browse_ds_btn)
        lay.addLayout(ds_row)

        stream_row = QHBoxLayout()
        stream_row.setSpacing(6)
        self.live_btn = QPushButton("เปิดภาพสด")
        self.live_btn.setIcon(svg_icon("play", COLORS["icon_default"], 14))
        self.live_btn.setIconSize(icon_size(14))
        self.live_btn.clicked.connect(self.toggle_stream)
        stream_row.addWidget(self.live_btn, 1)

        self.pause_btn = QPushButton()
        self.pause_btn.setFixedSize(34, 32)
        self.pause_btn.setIcon(svg_icon("pause", COLORS["icon_default"], 14))
        self.pause_btn.setIconSize(icon_size(14))
        self.pause_btn.setToolTip("หยุดชั่วคราว / เล่นต่อ (Replay)")
        self.pause_btn.setVisible(False)
        self.pause_btn.clicked.connect(self._toggle_replay_pause)
        stream_row.addWidget(self.pause_btn)
        lay.addLayout(stream_row)
        lay.addWidget(_divider())

        # ---- 4. Countdown Timer & Single Stability Pill (Icon + Status) ----
        t4 = QLabel("เวลาบันทึกที่เหลือ")
        t4.setAlignment(Qt.AlignCenter)
        self._muted_labels.append(t4)
        lay.addWidget(t4)

        self.timer_lbl = QLabel("--:--")
        self.timer_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.timer_lbl)

        self.stability_pill_frame = QFrame()
        self.stability_pill_frame.setObjectName("stabilityPill")
        sp_lay = QHBoxLayout(self.stability_pill_frame)
        sp_lay.setContentsMargins(10, 6, 10, 6)
        sp_lay.setSpacing(6)
        sp_lay.setAlignment(Qt.AlignCenter)

        self.stability_ico = QLabel()
        self.stability_ico.setStyleSheet("background: transparent;")
        self.stability_lbl = QLabel("รอเปิดภาพสด")
        self.stability_lbl.setStyleSheet("background: transparent; font-weight: 600;")
        sp_lay.addWidget(self.stability_ico)
        sp_lay.addWidget(self.stability_lbl)
        lay.addWidget(self.stability_pill_frame)

        lay.addStretch(1)

        # ---- Primary Record Action ----
        rec_row = QHBoxLayout()
        rec_row.setSpacing(6)
        self.start_rec_btn = QPushButton("เริ่มบันทึก (START)")
        self.start_rec_btn.setIconSize(icon_size(16))
        self.start_rec_btn.setMinimumHeight(42)
        self.start_rec_btn.clicked.connect(self._on_start_record_clicked)
        rec_row.addWidget(self.start_rec_btn, 3)

        self.abort_rec_btn = QPushButton()
        self.abort_rec_btn.setProperty("accent", "danger")
        self.abort_rec_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 16))
        self.abort_rec_btn.setIconSize(icon_size(16))
        self.abort_rec_btn.setToolTip("หยุดบันทึกทันที")
        self.abort_rec_btn.setMinimumHeight(42)
        self.abort_rec_btn.setFixedWidth(44)
        self.abort_rec_btn.setVisible(False)
        self.abort_rec_btn.clicked.connect(lambda: self._finish_recording(auto_completed=False))
        rec_row.addWidget(self.abort_rec_btn)
        lay.addLayout(rec_row)

        # Tactile Secondary Tool Strip (clearly visible pill buttons)
        sub_row = QHBoxLayout()
        sub_row.setSpacing(6)

        self.dark_btn = QPushButton("Dark")
        self.dark_btn.setProperty("role", "tool_pill")
        self.dark_btn.setIcon(svg_icon("dark_frame", COLORS["icon_default"], 14))
        self.dark_btn.setIconSize(icon_size(14))
        self.dark_btn.setToolTip("เก็บ Dark Frame (120 เฟรม) หรือโหลดไฟล์ dark_frame_CH*.npy")
        self.dark_btn.setStyleSheet("QPushButton::menu-indicator { image: none; }")
        self.dark_btn.setMenu(self._build_dark_frame_menu())
        sub_row.addWidget(self.dark_btn, 1)

        self.snap_btn = QPushButton("Snap")
        self.snap_btn.setProperty("role", "tool_pill")
        self.snap_btn.setIcon(svg_icon("camera", COLORS["icon_default"], 14))
        self.snap_btn.setIconSize(icon_size(14))
        self.snap_btn.setToolTip("บันทึกภาพนิ่ง PNG (เลือกโฟลเดอร์และตั้งชื่อไฟล์ได้)")
        self.snap_btn.clicked.connect(self._take_snapshot)
        sub_row.addWidget(self.snap_btn, 1)

        self.goto_lab_btn = QPushButton("วิเคราะห์")
        self.goto_lab_btn.setProperty("role", "tool_pill")
        self.goto_lab_btn.setIcon(svg_icon("chart_arrow", COLORS["icon_default"], 14))
        self.goto_lab_btn.setIconSize(icon_size(14))
        self.goto_lab_btn.setToolTip("ส่งชุดข้อมูลไปหน้าวิเคราะห์ 2D LSCI & SPG/iPPG")
        self.goto_lab_btn.clicked.connect(self._send_current_to_analysis)
        sub_row.addWidget(self.goto_lab_btn, 1)

        lay.addLayout(sub_row)
        return sb

    def _build_dark_frame_menu(self) -> QMenu:
        menu = QMenu(self)
        c = COLORS["icon_default"]
        cap_act = QAction(svg_icon("dark_frame", c, 14), "เก็บ Dark Frame ใหม่ (120 เฟรม)...", self)
        cap_act.triggered.connect(self._capture_dark_frame)
        menu.addAction(cap_act)

        load_act = QAction(svg_icon("folder_open", c, 14), "โหลดโฟลเดอร์ Dark Frame (.npy)...", self)
        load_act.triggered.connect(self._load_dark_frame_folder)
        menu.addAction(load_act)
        return menu

    def _build_monitor_area(self) -> QWidget:
        area = QWidget()
        lay = QVBoxLayout(area)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.setHandleWidth(6)

        # ---- Top: Optical Camera Feed ----
        self.viewport = RoiViewport()
        self.viewport.roi_changed.connect(self._on_roi_changed)
        self.viewport.active_channel_changed.connect(self._on_signal_channel_changed)
        vsplit.addWidget(self.viewport)

        # ---- Bottom: Dual Clinical Waveforms (cPPG + 4-Laser NIR-iPPG) ----
        mon = QWidget()
        mon_lay = QVBoxLayout(mon)
        mon_lay.setContentsMargins(0, 2, 0, 0)
        mon_lay.setSpacing(6)

        # Band 1: cPPG Waveform + Big Numeric HR / SpO2
        row_cppg = QHBoxLayout()
        row_cppg.setSpacing(10)

        self.plot_cppg = pg.PlotWidget()
        self.plot_cppg.showGrid(x=True, y=True, alpha=0.14)
        self.plot_cppg.getAxis("bottom").setStyle(showValues=False)
        self.curve_cppg = self.plot_cppg.plot()
        row_cppg.addWidget(self.plot_cppg, 5)

        vitals_col = QWidget()
        vitals_col.setFixedWidth(160)
        vl = QVBoxLayout(vitals_col)
        vl.setContentsMargins(4, 4, 2, 4)
        vl.setSpacing(2)

        hr_hdr = QHBoxLayout()
        hr_hdr.setSpacing(5)
        self._hr_ico = QLabel()
        self._hr_ico.setStyleSheet("background: transparent;")
        self._hr_cap = QLabel("HR (BPM)")
        hr_hdr.addWidget(self._hr_ico)
        hr_hdr.addWidget(self._hr_cap)
        hr_hdr.addStretch(1)
        vl.addLayout(hr_hdr)

        self.hr_big_lbl = QLabel("--")
        vl.addWidget(self.hr_big_lbl)

        spo2_hdr = QHBoxLayout()
        spo2_hdr.setSpacing(5)
        self._spo2_ico = QLabel()
        self._spo2_ico.setStyleSheet("background: transparent;")
        self._spo2_cap = QLabel("SpO2 (%)")
        spo2_hdr.addWidget(self._spo2_ico)
        spo2_hdr.addWidget(self._spo2_cap)
        spo2_hdr.addStretch(1)
        vl.addLayout(spo2_hdr)

        self.spo2_big_lbl = QLabel("--")
        vl.addWidget(self.spo2_big_lbl)
        vl.addStretch(1)
        row_cppg.addWidget(vitals_col)

        mon_lay.addLayout(row_cppg, 1)

        # Band 2: 4-Laser NIR-iPPG Waveform + Compact 4-Laser Channel Controls
        row_ippg = QHBoxLayout()
        row_ippg.setSpacing(10)

        self.plot_ippg = pg.PlotWidget()
        self.plot_ippg.setXLink(self.plot_cppg)
        self.plot_ippg.showGrid(x=True, y=True, alpha=0.14)
        self._ippg_curves: dict[int, pg.PlotDataItem] = {}
        for ch in self.cfg.channels:
            self._ippg_curves[ch.channel_id] = self.plot_ippg.plot()
        row_ippg.addWidget(self.plot_ippg, 5)

        lasers_col = QWidget()
        lasers_col.setFixedWidth(160)
        ll = QVBoxLayout(lasers_col)
        ll.setContentsMargins(4, 2, 2, 2)
        ll.setSpacing(3)

        l_hdr = QHBoxLayout()
        l_hdr.setSpacing(4)
        l_cap = QLabel("NIR-iPPG")
        l_cap.setStyleSheet("background: transparent; font-size: 12px; font-weight: 700;")
        l_hdr.addWidget(l_cap)
        l_hdr.addStretch(1)

        self.clear_graph_btn = _icon_btn("eraser", "ล้างกราฟเริ่มวาดใหม่ทันที", size_px=24, ico_px=13)
        self.clear_graph_btn.clicked.connect(self._clear_live_graphs)
        l_hdr.addWidget(self.clear_graph_btn)

        self.stack_btn = _icon_btn("stacked_rows", "สลับแสดงซ้อนทับ / แยก 4 แถว (Stacked)", size_px=24, ico_px=13)
        self.stack_btn.setCheckable(True)
        self.stack_btn.toggled.connect(self._on_stack_mode_toggled)
        l_hdr.addWidget(self.stack_btn)
        ll.addLayout(l_hdr)

        self._laser_chks: dict[int, QCheckBox] = {}
        for ch in self.cfg.channels:
            chk = QCheckBox(f"{ch.wavelength_nm} nm · CH{ch.channel_id}")
            chk.setChecked(True)
            ll.addWidget(chk)
            self._laser_chks[ch.channel_id] = chk

        self.tech_mini_lbl = QLabel("K --  ·  0 fps")
        self._muted_labels.append(self.tech_mini_lbl)
        ll.addWidget(self.tech_mini_lbl)

        ll.addStretch(1)
        row_ippg.addWidget(lasers_col)

        mon_lay.addLayout(row_ippg, 1)

        vsplit.addWidget(mon)
        vsplit.setSizes([315, 375])
        lay.addWidget(vsplit, 1)

        self.refresh_theme()
        return area

    # ------------------------------------------------------------------
    # Theme & Icon Synchronization
    # ------------------------------------------------------------------
    def refresh_theme(self) -> None:
        ico_c = COLORS["icon_default"]
        for lbl in self._muted_labels:
            lbl.setStyleSheet(f"background: transparent; color: {COLORS['text_muted']}; font-size: 12px;")

        for ico_lbl, ico_name in self._section_icons:
            ico_lbl.setPixmap(svg_pixmap(ico_name, ico_c, 15))

        self.edit_patient_btn.setIcon(svg_icon("edit", ico_c, 15))
        self.edit_settings_btn.setIcon(svg_icon("settings", ico_c, 15))
        self.change_dir_btn.setIcon(svg_icon("folder", ico_c, 15))
        self.browse_ds_btn.setIcon(svg_icon("folder_open", ico_c, 15))
        self.dark_btn.setIcon(svg_icon("dark_frame", ico_c, 14))
        self.dark_btn.setMenu(self._build_dark_frame_menu())
        self.snap_btn.setIcon(svg_icon("camera", ico_c, 14))
        self.goto_lab_btn.setIcon(svg_icon("chart_arrow", ico_c, 14))
        self.clear_graph_btn.setIcon(svg_icon("eraser", ico_c, 13))
        self.stack_btn.setIcon(
            svg_icon("stacked_rows", COLORS["action_start"] if self._stacked_lasers else ico_c, 13)
        )
        self.abort_rec_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 16))
        self._refresh_live_btn_visual()

        self._hr_ico.setPixmap(svg_pixmap("heart_pulse", COLORS["cppg_red"], 14))
        self._hr_cap.setStyleSheet(
            f"background: transparent; color: {COLORS['cppg_red']}; font-size: 12px; font-weight: 700;"
        )
        self.hr_big_lbl.setStyleSheet(
            f"background: transparent; font-family: {TABULAR_FONT}; font-size: 32px; font-weight: 700; color: {COLORS['cppg_red']};"
        )
        self._spo2_ico.setPixmap(svg_pixmap("droplet", COLORS["accent_cyan"], 14))
        self._spo2_cap.setStyleSheet(
            f"background: transparent; color: {COLORS['accent_cyan']}; font-size: 12px; font-weight: 700;"
        )
        self.spo2_big_lbl.setStyleSheet(
            f"background: transparent; font-family: {TABULAR_FONT}; font-size: 24px; font-weight: 700; color: {COLORS['accent_cyan']};"
        )
        self.tech_mini_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-family: {TABULAR_FONT}; font-size: 12px;"
        )

        # Plots & explicit axis/text re-theming (with AAMI HE75 explicit physical units)
        self.plot_cppg.setBackground(COLORS["bg_input"])
        self.plot_ippg.setBackground(COLORS["bg_input"])
        style_pyqtgraph_plot(self.plot_cppg.getPlotItem())
        style_pyqtgraph_plot(self.plot_ippg.getPlotItem())

        self.plot_cppg.setLabel("left", "cPPG (a.u.)", color=COLORS["cppg_red"])
        self.plot_ippg.setLabel("left", "NIR-iPPG (Z-score)", color=COLORS["text_primary"])
        self.plot_ippg.setLabel("bottom", "เวลา (วินาที)", color=COLORS["text_muted"])

        self.curve_cppg.setPen(pg.mkPen(COLORS["cppg_red"], width=2.0))
        for ch_id, curve in self._ippg_curves.items():
            col = _laser_color(ch_id)
            curve.setPen(pg.mkPen(col, width=1.8, style=LASER_PEN_STYLES.get(ch_id, Qt.SolidLine)))
            if ch_id in self._laser_chks:
                self._laser_chks[ch_id].setStyleSheet(
                    f"background: transparent; color: {col}; font-weight: 600; font-size: 12px;"
                )

        self._set_timer_style(active=self.recorder.active)
        self._update_stability_pill()
        self._update_start_button_state()
        self.viewport.refresh_theme()

    def _refresh_live_btn_visual(self) -> None:
        running = self._source is not None and self._source.is_running()
        is_hw = isinstance(self._source, ThorlabsArduinoSource)
        is_replay = isinstance(self._source, ReplaySource)
        if running:
            self.live_btn.setText("หยุดเลเซอร์ / ภาพสด" if is_hw else "หยุดภาพสด")
            self.live_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 14))
            self.live_btn.setProperty("accent", "danger")
        else:
            self.live_btn.setText("เปิดภาพสด")
            self.live_btn.setIcon(svg_icon("play", COLORS["icon_default"], 14))
            self.live_btn.setProperty("accent", "")
            self._replay_paused = False
        self.pause_btn.setVisible(running and is_replay)
        self.pause_btn.setIcon(
            svg_icon("play" if self._replay_paused else "pause", COLORS["icon_default"], 14)
        )
        self.live_btn.style().unpolish(self.live_btn)
        self.live_btn.style().polish(self.live_btn)

    def _toggle_replay_pause(self) -> None:
        if isinstance(self._source, ReplaySource) and self._source.is_running():
            self._replay_paused = not self._replay_paused
            self._source.set_paused(self._replay_paused)
            self._refresh_live_btn_visual()

    def _clear_live_graphs(self) -> None:
        self.engine.reset_history()
        self.curve_cppg.clear()
        for c in self._ippg_curves.values():
            c.clear()
        self.status_message.emit("ล้างกราฟเรียลไทม์แล้ว")

    def _set_timer_style(self, active: bool) -> None:
        fg = COLORS["alarm_med"] if active else COLORS["text_primary"]
        self.timer_lbl.setStyleSheet(
            f"background: transparent; font-family: {TABULAR_FONT}; font-size: 40px; font-weight: 700; color: {fg};"
        )

    def _update_stability_pill(self) -> None:
        m = self._last_metrics
        if m is None or self._source is None or not self._source.is_running():
            fg, bg, bd = COLORS["text_muted"], COLORS["bg_card"], COLORS["border"]
            ico, txt = "circle_idle", "รอเปิดภาพสด"
        elif m.clip_pct >= 5.0:
            fg, bg, bd = COLORS["alarm_high"], COLORS["alarm_high_bg"], COLORS["alarm_high"]
            ico, txt = "sun_clip", f"แสงอิ่มตัว ({m.clip_pct:.1f}%)"
        elif not m.is_hand_stable:
            fg, bg, bd = COLORS["alarm_med"], COLORS["alarm_med_bg"], COLORS["alarm_med"]
            ico, txt = "alert_triangle", "มือขยับ — รอให้กราฟนิ่ง"
        else:
            fg, bg, bd = COLORS["accent_green"], COLORS["ok_green_bg"], COLORS["accent_green"]
            ico, txt = "check_circle", "มือนิ่ง — พร้อมบันทึก"

        self.stability_ico.setPixmap(svg_pixmap(ico, fg, 15))
        self.stability_lbl.setText(txt)
        self.stability_lbl.setStyleSheet(f"background: transparent; color: {fg}; font-weight: 700; font-size: 12.5px;")
        self.stability_pill_frame.setStyleSheet(
            f"#stabilityPill {{ background-color: {bg}; border: 1px solid {bd}; border-radius: 14px; }}"
        )

    # ------------------------------------------------------------------
    # Dialogs, Config & Device Status
    # ------------------------------------------------------------------
    def _open_patient_dialog(self) -> None:
        dlg = PatientInfoDialog(self.patient, parent=self)
        if dlg.exec():
            self.patient = dlg.get_patient_info()
            self._update_sidebar_text()
            self._update_start_button_state()
            self.status_message.emit(f"บันทึกข้อมูลคนไข้: {self.patient.full_name}")

    def _open_settings_dialog(self) -> None:
        dlg = SystemSettingsDialog(self.cfg, fpn_enabled=self.engine.fpn_enabled, parent=self)
        dlg.live_applied.connect(self._apply_updated_settings)
        if dlg.exec():
            cfg, fpn_en = dlg.apply_to_config()
            self._apply_updated_settings(cfg, fpn_en, save_disk=True)

    def _apply_updated_settings(self, cfg: AppConfig, fpn_en: bool, save_disk: bool = False) -> None:
        self.cfg = cfg
        self.engine.fpn_enabled = fpn_en
        self.recorder.codec = self.cfg.acquisition.video_codec
        self.recorder.fps_per_channel = max(
            1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)
        )
        if self._source is not None:
            self._source.apply_camera_settings(self.cfg.camera)
        if save_disk:
            save_app_config(self.cfg)
            self.status_message.emit("บันทึกการตั้งค่าลง config.yaml แล้ว")
        else:
            self.status_message.emit(
                f"ปรับใช้ค่าสดแล้ว (Exp={self.cfg.camera.exposure_time_us} µs, Gain={self.cfg.camera.gain})"
            )
        self._update_sidebar_text()
        self._check_timing_alarm()

    def _change_storage_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "เลือกโฟลเดอร์ปลายทางสำหรับบันทึกข้อมูล", str(self.storage_dir)
        )
        if folder:
            self.storage_dir = Path(folder)
            self.recorder.base_dir = self.storage_dir
            self.cfg.acquisition.output_dir = str(self.storage_dir)
            save_app_config(self.cfg)
            self._update_sidebar_text()
            self.status_message.emit(f"เปลี่ยนโฟลเดอร์ปลายทางเป็น: {self.storage_dir}")

    def _update_sidebar_text(self) -> None:
        if self.patient.is_valid:
            self.patient_name_lbl.setText(self.patient.display_title)
            site_short = self.patient.measurement_site.split("(")[0].strip()
            cond_short = self.patient.protocol_condition.split("(")[0].strip()
            self.patient_meta_lbl.setText(
                f"อายุ {self.patient.age} ปี · {site_short} · {cond_short}"
            )
        else:
            self.patient_name_lbl.setText("ยังไม่ได้ระบุผู้รับการวัด")
            self.patient_meta_lbl.setText("กดปุ่มดินสอเพื่อกรอก Subject ID / ข้อมูล")

        exp_ms = self.cfg.camera.exposure_time_us / 1000.0
        self.settings_summary_lbl.setText(
            f"{self.cfg.acquisition.target_fps} Hz  ·  Exp {exp_ms:.1f} ms  ·  {self.cfg.acquisition.duration_s}s"
        )
        s = str(self.storage_dir)
        if len(s) > 32:
            s = "..." + s[-29:]
        self.storage_lbl.setText(s)

    def _check_timing_alarm(self) -> None:
        over = (self.cfg.acquisition.target_fps >= 120) and (self.cfg.camera.exposure_time_us > 7200)
        self.alarm_mgr.set_condition(
            "EXP_120HZ",
            active=over,
            priority=AlarmPriority.MEDIUM,
            message=f"Exposure {self.cfg.camera.exposure_time_us} µs เกิน 7.2 ms (120 Hz)",
        )

    def refresh_device_status(self, silent: bool = False) -> None:
        diag = probe_thorlabs_hardware()
        is_replay = self.source_mode_combo.currentIndex() == 0

        if diag.detected_cameras:
            cam_txt, cam_lvl = f"{diag.detected_cameras[0]}", "ok"
            self.alarm_mgr.set_condition("NO_CAMERA", active=False)
        elif is_replay:
            cam_txt, cam_lvl = "Replay", "normal"
            self.alarm_mgr.set_condition("NO_CAMERA", active=False)
        else:
            cam_txt, cam_lvl = "No Cam", "high"
            self.alarm_mgr.set_condition(
                "NO_CAMERA",
                active=True,
                priority=AlarmPriority.HIGH,
                message="ไม่พบกล้อง CS135MUN (ปิด ThorImageCAM แล้วเช็กสาย USB)",
            )

        if diag.serial_ports:
            sen_txt, sen_lvl = f"{diag.serial_ports[0][0]}", "ok"
            self.alarm_mgr.set_condition("NO_ARDUINO", active=False)
        elif is_replay:
            sen_txt, sen_lvl = "Sim", "normal"
            self.alarm_mgr.set_condition("NO_ARDUINO", active=False)
        else:
            sen_txt, sen_lvl = "No COM", "med"
            self.alarm_mgr.set_condition(
                "NO_ARDUINO",
                active=True,
                priority=AlarmPriority.MEDIUM,
                message="ไม่พบพอร์ต Arduino 120 Hz",
            )

        self.hardware_status_updated.emit(cam_txt, cam_lvl, sen_txt, sen_lvl)
        if not silent:
            self.status_message.emit(
                f"รีเฟรชอุปกรณ์แล้ว — กล้อง {len(diag.detected_cameras)} ตัว, COM {len(diag.serial_ports)} ช่อง"
            )

    def _update_start_button_state(self) -> None:
        if self.recorder.active:
            self.start_rec_btn.setText(f"กำลังบันทึก ({self.recorder.frame_count})")
            self.start_rec_btn.setIcon(svg_icon("record", "#FFFFFF", 16))
            self.start_rec_btn.setProperty("accent", "recording")
            self.abort_rec_btn.setVisible(True)
        else:
            self.start_rec_btn.setText("เริ่มบันทึก (START)")
            self.start_rec_btn.setIcon(svg_icon("record", "#FFFFFF", 16))
            self.start_rec_btn.setProperty("accent", "start_ready")
            self.abort_rec_btn.setVisible(False)
        self.start_rec_btn.style().unpolish(self.start_rec_btn)
        self.start_rec_btn.style().polish(self.start_rec_btn)

    # ------------------------------------------------------------------
    # Dataset & Stream Control
    # ------------------------------------------------------------------
    def _populate_datasets(self) -> None:
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        folders = discover_dataset_folders()
        if not folders and self.cfg.default_dataset_dir:
            folders = [Path(self.cfg.default_dataset_dir)]
        for f in folders:
            self.dataset_combo.addItem(f.name, str(f))
        for i in range(self.dataset_combo.count()):
            if "flowat1mm_3ms" in self.dataset_combo.itemText(i):
                self.dataset_combo.setCurrentIndex(i)
                break
        self.dataset_combo.blockSignals(False)

    def _on_dataset_combo_changed(self, _idx: int) -> None:
        ds_path = self.dataset_combo.currentData()
        if ds_path and isinstance(self._source, ReplaySource) and self._source.is_running():
            self.engine.reset_history()
            self._source.set_dataset_dir(Path(ds_path))
            self.viewport.set_available_channels(self._source.loaded_channels)
            self.status_message.emit(f"เปลี่ยนชุดข้อมูล Replay เป็น: {Path(ds_path).name}")

    def _browse_dataset(self) -> None:
        start = self.dataset_combo.currentData() or str(REPO_ROOT)
        folder = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ชุดข้อมูล", start)
        if folder:
            p = Path(folder)
            self.dataset_combo.addItem(p.name, str(p))
            self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)
            if isinstance(self._source, ReplaySource):
                self._source.set_dataset_dir(p)
                self.viewport.set_available_channels(self._source.loaded_channels)

    def _on_source_mode_changed(self, idx: int) -> None:
        is_replay = idx == 0
        self.dataset_combo.setVisible(is_replay)
        self.browse_ds_btn.setVisible(is_replay)
        if self._source is not None and self._source.is_running():
            self.stop_stream()
        self.refresh_device_status(silent=True)

    def _on_stack_mode_toggled(self, checked: bool) -> None:
        self._stacked_lasers = checked
        self.stack_btn.setIcon(
            svg_icon("stacked_rows", COLORS["action_start"] if checked else COLORS["icon_default"], 13)
        )

    def _on_roi_changed(self, x: int, y: int, w: int, h: int) -> None:
        self.engine.set_roi(x, y, w, h)
        self.roi_updated.emit(x, y, w, h)

    def _on_signal_channel_changed(self, ch_id: int) -> None:
        self.engine.active_signal_channel = ch_id

    def toggle_stream(self) -> None:
        if self._source is not None and self._source.is_running():
            self.stop_stream()
        else:
            self.start_stream()

    def start_stream(self) -> None:
        self.stop_stream()
        self.engine.reset_history()
        self.alarm_mgr.set_condition("HARDWARE_FAULT", active=False)

        use_hardware = self.source_mode_combo.currentIndex() == 1
        if use_hardware:
            self._source = ThorlabsArduinoSource(
                self.cfg.camera, self.cfg.arduino, self.cfg.channels, parent=self
            )
        else:
            ds_path = self.dataset_combo.currentData()
            if not ds_path:
                QMessageBox.warning(self, "ไม่พบชุดข้อมูล", "กรุณาเลือกโฟลเดอร์วิดีโอตัวอย่างก่อน")
                return
            src = ReplaySource(ds_path, self.cfg.channels, parent=self)
            src.set_loop(True)
            self.viewport.set_available_channels(src.loaded_channels)
            self._source = src

        self._source.frame_ready.connect(self._on_frame_packet)
        self._source.status_changed.connect(self.status_message.emit)
        self._source.error_occurred.connect(self._on_source_error)
        self._source.dark_frame_captured.connect(self._on_dark_frame_captured)
        self._source.start_stream()
        self.viewport.set_stream_state("live_laser" if use_hardware else "replay")
        self._refresh_live_btn_visual()

    def stop_stream(self) -> None:
        if self.recorder.active:
            self._finish_recording(auto_completed=False)
        if self._source is not None:
            self._source.stop_stream()
            self._source.deleteLater()
            self._source = None
        self.alarm_mgr.set_condition("HAND_MOTION", active=False)
        self.alarm_mgr.set_condition("SENSOR_SATURATED", active=False)
        self.viewport.set_stream_state("standby")
        self._refresh_live_btn_visual()
        self._update_stability_pill()

    def _on_source_error(self, msg: str) -> None:
        self.alarm_mgr.set_condition(
            "HARDWARE_FAULT", active=True, priority=AlarmPriority.HIGH, message=msg
        )
        self.status_message.emit(f"Error: {msg}")
        QMessageBox.warning(self, "อุปกรณ์ขัดข้อง", msg)
        self.stop_stream()

    def _on_dark_frame_captured(self, ch_id: int, std_map) -> None:
        self.engine.set_dark_map(ch_id, std_map)
        n_dark = len(self.engine.dark_maps)
        self.dark_btn.setText(f"Dark {n_dark}/4")
        self.dark_btn.setToolTip(
            f"โหลด Dark Frame FPN แล้ว {n_dark} ช่อง — คลิกเพื่อเก็บใหม่หรือโหลดโฟลเดอร์อื่น"
        )

    def _load_dark_frame_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "เลือกโฟลเดอร์ที่มีไฟล์ dark_frame_CH*.npy", str(self.storage_dir)
        )
        if not folder:
            return
        _, dark_paths, _ = scan_dataset_videos(Path(folder), self.cfg.channels)
        loaded = 0
        for ch_id, dp in dark_paths.items():
            dmap = load_dark_std_map(dp)
            if dmap is not None:
                self.engine.set_dark_map(ch_id, dmap)
                loaded += 1
        if loaded > 0:
            n_dark = len(self.engine.dark_maps)
            self.dark_btn.setText(f"Dark {n_dark}/4")
            self.status_message.emit(f"โหลด Dark Frame FPN สำเร็จ {loaded} ช่องจาก {Path(folder).name}")
        else:
            QMessageBox.warning(
                self, "ไม่พบ Dark Frame", "ไม่พบไฟล์ dark_frame_CH*.npy ในโฟลเดอร์ที่เลือก"
            )

    def _capture_dark_frame(self) -> None:
        if self._source is None or not self._source.is_running():
            self.status_message.emit("กรุณากดเปิดภาพสดก่อนเก็บ Dark Frame")
            return
        if isinstance(self._source, ThorlabsArduinoSource):
            reply = QMessageBox.question(
                self,
                "เตรียมเก็บ Dark Frame (FPN Calibration)",
                "กรุณาปิดฝาเลนส์กล้องหรือปิดแสงเลเซอร์ให้สนิทก่อนเริ่มเก็บ Dark Frame\n"
                "ระบบจะเก็บ 120 เฟรม (30 เฟรมต่อเลเซอร์ทั้ง 4 ช่อง)\n\n"
                "พร้อมเริ่มเก็บเลยหรือไม่?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self._source.capture_dark_frames(120)
        else:
            self._source.capture_dark_frames(120)

    def _take_snapshot(self) -> None:
        img = self.viewport.get_current_image()
        if img is None:
            self.status_message.emit("ยังไม่มีภาพจากกล้องสำหรับบันทึก Snapshot")
            return
        self._last_snap_dir.mkdir(parents=True, exist_ok=True)
        tag = self.patient.folder_token or "snapshot"
        ch_id = self.viewport._selected_channel
        wl = self.cfg.wavelength_for_channel(ch_id)
        default_name = f"{tag}_CH{ch_id}_{wl}nm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "บันทึกภาพนิ่ง (Snapshot PNG)",
            str(self._last_snap_dir / default_name),
            "PNG Image (*.png)",
        )
        if not chosen:
            return
        try:
            saved = save_snapshot_to_path(img, chosen)
            self._last_snap_dir = saved.parent
            self.status_message.emit(f"บันทึกภาพ Snapshot แล้ว: {saved}")
        except Exception as exc:
            QMessageBox.warning(self, "บันทึกภาพไม่สำเร็จ", str(exc))

    # ------------------------------------------------------------------
    # Recording Lifecycle
    # ------------------------------------------------------------------
    def _on_start_record_clicked(self) -> None:
        if self.recorder.active:
            return
        if not self.patient.is_valid:
            self._open_patient_dialog()
            if not self.patient.is_valid:
                return
        if self._source is None or not self._source.is_running():
            self.start_stream()

        m = self._last_metrics
        warnings: list[str] = []
        if m is not None and not m.is_hand_stable:
            warnings.append("• มือยังไม่นิ่ง กราฟยังแกว่งอยู่")
        if m is not None and not m.is_exposure_ok:
            warnings.append(f"• ภาพมีความอิ่มตัว (Clip {m.clip_pct:.1f}%)")
        if warnings:
            reply = QMessageBox.warning(
                self,
                "ตรวจสอบความพร้อมก่อนบันทึก",
                "พบข้อควรระวัง:\n" + "\n".join(warnings) + "\n\nต้องการบันทึกต่อหรือไม่?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self.recorder.base_dir = self.storage_dir
        self.recorder.codec = self.cfg.acquisition.video_codec
        out_dir = self.recorder.start(patient=self.patient)
        self._rec_start_wall = time.perf_counter()
        self._set_timer_style(active=True)
        self._update_start_button_state()
        self.status_message.emit(f"กำลังบันทึกไปที่: {out_dir}")

    def _finish_recording(self, auto_completed: bool) -> None:
        self.recorder.save_dark_maps(self.engine.dark_maps)
        saved_dir = self.recorder.stop()
        self._rec_start_wall = None
        self.timer_lbl.setText("--:--")
        self._set_timer_style(active=False)
        self._update_start_button_state()

        if saved_dir is not None:
            self._last_saved_session = saved_dir
            self.dataset_combo.addItem(saved_dir.name, str(saved_dir))
            self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)
            self.status_message.emit(f"บันทึกเสร็จแล้ว: {saved_dir.name}")
            if auto_completed:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Information)
                box.setWindowTitle("บันทึกเสร็จสิ้น")
                box.setText(
                    f"บันทึกครบเวลาแล้ว ({self.recorder.frame_count} เฟรม)\nตำแหน่งไฟล์:\n{saved_dir}"
                )
                analyze_btn = box.addButton("เปิดหน้าวิเคราะห์", QMessageBox.AcceptRole)
                open_btn = box.addButton("เปิดโฟลเดอร์", QMessageBox.ActionRole)
                box.addButton("ปิด", QMessageBox.RejectRole)
                box.exec()
                if box.clickedButton() == analyze_btn:
                    self.dataset_ready_for_analysis.emit(str(saved_dir))
                elif box.clickedButton() == open_btn:
                    open_folder_in_explorer(saved_dir)

    def _send_current_to_analysis(self) -> None:
        target = str(self._last_saved_session) if self._last_saved_session else self.dataset_combo.currentData()
        if target:
            self.dataset_ready_for_analysis.emit(str(target))

    # ------------------------------------------------------------------
    # Frame Ingestion & 30 Hz UI Redraw
    # ------------------------------------------------------------------
    def _on_frame_packet(self, pkt: FramePacket) -> None:
        self.viewport.update_frame(pkt.channel_id, pkt.wavelength_nm, pkt.image)
        self._last_metrics = self.engine.process(pkt)
        if self.recorder.active:
            self.recorder.write_frame(pkt)

    def _on_ui_tick(self) -> None:
        self.viewport.refresh_display()

        if self.recorder.active and self._rec_start_wall is not None:
            elapsed = time.perf_counter() - self._rec_start_wall
            rem = max(0.0, float(self.cfg.acquisition.duration_s) - elapsed)
            self.timer_lbl.setText(f"{int(rem) // 60:02d}:{int(rem) % 60:02d}")
            self.start_rec_btn.setText(f"กำลังบันทึก ({self.recorder.frame_count})")
            if rem <= 0.0:
                self._finish_recording(auto_completed=True)

        m = self._last_metrics
        if m is None:
            return

        self.hr_big_lbl.setText(f"{m.hr_bpm:.0f}" if m.hr_bpm > 0 else "--")
        self.spo2_big_lbl.setText(f"{m.spo2:.0f}" if m.spo2 > 0 else "--")
        self.tech_mini_lbl.setText(f"K {m.spatial_k:.2f} · {m.live_fps:.0f} fps")
        self.viewport.update_exposure_readout(m.mean_intensity, m.max_intensity, m.clip_pct)
        self._update_stability_pill()

        # Keep hand-stability strictly in Tab 1's stability pill (avoid duplicating across Tab 2/3).
        # Reserve top-bar global alarms for real hardware/exposure/saturation faults.
        self.alarm_mgr.set_condition("HAND_MOTION", active=False)
        if m.clip_pct >= 5.0:
            self.alarm_mgr.set_condition(
                "SENSOR_SATURATED",
                active=True,
                priority=AlarmPriority.HIGH,
                message=f"แสงอิ่มตัว {m.clip_pct:.1f}% — ลด Exposure",
            )
        else:
            self.alarm_mgr.set_condition("SENSOR_SATURATED", active=False)

        # Graph 1: cPPG
        t_c, y_c = self.engine.get_cppg_series(window_s=10.0)
        if len(t_c) >= 2:
            self.curve_cppg.setData(t_c, y_c)

        # Graph 2: 4-Laser NIR-iPPG
        all_ippg = self.engine.get_all_ippg_series(window_s=10.0, normalize=True)
        slot = 0
        for ch_id, curve in sorted(self._ippg_curves.items()):
            chk = self._laser_chks.get(ch_id)
            if (chk is not None and not chk.isChecked()) or ch_id not in all_ippg:
                curve.clear()
                continue
            _, t_i, y_i = all_ippg[ch_id]
            if self._stacked_lasers:
                curve.setData(t_i, y_i * 0.45 + slot * 3.2)
                slot += 1
            else:
                curve.setData(t_i, y_i)

    def shutdown(self) -> None:
        self._ui_timer.stop()
        self.stop_stream()
