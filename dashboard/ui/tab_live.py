"""Tab 1: Neutral-Gray Lab Acquisition Console (Icon-First Clean Sidebar + cPPG & 4-Laser NIR-iPPG)."""

from __future__ import annotations

import threading
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, QTimer, Signal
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
from dashboard.core.models import (
    AppConfig,
    FramePacket,
    PatientInfo,
    RealtimeMetrics,
    max_safe_exposure_us,
)
from dashboard.core.processing.realtime_engine import RealtimeMetricsEngine
from dashboard.core.processing.recorder import (
    SessionRecorder,
    save_snapshot_to_path,
    transcode_raw_session,
)
from dashboard.core.runtime_guard import LOGGER, RecordingGcGuard, UiTickProfiler
from dashboard.core.sources.base import FrameSource
from dashboard.core.sources.replay_source import ReplaySource, load_dark_std_map, scan_dataset_videos
from dashboard.core.sources.thorlabs_camera import (
    HardwareDiagnostics,
    HardwareProbeWorker,
    ThorlabsArduinoSource,
)
from dashboard.core.sources.webcam_source import WebcamSource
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


def _is_qthread_running(worker: Optional[QThread]) -> bool:
    if worker is None:
        return False
    try:
        return worker.isRunning()
    except RuntimeError:
        return False


class _TranscodeWorker(QThread):
    """Background worker draining slow-disk spool (if needed) and converting raw_spool.bin to .mkv."""

    progress = Signal(int, str)
    finished_transcode = Signal(object, object, bool, int, int)  # (dir, outputs, auto_completed, written, dropped)
    failed = Signal(object, str)

    def __init__(
        self,
        session_dir: Path,
        auto_completed: bool,
        written_frames: int,
        dropped_frames: int,
        pending_recorder: Optional[SessionRecorder] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.session_dir = Path(session_dir)
        self.auto_completed = auto_completed
        self.written_frames = written_frames
        self.dropped_frames = dropped_frames
        self._pending_recorder = pending_recorder
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            if self._pending_recorder is not None:
                self.progress.emit(0, f"กำลังเขียนเฟรมคงค้างลงดิสก์ ({self.session_dir.name})...")
                self._pending_recorder.stop(timeout_s=120.0)
                self.written_frames = self._pending_recorder.written_frames
                self.dropped_frames = self._pending_recorder.dropped_frames
                self._pending_recorder = None
            if self._cancel_event.is_set():
                return
            outputs = transcode_raw_session(
                self.session_dir,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                delete_raw_on_success=True,
                cancel_event=self._cancel_event,
            )
            self.finished_transcode.emit(
                self.session_dir,
                outputs,
                self.auto_completed,
                self.written_frames,
                self.dropped_frames,
            )
        except Exception as exc:
            self.failed.emit(self.session_dir, str(exc))


class LiveTab(QWidget):
    """Clean neutral-gray laboratory acquisition console with icon-driven compact controls."""

    status_message = Signal(str)
    health_status_updated = Signal(str)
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
        self.engine = RealtimeMetricsEngine(max_history=600, spatial_window=7)
        self.recorder = SessionRecorder(
            output_dir=self.storage_dir,
            codec=self.cfg.acquisition.video_codec,
            fps_per_channel=max(1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)),
            queue_maxsize=600,
        )

        self._source: Optional[FrameSource] = None
        self._last_metrics: Optional[RealtimeMetrics] = None
        self._rec_start_wall: Optional[float] = None
        self._last_saved_session: Optional[Path] = None
        self._stacked_lasers = False
        self._replay_paused = False
        self._is_active_tab = True
        self._muted_labels: list[QLabel] = []
        self._section_icons: list[tuple[QLabel, str]] = []

        # Thread-safe Mailbox between Acquisition Thread and Main UI Thread
        self._mailbox_lock = threading.Lock()
        self._mailbox_frames: dict[int, tuple[int, np.ndarray]] = {}
        self._mailbox_dirty_channels: set[int] = set()
        self._mailbox_metrics: Optional[RealtimeMetrics] = None

        # Dirty-state caches & rate-separated UI tick timestamps
        self._last_pill_key: Optional[tuple] = None
        self._last_health_text: str = ""
        self._last_hr_text: str = ""
        self._last_spo2_text: str = ""
        self._last_tech_text: str = ""
        self._last_timer_text: str = ""
        self._last_rec_btn_text: str = ""
        self._last_video_tick: float = 0.0
        self._last_wave_tick: float = 0.0
        self._last_kpi_tick: float = 0.0
        self._in_ui_tick: bool = False
        self._last_ui_err_log_t: float = 0.0
        self.ui_profiler = UiTickProfiler()
        self._gc_guard = RecordingGcGuard()

        # Background workers (Hardware probe & .mkv transcoding)
        self._probe_worker: Optional[HardwareProbeWorker] = None
        self._probe_silent: bool = True
        self._transcode_workers: list[_TranscodeWorker] = []
        self._transcode_status_text: str = "พร้อม"

        self._build_ui()
        self._populate_datasets()
        self._update_sidebar_text()
        self._update_start_button_state()
        self.refresh_device_status(silent=True)
        self._check_timing_alarm()

        # Master ~33 Hz lightweight scheduler staggering video (~18/9 Hz), plots (~12 Hz), and KPIs (~4 Hz)
        # so heavy redraw tasks never collide on the same tick (keeps avg < 3 ms, max < 20 ms)
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(30)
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
        self.source_mode_combo.addItems(
            [
                "วิดีโอตัวอย่าง (Replay)",
                "กล้องจริง (CS135MUN + Arduino)",
                "กล้องเว็บแคมทดสอบ (Webcam Test)",
            ]
        )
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

        self.webcam_combo = QComboBox()
        self.webcam_combo.addItem("Cam 0 (กล้องหลัก)", 0)
        self.webcam_combo.addItem("Cam 1 (กล้องเสริม)", 1)
        self.webcam_combo.addItem("Cam 2", 2)
        self.webcam_combo.addItem("Cam 3", 3)
        self.webcam_combo.setVisible(False)
        self.webcam_combo.currentIndexChanged.connect(self._on_webcam_index_changed)
        lay.addWidget(self.webcam_combo)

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
        self.plot_cppg.setClipToView(True)
        self.plot_cppg.setDownsampling(auto=True, mode="peak")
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
        self.plot_ippg.setClipToView(True)
        self.plot_ippg.setDownsampling(auto=True, mode="peak")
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
        self._update_stability_pill(force=True)
        self._update_start_button_state()
        self.viewport.refresh_theme()

    def _refresh_live_btn_visual(self) -> None:
        running = self._source is not None and self._source.is_running()
        is_hw = isinstance(self._source, ThorlabsArduinoSource)
        is_replay = isinstance(self._source, ReplaySource)
        is_webcam = isinstance(self._source, WebcamSource)
        if running:
            if is_hw:
                self.live_btn.setText("หยุดเลเซอร์ / ภาพสด")
            elif is_webcam:
                self.live_btn.setText("หยุดกล้องเว็บแคม")
            else:
                self.live_btn.setText("หยุดภาพสด")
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

    def _update_stability_pill(self, force: bool = False) -> None:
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

        key = (ico, txt, fg, bg, bd)
        if not force and key == self._last_pill_key:
            return
        self._last_pill_key = key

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

    def _camera_optical_signature(self) -> tuple[int, int, int, int, int, int, int, int]:
        c = self.cfg.camera
        return (
            int(c.exposure_time_us),
            int(c.gain),
            int(c.bin_x),
            int(c.bin_y),
            int(c.roi_x),
            int(c.roi_y),
            int(c.roi_w),
            int(c.roi_h),
        )

    def _open_settings_dialog(self) -> None:
        self._prev_optical_sig = self._camera_optical_signature()
        dlg = SystemSettingsDialog(self.cfg, fpn_enabled=self.engine.fpn_enabled, parent=self)
        dlg.live_applied.connect(self._apply_updated_settings)
        if dlg.exec():
            cfg, fpn_en = dlg.apply_to_config()
            self._apply_updated_settings(cfg, fpn_en, save_disk=True)

    def _apply_updated_settings(self, cfg: AppConfig, fpn_en: bool, save_disk: bool = False) -> None:
        prev_sig = getattr(self, "_prev_optical_sig", self._camera_optical_signature())
        self.cfg = cfg
        new_sig = self._camera_optical_signature()
        self._prev_optical_sig = new_sig
        dark_cleared = False
        if new_sig != prev_sig and self.engine.dark_maps:
            self.engine.dark_maps.clear()
            self.dark_btn.setText("Dark Frame")
            self.dark_btn.setToolTip("ค่ากล้องเปลี่ยนแล้ว — กรุณาเก็บ Dark Frame ใหม่ก่อนบันทึก")
            dark_cleared = True
        self.engine.fpn_enabled = fpn_en
        self.recorder.codec = self.cfg.acquisition.video_codec
        self.recorder.fps_per_channel = max(
            1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)
        )
        if self._source is not None:
            self._source.apply_camera_settings(self.cfg.camera)
        dark_note = " (ล้าง Dark Frame เดิมแล้ว — ควรเก็บใหม่)" if dark_cleared else ""
        if save_disk:
            save_app_config(self.cfg)
            self.status_message.emit(f"บันทึกการตั้งค่าลง config.yaml แล้ว{dark_note}")
        else:
            self.status_message.emit(
                f"ปรับใช้ค่าสดแล้ว (Exp={self.cfg.camera.exposure_time_us} µs, Gain={self.cfg.camera.gain}){dark_note}"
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
        target_fps = int(self.cfg.acquisition.target_fps)
        exp_us = int(self.cfg.camera.exposure_time_us)
        period_us, safe_us = max_safe_exposure_us(target_fps)
        over = exp_us > safe_us
        self.alarm_mgr.set_condition(
            "EXP_120HZ",
            active=over,
            priority=AlarmPriority.MEDIUM,
            message=f"Exposure {exp_us:,} µs เกินค่าแนะนำ {safe_us:,} µs ({target_fps} Hz, คาบ {period_us:,} µs)",
        )

    def refresh_device_status(self, silent: bool = False) -> None:
        """Probe Thorlabs SDK & COM ports asynchronously in a QThread to avoid UI freezes."""
        if _is_qthread_running(self._probe_worker):
            self._probe_silent = self._probe_silent and silent
            return

        self._probe_silent = silent
        if not silent:
            self.status_message.emit("กำลังค้นหาอุปกรณ์กล้องและ COM Port...")
        worker = HardwareProbeWorker(self)
        worker.finished_probe.connect(self._on_hardware_probe_finished)
        worker.finished.connect(lambda w=worker: self._cleanup_probe_worker(w))
        self._probe_worker = worker
        worker.start()

    def _cleanup_probe_worker(self, worker: HardwareProbeWorker) -> None:
        if self._probe_worker is worker:
            self._probe_worker = None
        try:
            worker.deleteLater()
        except RuntimeError:
            pass

    def _on_hardware_probe_finished(self, diag: HardwareDiagnostics) -> None:
        silent = self._probe_silent
        self._probe_worker = None
        mode_idx = self.source_mode_combo.currentIndex()
        is_replay = mode_idx == 0
        is_webcam = mode_idx == 2

        if is_webcam:
            cam_idx = int(self.webcam_combo.currentData() or 0)
            cam_txt, cam_lvl = f"Cam {cam_idx}", "ok"
            self.alarm_mgr.set_condition("NO_CAMERA", active=False)
        elif diag.detected_cameras:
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

        if is_webcam:
            sen_txt, sen_lvl = "Sim", "normal"
            self.alarm_mgr.set_condition("NO_ARDUINO", active=False)
        elif diag.serial_ports:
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
                message="ไม่พบพอร์ต Arduino Sync",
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
        is_webcam = idx == 2
        self.dataset_combo.setVisible(is_replay)
        self.browse_ds_btn.setVisible(is_replay)
        self.webcam_combo.setVisible(is_webcam)
        if self._source is not None and self._source.is_running():
            self.stop_stream()
        self.refresh_device_status(silent=True)

    def _on_webcam_index_changed(self, _idx: int) -> None:
        if self.source_mode_combo.currentIndex() == 2:
            cam_idx = int(self.webcam_combo.currentData() or 0)
            self.hardware_status_updated.emit(f"Cam {cam_idx}", "ok", "Sim", "normal")
            if isinstance(self._source, WebcamSource) and self._source.is_running():
                self.start_stream()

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

    def set_tab_active(self, active: bool) -> None:
        """Pause Tab 1 visual rendering while user views Tab 2/3 (acquisition & recording keep running)."""
        was_active = self._is_active_tab
        self._is_active_tab = bool(active)
        if self._is_active_tab and not was_active:
            # Force immediate catch-up redraw on return to Tab 1
            self._last_video_tick = 0.0
            self._last_wave_tick = 0.0
            self._last_kpi_tick = 0.0

    def has_active_transcode(self) -> bool:
        return any(_is_qthread_running(w) for w in list(self._transcode_workers))

    def wait_for_transcodes(self, timeout_ms: int = 30000) -> bool:
        all_done = True
        for w in list(self._transcode_workers):
            if _is_qthread_running(w) and not w.wait(timeout_ms):
                all_done = False
        return all_done

    def start_stream(self) -> None:
        self.stop_stream()
        self.engine.reset_history()
        self.viewport.reset_roi_for_new_source()
        with self._mailbox_lock:
            self._mailbox_frames.clear()
            self._mailbox_dirty_channels.clear()
            self._mailbox_metrics = None
        self._last_metrics = None
        self.alarm_mgr.set_condition("HARDWARE_FAULT", active=False)
        self.alarm_mgr.set_condition("SYNC_MISMATCH", active=False)

        mode_idx = self.source_mode_combo.currentIndex()
        if mode_idx == 1:
            hw_src = ThorlabsArduinoSource(
                self.cfg.camera,
                self.cfg.arduino,
                self.cfg.channels,
                target_fps=self.cfg.acquisition.target_fps,
                parent=self,
            )
            hw_src.sync_warning.connect(self._on_sync_warning)
            hw_src.link_warning.connect(self._on_link_warning)
            self._source = hw_src
            stream_badge = "live_laser"
        elif mode_idx == 2:
            cam_idx = int(self.webcam_combo.currentData() or 0)
            w_src = WebcamSource(
                device_index=cam_idx,
                channels=self.cfg.channels,
                parent=self,
            )
            self.viewport.set_available_channels(w_src.loaded_channels)
            self._source = w_src
            stream_badge = "webcam"
        else:
            ds_path = self.dataset_combo.currentData()
            if not ds_path:
                QMessageBox.warning(self, "ไม่พบชุดข้อมูล", "กรุณาเลือกโฟลเดอร์วิดีโอตัวอย่างก่อน")
                return
            src = ReplaySource(ds_path, self.cfg.channels, parent=self)
            src.set_loop(True)
            self.viewport.set_available_channels(src.loaded_channels)
            self._source = src
            stream_badge = "replay"

        # Use thread-safe Mailbox sink on acquisition thread instead of 120–240 Hz Qt signals
        self._source.set_frame_sink(self._on_frame_sink)
        self._source.status_changed.connect(self.status_message.emit)
        self._source.error_occurred.connect(self._on_source_error)
        self._source.dark_frame_captured.connect(self._on_dark_frame_captured)
        self._source.start_stream()
        self.viewport.set_stream_state(stream_badge)
        self._refresh_live_btn_visual()

    def stop_stream(self, closing: bool = False) -> None:
        if self.recorder.active:
            self._finish_recording(auto_completed=False, start_transcode=not closing)
        old_src = self._source
        self._source = None
        if old_src is not None:
            old_src.set_frame_sink(None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for sig in (
                    old_src.status_changed,
                    old_src.error_occurred,
                    old_src.dark_frame_captured,
                    getattr(old_src, "sync_warning", None),
                    getattr(old_src, "link_warning", None),
                ):
                    if sig is not None:
                        try:
                            sig.disconnect()
                        except Exception:
                            pass
            old_src.stop_stream()
            if not old_src.has_retired_worker:
                try:
                    old_src.deleteLater()
                except RuntimeError:
                    pass
        self.alarm_mgr.set_condition("HAND_MOTION", active=False)
        self.alarm_mgr.set_condition("SENSOR_SATURATED", active=False)
        self.alarm_mgr.set_condition("SYNC_MISMATCH", active=False)
        self.viewport.set_recording_mode(False)
        self.viewport.set_stream_state("standby")
        self._refresh_live_btn_visual()
        self._update_stability_pill()

    def _on_sync_warning(self, is_mismatch: bool, msg: str) -> None:
        if self.sender() is not None and self.sender() is not self._source:
            return
        if is_mismatch:
            self.alarm_mgr.set_condition(
                "SYNC_MISMATCH",
                active=True,
                priority=AlarmPriority.MEDIUM,
                message=msg or "ตรวจพบเฟรมหลุดซิงก์กับ Arduino",
            )
            self.status_message.emit(msg)
        else:
            self.alarm_mgr.set_condition("SYNC_MISMATCH", active=False)

    def _on_link_warning(self, degraded: bool, msg: str) -> None:
        if self.sender() is not None and self.sender() is not self._source:
            return
        if degraded:
            self.alarm_mgr.set_condition(
                "USB_LINK_SLOW",
                active=True,
                priority=AlarmPriority.MEDIUM,
                message="กล้องเป็น USB 2.0 — เสียบใหม่ในพอร์ต USB 3.0",
            )
            self.status_message.emit(msg)
        else:
            self.alarm_mgr.set_condition("USB_LINK_SLOW", active=False)

    def _on_source_error(self, msg: str) -> None:
        if self.sender() is not None and self.sender() is not self._source:
            return
        self.alarm_mgr.set_condition(
            "HARDWARE_FAULT", active=True, priority=AlarmPriority.HIGH, message=msg
        )
        self.status_message.emit(f"Error: {msg}")
        # Flush any active recording and stop hardware FIRST before showing a modal dialog
        self.stop_stream()
        QMessageBox.warning(self, "อุปกรณ์ขัดข้อง", msg)

    def _on_dark_frame_captured(self, ch_id: int, std_map) -> None:
        if self.sender() is not None and self.sender() is not self._source:
            return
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
    # Recording Lifecycle (Instant Full-Res Raw Spool + Background .mkv Transcode)
    # ------------------------------------------------------------------
    def _on_start_record_clicked(self) -> None:
        if self.recorder.active:
            return
        if not self.patient.is_valid:
            self._open_patient_dialog()
            if not self.patient.is_valid:
                return

        # Check free disk space BEFORE starting camera/replay stream to avoid leaking an active stream
        cur_img = self.viewport.get_current_image()
        if cur_img is not None:
            est_h, est_w = cur_img.shape[:2]
        else:
            est_w = max(64, self.cfg.camera.roi_w // max(1, self.cfg.camera.bin_x))
            est_h = max(64, self.cfg.camera.roi_h // max(1, self.cfg.camera.bin_y))
        self.recorder.base_dir = self.storage_dir
        has_space, free_mb, req_mb = self.recorder.check_disk_space(
            width=est_w,
            height=est_h,
            target_fps=self.cfg.acquisition.target_fps,
            duration_s=self.cfg.acquisition.duration_s,
        )
        if not has_space:
            QMessageBox.warning(
                self,
                "พื้นที่ดิสก์ไม่เพียงพอ",
                f"พื้นที่ว่างในดิสก์ไม่พอสำหรับการบันทึก ({self.cfg.acquisition.target_fps} Hz · {self.cfg.acquisition.duration_s}s)\n\n"
                f"พื้นที่ว่างคงเหลือ: {free_mb:,.0f} MB\n"
                f"พื้นที่ที่แนะนำ (ไฟล์ดิบ + แปลง .mkv): {req_mb:,.0f} MB\n\n"
                f"กรุณาล้างพื้นที่หรือเปลี่ยนโฟลเดอร์ปลายทางก่อนเริ่มบันทึก",
            )
            return

        if self._source is None or not self._source.is_running():
            self.start_stream()
        if self._source is None or not self._source.is_running():
            return

        m = self._last_metrics
        warnings: list[str] = []
        if (
            isinstance(self._source, ThorlabsArduinoSource)
            and "Hardware" in str(self.cfg.camera.trigger_mode)
            and int(self.cfg.camera.exposure_time_us) > 7000
        ):
            warnings.append(
                f"• Exposure ({self.cfg.camera.exposure_time_us:,} µs) เกิน 7,000 µs — เลเซอร์ 120 Hz ดับที่ 7.5 ms อาจทำให้ภาพมืดหรือหลุดซิงก์"
            )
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

        self.recorder.codec = self.cfg.acquisition.video_codec
        self.recorder.fps_per_channel = max(
            1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)
        )
        # Switch viewport to low-CPU recording preview (no disarm/re-arm!) & pause cyclic GC spikes
        self.viewport.set_recording_mode(True)
        self._gc_guard.pause_for_recording()
        try:
            out_dir = self.recorder.start(
                patient=self.patient,
                frame_shape=(est_h, est_w),
                align_to_ch0=(len(self.cfg.channels) >= 2),
            )
        except Exception:
            self._gc_guard.resume_after_recording(run_collect=False)
            self.viewport.set_recording_mode(False)
            raise
        self._rec_start_wall = time.perf_counter()
        self._set_timer_style(active=True)
        self._update_start_button_state()
        self.status_message.emit(f"กำลังบันทึกความละเอียดเต็ม (Raw Spool) ไปที่: {out_dir}")

    def _finish_recording(self, auto_completed: bool, start_transcode: bool = True) -> None:
        if not self.recorder.active and not self.recorder.is_draining:
            self._gc_guard.resume_after_recording(run_collect=False)
            return
        self.viewport.set_recording_mode(False)
        rec = self.recorder
        rec.save_dark_maps(self.engine.dark_maps)
        if isinstance(self._source, ThorlabsArduinoSource):
            rec.save_sync_stats(self._source.get_sync_stats())
        rec.request_stop()

        # Fast-path join (completes in < 10 ms on normal SSD); if slow disk still draining,
        # hand the pending recorder off to the background worker so Main Thread NEVER freezes!
        finished_fast = rec.wait_stopped(timeout_s=0.15)
        saved_dir = rec.session_dir
        written_frames = rec.written_frames
        dropped_frames = rec.dropped_frames
        pending_rec: Optional[SessionRecorder] = None

        if not finished_fast:
            pending_rec = rec
            self.recorder = SessionRecorder(
                output_dir=self.storage_dir,
                codec=self.cfg.acquisition.video_codec,
                fps_per_channel=max(
                    1.0, self.cfg.acquisition.target_fps / max(len(self.cfg.channels), 1)
                ),
                queue_maxsize=rec.queue_maxsize,
                max_buffer_mb=rec.max_buffer_mb,
            )
            if not start_transcode:
                pending_rec.wait_stopped(timeout_s=2.0)

        self._rec_start_wall = None
        self._last_timer_text = "--:--"
        self.timer_lbl.setText("--:--")
        self._set_timer_style(active=False)
        self._update_start_button_state()
        self._gc_guard.resume_after_recording(run_collect=True)

        if saved_dir is not None:
            self._last_saved_session = saved_dir
            if start_transcode:
                self._start_background_transcode(
                    saved_dir,
                    auto_completed=auto_completed,
                    written_frames=written_frames,
                    dropped_frames=dropped_frames,
                    pending_recorder=pending_rec,
                )

    def _start_background_transcode(
        self,
        session_dir: Path,
        auto_completed: bool,
        written_frames: int,
        dropped_frames: int,
        pending_recorder: Optional[SessionRecorder] = None,
    ) -> None:
        self._transcode_status_text = "กำลังเขียนดิสก์..." if pending_recorder is not None else "กำลังแปลง 0%"
        self._emit_health_status(force=True)
        if pending_recorder is not None:
            self.status_message.emit("กำลังเขียนเฟรมคงค้างลงดิสก์และแปลงเป็น .mkv เบื้องหลัง...")
        else:
            self.status_message.emit(
                f"บันทึกดิบเสร็จแล้ว ({written_frames} เฟรม) — กำลังแปลงเป็น .mkv เบื้องหลัง..."
            )

        worker = _TranscodeWorker(
            session_dir=session_dir,
            auto_completed=auto_completed,
            written_frames=written_frames,
            dropped_frames=dropped_frames,
            pending_recorder=pending_recorder,
            parent=self,
        )
        worker.progress.connect(self._on_transcode_progress)
        worker.finished_transcode.connect(self._on_transcode_finished)
        worker.failed.connect(self._on_transcode_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_transcode_worker(w))
        self._transcode_workers.append(worker)
        # Run FFV1 transcoding at low OS thread priority so live 120-240 fps capture & UI stay silky smooth
        worker.start(QThread.LowPriority)

    def _cleanup_transcode_worker(self, worker: _TranscodeWorker) -> None:
        if worker in self._transcode_workers:
            self._transcode_workers.remove(worker)
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        if not self.has_active_transcode():
            self._transcode_status_text = "พร้อม"
            self._emit_health_status(force=True)

    def _on_transcode_progress(self, pct: int, msg: str) -> None:
        self._transcode_status_text = f"กำลังแปลง {pct}%"
        self._emit_health_status(force=True)
        self.status_message.emit(msg)

    def _on_transcode_finished(
        self,
        saved_dir: Path,
        outputs: dict,
        auto_completed: bool,
        written_frames: int,
        dropped_frames: int,
    ) -> None:
        self._last_saved_session = saved_dir
        existing = [self.dataset_combo.itemData(i) for i in range(self.dataset_combo.count())]
        if str(saved_dir) not in existing:
            # Add without interrupting any active live/replay stream or concurrent recording
            busy_stream = self.recorder.active or (self._source is not None and self._source.is_running())
            if busy_stream:
                self.dataset_combo.blockSignals(True)
            self.dataset_combo.addItem(saved_dir.name, str(saved_dir))
            if not busy_stream:
                self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)
            else:
                self.dataset_combo.blockSignals(False)
        drop_note = f" (Drop: {dropped_frames})" if dropped_frames > 0 else ""
        self.status_message.emit(
            f"แปลงไฟล์ .mkv เสร็จสมบูรณ์: {saved_dir.name} ({written_frames} เฟรม{drop_note})"
        )
        if auto_completed and not self.recorder.active:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Information)
            box.setWindowTitle("บันทึกและแปลงไฟล์เสร็จสิ้น")
            box.setText(
                f"บันทึกและแปลงวิดีโอ .mkv ครบถ้วนแล้ว ({written_frames} เฟรม{drop_note})\n"
                f"จำนวนช่องวิดีโอ: {len(outputs)} ช่อง\n"
                f"ตำแหน่งไฟล์:\n{saved_dir}"
            )
            analyze_btn = box.addButton("เปิดหน้าวิเคราะห์", QMessageBox.AcceptRole)
            open_btn = box.addButton("เปิดโฟลเดอร์", QMessageBox.ActionRole)
            box.addButton("ปิด", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() == analyze_btn:
                self.dataset_ready_for_analysis.emit(str(saved_dir))
            elif box.clickedButton() == open_btn:
                open_folder_in_explorer(saved_dir)

    def _on_transcode_failed(self, saved_dir: Path, err: str) -> None:
        self.status_message.emit(f"แปลงไฟล์ .mkv ไม่สำเร็จ ({saved_dir.name}): {err}")
        QMessageBox.warning(
            self,
            "แปลงไฟล์ .mkv ไม่สำเร็จ",
            f"เกิดข้อผิดพลาดระหว่างแปลงไฟล์ {saved_dir.name}:\n{err}\n\n"
            f"ไฟล์ดิบ raw_spool.bin ยังคงถูกเก็บไว้ในโฟลเดอร์เพื่อป้องกันข้อมูลสูญหาย",
        )

    def _send_current_to_analysis(self) -> None:
        target = str(self._last_saved_session) if self._last_saved_session else self.dataset_combo.currentData()
        if target:
            self.dataset_ready_for_analysis.emit(str(target))

    # ------------------------------------------------------------------
    # Thread-Safe Mailbox Ingestion & Rate-Separated UI Redraw
    # ------------------------------------------------------------------
    def _on_frame_sink(self, pkt: FramePacket) -> None:
        """Runs directly on Acquisition Thread: O(1) spool enqueue + fast metrics + mailbox overwrite."""
        is_rec = self.recorder.active
        if is_rec:
            self.recorder.write_frame(pkt)

        # Pause slow-path spatial K during 240 fps recording to dedicate CPU to capture & spool
        metrics = self.engine.process(pkt, compute_spatial=False if is_rec else None)

        with self._mailbox_lock:
            self._mailbox_frames[pkt.channel_id] = (pkt.wavelength_nm, pkt.image)
            self._mailbox_dirty_channels.add(pkt.channel_id)
            self._mailbox_metrics = metrics

    def _on_frame_packet(self, pkt: FramePacket) -> None:
        """Backward-compatible entry point delegating to mailbox sink."""
        self._on_frame_sink(pkt)

    def _emit_health_status(self, force: bool = False) -> None:
        m = self._last_metrics
        fps_val = m.live_fps if (m is not None and self._source is not None and self._source.is_running()) else 0.0
        drops = self.recorder.dropped_frames
        q_depth = self.recorder.queue_depth if self.recorder.active else 0
        sync_suffix = ""
        if isinstance(self._source, ThorlabsArduinoSource):
            st = self._source.get_sync_stats()
            sync_suffix = (
                f"  |  CamDrop: {st['dropped_camera_frames']}" 
                f"  |  SyncErr: {st['sync_mismatch_count']}"
            )
        if self.recorder.active:
            txt = (
                f"FPS: {fps_val:5.1f}  |  Drop: {drops}{sync_suffix}  |  "
                f"Q: {q_depth}/{self.recorder.effective_queue_maxsize}  |  MKV: กำลังอัดดิบ"
            )
        else:
            txt = f"FPS: {fps_val:5.1f}  |  Drop: {drops}{sync_suffix}  |  MKV: {self._transcode_status_text}"
        if force or txt != self._last_health_text:
            self._last_health_text = txt
            self.health_status_updated.emit(txt)

    def _on_ui_tick(self) -> None:
        if self._in_ui_tick:
            return
        self._in_ui_tick = True
        tick_t0 = time.perf_counter()
        try:
            self._run_ui_tick_body(tick_t0)
        except Exception:
            if (tick_t0 - self._last_ui_err_log_t) >= 2.0:
                self._last_ui_err_log_t = tick_t0
                LOGGER.exception("Isolated UI tick exception (event loop kept alive)")
        finally:
            self.ui_profiler.record((time.perf_counter() - tick_t0) * 1000.0)
            self._in_ui_tick = False

    def _run_ui_tick_body(self, now: float) -> None:
        # Always drain latest metrics snapshot & enforce recording stop timer even on other tabs
        with self._mailbox_lock:
            latest_m = self._mailbox_metrics
            dirty_frames: dict[int, tuple[int, np.ndarray]] = {}
            if self._is_active_tab and self._mailbox_dirty_channels:
                for ch_id in self._mailbox_dirty_channels:
                    if ch_id in self._mailbox_frames:
                        dirty_frames[ch_id] = self._mailbox_frames[ch_id]
                self._mailbox_dirty_channels.clear()

        if latest_m is not None:
            self._last_metrics = latest_m

        # Recording countdown (always active regardless of current tab)
        if self.recorder.active and self._rec_start_wall is not None:
            elapsed = now - self._rec_start_wall
            rem = max(0.0, float(self.cfg.acquisition.duration_s) - elapsed)
            if rem <= 0.0:
                self._finish_recording(auto_completed=True)
            elif (now - self._last_kpi_tick) >= 0.20:
                t_txt = f"{int(rem) // 60:02d}:{int(rem) % 60:02d}"
                if t_txt != self._last_timer_text:
                    self._last_timer_text = t_txt
                    self.timer_lbl.setText(t_txt)
                b_txt = f"กำลังบันทึก ({self.recorder.frame_count})"
                if b_txt != self._last_rec_btn_text:
                    self._last_rec_btn_text = b_txt
                    self.start_rec_btn.setText(b_txt)

        # 1. Video Viewport (~18 Hz preview / ~9 Hz while recording; paused when viewing Tab 2/3)
        did_heavy_paint = False
        if self._is_active_tab:
            for ch_id, (wl, img) in dirty_frames.items():
                self.viewport.update_frame(ch_id, wl, img)
            video_period = 0.110 if self.recorder.active else 0.055
            if (now - self._last_video_tick) >= video_period:
                self._last_video_tick = now
                self.viewport.refresh_display()
                did_heavy_paint = True

        m = self._last_metrics

        # 2. Numeric KPIs, Exposure, Stability, Alarms & Status Health (~4 Hz)
        if (now - self._last_kpi_tick) >= 0.250:
            self._last_kpi_tick = now
            self._emit_health_status()
            if m is not None:
                if self._is_active_tab:
                    hr_txt = f"{m.hr_bpm:.0f}" if m.hr_bpm > 0 else "--"
                    if hr_txt != self._last_hr_text:
                        self._last_hr_text = hr_txt
                        self.hr_big_lbl.setText(hr_txt)
                    sp_txt = f"{m.spo2:.0f}" if m.spo2 > 0 else "--"
                    if sp_txt != self._last_spo2_text:
                        self._last_spo2_text = sp_txt
                        self.spo2_big_lbl.setText(sp_txt)
                    tech_txt = f"K {m.spatial_k:.2f} · {m.live_fps:.0f} fps"
                    if tech_txt != self._last_tech_text:
                        self._last_tech_text = tech_txt
                        self.tech_mini_lbl.setText(tech_txt)
                    self.viewport.update_exposure_readout(m.mean_intensity, m.max_intensity, m.clip_pct)
                    self._update_stability_pill()

                # Keep hand-stability strictly in Tab 1's stability pill (avoid duplicating across Tab 2/3).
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

        # 3. Waveforms: cPPG + 4-Laser NIR-iPPG (~12 Hz; staggered away from video paint & paused on Tab 2/3)
        if (
            self._is_active_tab
            and not did_heavy_paint
            and m is not None
            and (now - self._last_wave_tick) >= 0.083
        ):
            self._last_wave_tick = now
            t_c, y_c = self.engine.get_cppg_series(window_s=10.0, max_points=360)
            if len(t_c) >= 2:
                self.curve_cppg.setData(t_c, y_c, skipFiniteCheck=True)

            all_ippg = self.engine.get_all_ippg_series(window_s=10.0, normalize=True, max_points=260)
            slot = 0
            for ch_id, curve in sorted(self._ippg_curves.items()):
                chk = self._laser_chks.get(ch_id)
                if (chk is not None and not chk.isChecked()) or ch_id not in all_ippg:
                    curve.clear()
                    continue
                _, t_i, y_i = all_ippg[ch_id]
                if self._stacked_lasers:
                    curve.setData(t_i, y_i * 0.45 + slot * 3.2, skipFiniteCheck=True)
                    slot += 1
                else:
                    curve.setData(t_i, y_i, skipFiniteCheck=True)

    def shutdown(self) -> None:
        self._ui_timer.stop()
        self.stop_stream(closing=True)
        self._gc_guard.resume_after_recording(run_collect=False)
        if _is_qthread_running(self._probe_worker):
            self._probe_worker.wait(3000)
        for w in list(self._transcode_workers):
            if _is_qthread_running(w):
                w.cancel()
                w.wait(4000)
