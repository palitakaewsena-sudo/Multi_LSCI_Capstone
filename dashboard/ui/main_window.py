"""Main Window: Clean Neutral-Gray Lab Top Bar with Crisp SVG Icons + 3 Workspaces."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from dashboard import __version__
from dashboard.config_manager import REPO_ROOT, load_app_config
from dashboard.core.alarms import AlarmManager, AlarmPriority
from dashboard.core.processing.video_splitter import split_multiplexed_video
from dashboard.core.sources.thorlabs_camera import HardwareDiagnostics, HardwareProbeWorker
from dashboard.ui.dialogs import show_saved_folder_dialog
from dashboard.ui.icons import icon_size, svg_icon, svg_pixmap
from dashboard.ui.tab_live import LiveTab
from dashboard.ui.tab_lsci import LsciTab
from dashboard.ui.tab_pulse import PulseTab
from dashboard.ui.theme import COLORS, get_theme_mode, set_theme_mode, style_pyqtgraph_plot
from dashboard.ui.widgets.alarm_banner import AlarmLogDialog
from dashboard.ui.widgets.roi_viewport import TABULAR_FONT


class _SplitWorker(QThread):
    progress = Signal(int, str)
    finished_split = Signal(object, str)  # outputs dict, out_dir_str
    failed = Signal(str)

    def __init__(self, video_file: str, output_dir: str, channels):
        super().__init__()
        self.video_file = video_file
        self.output_dir = output_dir
        self.channels = channels

    def run(self) -> None:
        try:
            outputs = split_multiplexed_video(
                video_path=self.video_file,
                output_dir=self.output_dir,
                channels=self.channels,
                progress_cb=lambda p, m: self.progress.emit(p, m),
            )
            self.finished_split.emit(outputs, self.output_dir)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Neutral-Gray Laboratory MS-LSCI Console with crisp monochrome vector icons."""

    def __init__(self):
        super().__init__()
        self.cfg = load_app_config()
        self.alarm_mgr = AlarmManager()
        self._split_worker: _SplitWorker | None = None
        self._split_dlg: QProgressDialog | None = None
        self._diag_worker: HardwareProbeWorker | None = None
        self._last_alert_key: tuple | None = None
        self.setWindowTitle(f"MS-LSCI Laboratory Console v{__version__}")
        self.resize(1366, 768)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Single Slim Top Navigation & Instrument Status Header ----
        root.addWidget(self._build_top_bar())

        # ---- 3 Focused Pages (QStackedWidget) ----
        self.pages = QStackedWidget()
        self.tab_live = LiveTab(self.cfg, alarm_mgr=self.alarm_mgr, parent=self)
        self.tab_lsci = LsciTab(self.cfg, parent=self)
        self.tab_pulse = PulseTab(self.cfg, parent=self)

        self.pages.addWidget(self.tab_live)
        self.pages.addWidget(self.tab_lsci)
        self.pages.addWidget(self.tab_pulse)
        root.addWidget(self.pages, 1)

        # Compatibility attribute for tests inspecting page count
        self.tabs = self.pages

        self.setCentralWidget(central)

        # Signals
        self.tab_live.dataset_ready_for_analysis.connect(self._on_open_dataset_in_labs)
        self.tab_live.hardware_status_updated.connect(self._on_hw_status)
        self.tab_live.roi_updated.connect(self.tab_pulse.set_live_roi)

        sb = QStatusBar()
        self.setStatusBar(sb)
        sb.showMessage("พร้อมใช้งาน")
        self.health_lbl = QLabel("FPS:   0.0  |  Drop: 0  |  MKV: พร้อม")
        self.health_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; "
            f"font-family: {TABULAR_FONT}; font-size: 11.5px; padding-right: 8px;"
        )
        sb.addPermanentWidget(self.health_lbl)
        self.tab_live.status_message.connect(sb.showMessage)
        self.tab_live.health_status_updated.connect(self.health_lbl.setText)
        self.tab_lsci.status_message.connect(sb.showMessage)
        self.tab_pulse.status_message.connect(sb.showMessage)

        self._select_page(0)
        # LiveTab.__init__ already launches the initial non-blocking device probe

        # 1 Hz clock & conditional alarm pill refresh
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._on_clock_tick)
        self._clock_timer.start()
        self._on_clock_tick()

    def _build_top_bar(self) -> QFrame:
        header = QFrame()
        header.setProperty("role", "top_header")
        header.setFixedHeight(44)

        bar = QHBoxLayout(header)
        bar.setContentsMargins(14, 0, 12, 0)
        bar.setSpacing(6)

        # Brand mark (optics aperture SVG icon + MS-LSCI)
        self._brand_icon = QLabel()
        self._brand_icon.setStyleSheet("background: transparent;")
        self._brand_icon.setPixmap(svg_pixmap("aperture", COLORS["action_start"], 18))
        bar.addWidget(self._brand_icon)

        self._brand_lbl = QLabel("MS-LSCI")
        self._brand_lbl.setStyleSheet(
            f"background: transparent; font-size: 14px; font-weight: 800; "
            f"color: {COLORS['text_primary']}; padding-right: 12px;"
        )
        bar.addWidget(self._brand_lbl)

        # 3 Clean Navigation Tabs with crisp vector icons
        self._nav_specs = [
            ("video", "บันทึกข้อมูล"),
            ("map_grid", "แผนที่เลือด LSCI"),
            ("activity", "SPG / iPPG"),
        ]
        self._nav_btns: list[QPushButton] = []
        for idx, (ico_name, title) in enumerate(self._nav_specs):
            btn = QPushButton(title)
            btn.setProperty("role", "nav_tab")
            btn.setIcon(svg_icon(ico_name, COLORS["text_muted"], 15))
            btn.setIconSize(icon_size(15))
            btn.clicked.connect(lambda checked=False, i=idx: self._select_page(i))
            bar.addWidget(btn)
            self._nav_btns.append(btn)

        bar.addStretch(1)

        # Conditional Alarm Pill — HIDDEN during normal operation
        self.alert_btn = QPushButton("")
        self.alert_btn.setVisible(False)
        self.alert_btn.setIconSize(icon_size(14))
        self.alert_btn.setToolTip("คลิกเพื่อรับทราบ (ACK) หรือดูประวัติการแจ้งเตือน")
        self.alert_btn.clicked.connect(self._on_alert_clicked)
        bar.addWidget(self.alert_btn)

        # Compact Hardware Status Indicators (Icon + short label)
        self._cam_ico = QLabel()
        self._cam_ico.setStyleSheet("background: transparent; padding-left: 6px;")
        self.cam_lbl = QLabel("Replay")
        self.cam_lbl.setToolTip("สถานะกล้อง CS135MUN")
        bar.addWidget(self._cam_ico)
        bar.addWidget(self.cam_lbl)

        self._sen_ico = QLabel()
        self._sen_ico.setStyleSheet("background: transparent; padding-left: 8px;")
        self.sen_lbl = QLabel("Sim")
        self.sen_lbl.setToolTip("สถานะเซนเซอร์ Arduino / Pulse Oximeter")
        bar.addWidget(self._sen_ico)
        bar.addWidget(self.sen_lbl)

        # Refresh Hardware Icon Button
        self.refresh_hw_btn = QPushButton()
        self.refresh_hw_btn.setProperty("role", "icon_btn")
        self.refresh_hw_btn.setFixedSize(28, 28)
        self.refresh_hw_btn.setIcon(svg_icon("refresh", COLORS["icon_default"], 15))
        self.refresh_hw_btn.setIconSize(icon_size(15))
        self.refresh_hw_btn.setToolTip("รีเฟรชอุปกรณ์ (กล้อง CS135MUN / COM Port)")
        self.refresh_hw_btn.clicked.connect(lambda: self.tab_live.refresh_device_status(silent=False))
        bar.addWidget(self.refresh_hw_btn)

        # Tools Dropdown Menu Icon Button (replaces verbose "เมนู ▾")
        self.menu_btn = QPushButton()
        self.menu_btn.setProperty("role", "icon_btn")
        self.menu_btn.setFixedSize(28, 28)
        self.menu_btn.setIcon(svg_icon("menu", COLORS["icon_default"], 16))
        self.menu_btn.setIconSize(icon_size(16))
        self.menu_btn.setToolTip("เครื่องมือเพิ่มเติม (แยกวิดีโอ / ตรวจฮาร์ดแวร์ / Event Log)")
        self.menu_btn.setStyleSheet("QPushButton::menu-indicator { image: none; }")
        self.menu_btn.setMenu(self._build_dropdown_menu())
        bar.addWidget(self.menu_btn)

        # Compact Clock
        self._clock_ico = QLabel()
        self._clock_ico.setStyleSheet("background: transparent; padding-left: 4px;")
        self._clock_ico.setPixmap(svg_pixmap("clock", COLORS["text_muted"], 14))
        bar.addWidget(self._clock_ico)

        self.clock_lbl = QLabel("--:--")
        self.clock_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; "
            f"font-family: 'Bahnschrift', 'Arial', 'Segoe UI', sans-serif; font-size: 12.5px; font-weight: 600;"
        )
        bar.addWidget(self.clock_lbl)

        return header

    def _build_dropdown_menu(self) -> QMenu:
        menu = QMenu(self)
        c = COLORS["icon_default"]

        diag_act = QAction(svg_icon("cpu", c, 15), "ตรวจสอบฮาร์ดแวร์ (CS135MUN / Arduino)...", self)
        diag_act.triggered.connect(self._show_hardware_diagnostics)
        menu.addAction(diag_act)

        menu.addSeparator()

        split_act = QAction(svg_icon("scissors", c, 15), "แยกไฟล์วิดีโอรวม 4 เลเซอร์ (Split_video)...", self)
        split_act.triggered.connect(self._menu_split_video)
        menu.addAction(split_act)

        open_act = QAction(svg_icon("folder_open", c, 15), "เปิดโฟลเดอร์ชุดข้อมูลเข้าหน้าวิเคราะห์...", self)
        open_act.triggered.connect(self._menu_open_dataset)
        menu.addAction(open_act)

        log_act = QAction(svg_icon("clipboard_list", c, 15), "ดูประวัติการแจ้งเตือน (Event Log)...", self)
        log_act.triggered.connect(lambda: AlarmLogDialog(self.alarm_mgr, parent=self).exec())
        menu.addAction(log_act)

        return menu

    def _select_page(self, idx: int) -> None:
        self.pages.setCurrentIndex(idx)
        self.tab_live.set_tab_active(idx == 0)
        for i, btn in enumerate(self._nav_btns):
            is_act = i == idx
            btn.setProperty("active", "true" if is_act else "false")
            ico_name = self._nav_specs[i][0]
            btn.setIcon(
                svg_icon(ico_name, COLORS["action_start"] if is_act else COLORS["text_muted"], 15)
            )
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def switch_theme(self, mode: str) -> None:
        app = QApplication.instance()
        set_theme_mode(mode, app=app)
        self._last_alert_key = None
        self._brand_icon.setPixmap(svg_pixmap("aperture", COLORS["action_start"], 18))
        self._brand_lbl.setStyleSheet(
            f"background: transparent; font-size: 14px; font-weight: 800; "
            f"color: {COLORS['text_primary']}; padding-right: 12px;"
        )
        self.refresh_hw_btn.setIcon(svg_icon("refresh", COLORS["icon_default"], 15))
        self.menu_btn.setIcon(svg_icon("menu", COLORS["icon_default"], 16))
        self.menu_btn.setMenu(self._build_dropdown_menu())
        self._clock_ico.setPixmap(svg_pixmap("clock", COLORS["text_muted"], 14))
        self.clock_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; "
            f"font-family: 'Bahnschrift', 'Arial', 'Segoe UI', sans-serif; font-size: 12.5px; font-weight: 600;"
        )
        self.health_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; "
            f"font-family: {TABULAR_FONT}; font-size: 11.5px; padding-right: 8px;"
        )
        self._select_page(self.pages.currentIndex())
        self.tab_live.refresh_theme()
        self.tab_live.refresh_device_status(silent=True)
        self.tab_lsci.refresh_theme()
        self.tab_pulse.refresh_theme()
        self._on_clock_tick()

    def _on_hw_status(self, cam_txt: str, cam_lvl: str, sen_txt: str, sen_lvl: str) -> None:
        def _status_color(lvl: str) -> str:
            if lvl == "ok":
                return COLORS["accent_green"]
            if lvl == "high":
                return COLORS["alarm_high"]
            if lvl == "med":
                return COLORS["alarm_med"]
            return COLORS["text_muted"]

        cam_c = _status_color(cam_lvl)
        sen_c = _status_color(sen_lvl)

        self._cam_ico.setPixmap(svg_pixmap("camera", cam_c, 15))
        self.cam_lbl.setText(cam_txt)
        self.cam_lbl.setStyleSheet(
            f"background: transparent; color: {cam_c}; font-size: 12px; font-weight: 600;"
        )

        self._sen_ico.setPixmap(svg_pixmap("activity", sen_c, 15))
        self.sen_lbl.setText(sen_txt)
        self.sen_lbl.setStyleSheet(
            f"background: transparent; color: {sen_c}; font-size: 12px; font-weight: 600;"
        )

    def _on_clock_tick(self) -> None:
        self.clock_lbl.setText(datetime.now().strftime("%H:%M"))
        top = self.alarm_mgr.highest_active()
        # Show alert pill ONLY for real MEDIUM/HIGH alerts
        if top is None or top.priority < AlarmPriority.MEDIUM:
            if self._last_alert_key is not None or self.alert_btn.isVisible():
                self._last_alert_key = None
                self.alert_btn.setVisible(False)
            return

        alert_key = (top.code, top.priority, top.message, get_theme_mode())
        if alert_key == self._last_alert_key:
            return
        self._last_alert_key = alert_key

        fg = COLORS["alarm_high"] if top.priority == AlarmPriority.HIGH else COLORS["alarm_med"]
        bg = COLORS["alarm_high_bg"] if top.priority == AlarmPriority.HIGH else COLORS["alarm_med_bg"]
        self.alert_btn.setIcon(svg_icon("alert_triangle", fg, 14))
        self.alert_btn.setText(top.message)
        self.alert_btn.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {fg};"
            f"border-radius: 12px; padding: 3px 10px; font-size: 12px; font-weight: 700;"
        )
        self.alert_btn.setVisible(True)

    def _on_alert_clicked(self) -> None:
        self.alarm_mgr.acknowledge_all()
        AlarmLogDialog(self.alarm_mgr, parent=self).exec()

    def _menu_open_dataset(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "เลือกโฟลเดอร์ชุดข้อมูล", str(REPO_ROOT))
        if folder:
            self._on_open_dataset_in_labs(folder)

    def _menu_split_video(self) -> None:
        if self._split_worker is not None and self._split_worker.isRunning():
            QMessageBox.information(self, "กำลังทำงาน", "กำลังแยกไฟล์วิดีโออยู่ กรุณารอสักครู่")
            return
        video_file, _ = QFileDialog.getOpenFileName(
            self,
            "เลือกไฟล์วิดีโอรวม 4 เลเซอร์",
            str(REPO_ROOT / "data" / "input"),
            "Video Files (*.mkv *.avi *.mp4)",
        )
        if not video_file:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self,
            "เลือกโฟลเดอร์ปลายทางสำหรับบันทึกวิดีโอที่แยกแล้ว",
            str(Path(video_file).parent),
        )
        if not out_dir:
            return

        dlg = QProgressDialog("กำลังแยกไฟล์วิดีโอ 4 เลเซอร์...", None, 0, 100, self)
        dlg.setWindowTitle("แยกวิดีโอ (Split_video)")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setValue(0)
        dlg.show()
        self._split_dlg = dlg

        worker = _SplitWorker(video_file, out_dir, self.cfg.channels)
        worker.progress.connect(self._on_split_progress)
        worker.finished_split.connect(self._on_split_finished)
        worker.failed.connect(self._on_split_failed)
        self._split_worker = worker
        worker.start()

    def _on_split_progress(self, pct: int, msg: str) -> None:
        if self._split_dlg is not None:
            self._split_dlg.setValue(pct)
            self._split_dlg.setLabelText(msg)
        self.statusBar().showMessage(msg)

    def _on_split_finished(self, outputs: dict, out_dir: str) -> None:
        if self._split_dlg is not None:
            self._split_dlg.close()
            self._split_dlg = None
        names = "\n".join(f"• CH{k}: {p.name}" for k, p in sorted(outputs.items()))
        show_saved_folder_dialog(
            self, "แยกวิดีโอสำเร็จ", f"บันทึกไว้ที่:\n{out_dir}\n\n{names}", out_dir
        )
        self._on_open_dataset_in_labs(out_dir)

    def _on_split_failed(self, err: str) -> None:
        if self._split_dlg is not None:
            self._split_dlg.close()
            self._split_dlg = None
        QMessageBox.warning(self, "แยกวิดีโอไม่สำเร็จ", err)

    def _on_open_dataset_in_labs(self, folder: str) -> None:
        self.tab_lsci.load_dataset_folder(folder)
        self.tab_pulse.load_dataset_folder(folder)
        self._select_page(1)

    def _show_hardware_diagnostics(self) -> None:
        if self._diag_worker is not None:
            try:
                if self._diag_worker.isRunning():
                    self.statusBar().showMessage("กำลังตรวจสอบฮาร์ดแวร์อยู่ กรุณารอสักครู่...")
                    return
            except RuntimeError:
                self._diag_worker = None
        self.statusBar().showMessage("กำลังตรวจสอบฮาร์ดแวร์ (CS135MUN / Arduino)...")
        worker = HardwareProbeWorker(self)
        worker.finished_probe.connect(self._on_diag_probe_finished)
        worker.finished.connect(lambda w=worker: self._cleanup_diag_worker(w))
        self._diag_worker = worker
        worker.start()

    def _cleanup_diag_worker(self, worker: HardwareProbeWorker) -> None:
        if self._diag_worker is worker:
            self._diag_worker = None
        try:
            worker.deleteLater()
        except RuntimeError:
            pass

    def _on_diag_probe_finished(self, diag: HardwareDiagnostics) -> None:
        self._diag_worker = None
        self.statusBar().showMessage("ตรวจสอบฮาร์ดแวร์เสร็จสิ้น")
        cams = ", ".join(diag.detected_cameras) if diag.detected_cameras else "ไม่พบกล้อง"
        ports = (
            "\n".join(f"  - {dev}: {desc}" for dev, desc in diag.serial_ports)
            if diag.serial_ports
            else "  (ไม่พบ COM Port)"
        )
        QMessageBox.information(
            self,
            "ตรวจสอบฮาร์ดแวร์",
            f"Thorlabs SDK: {'พร้อมใช้งาน' if diag.sdk_importable else 'ไม่พร้อม'} ({diag.dll_count} DLLs)\n"
            f"กล้องที่พบ: {cams}\n\n"
            f"Serial / Arduino Ports:\n{ports}\n\n"
            f"หมายเหตุ: ปิด ThorImageCAM ก่อนเชื่อมต่อกล้องจริง",
        )

    def closeEvent(self, event) -> None:
        if self.tab_live.has_active_transcode():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("กำลังแปลงไฟล์วิดีโอ .mkv เบื้องหลัง")
            box.setText(
                "ระบบกำลังแปลงไฟล์บันทึกดิบเป็นวิดีโอ .mkv อยู่เบื้องหลัง\n"
                "หากปิดโปรแกรมตอนนี้ ไฟล์ .mkv จะยังไม่เสร็จสมบูรณ์ (ระบบจะเก็บไฟล์ดิบ raw_spool.bin ไว้ให้)\n\n"
                "ต้องการรอให้แปลงไฟล์เสร็จก่อนหรือไม่?"
            )
            wait_btn = box.addButton("รอแปลงไฟล์ต่อ (แนะนำ)", QMessageBox.AcceptRole)
            force_btn = box.addButton("ปิดโปรแกรมทันที", QMessageBox.DestructiveRole)
            box.setDefaultButton(wait_btn)
            box.exec()
            if box.clickedButton() != force_btn:
                event.ignore()
                return

        self._clock_timer.stop()
        self.tab_live.shutdown()
        self.tab_lsci.shutdown()
        self.tab_pulse.shutdown()
        if self._diag_worker is not None:
            try:
                if self._diag_worker.isRunning():
                    self._diag_worker.wait(3000)
            except RuntimeError:
                pass
        if self._split_worker is not None:
            try:
                if self._split_worker.isRunning():
                    self._split_worker.wait(4000)
            except RuntimeError:
                pass
        super().closeEvent(event)
