"""Tab 3: SPG & NIR-iPPG Pulse Analysis Lab (Baseline & SQI Filter Sweep)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from dashboard.config_manager import REPO_ROOT, discover_dataset_folders
from dashboard.core.models import AppConfig
from dashboard.core.processing.pulse_analyzer import (
    PulseAnalysisResult,
    export_pulse_results,
    run_pulse_analysis,
)
from dashboard.core.sources.replay_source import scan_dataset_videos
from dashboard.ui.dialogs import show_saved_folder_dialog
from dashboard.ui.icons import icon_size, svg_icon
from dashboard.ui.theme import COLORS, style_pyqtgraph_plot
from dashboard.ui.widgets.kpi_card import KpiCard
from dashboard.ui.widgets.roi_viewport import _get_lut


class _PulseWorker(QThread):
    progress = Signal(int, str)
    finished_result = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        video_path: Path,
        modality: str,
        mode: str,
        pulse_csv: Optional[Path],
        dark_path: Optional[Path],
        bp_low: float,
        bp_high: float,
        max_frames: int,
        roi: Optional[tuple[int, int, int, int]] = None,
        trim_start_s: float = 5.0,
    ):
        super().__init__()
        self.video_path = video_path
        self.modality = modality
        self.mode = mode
        self.pulse_csv = pulse_csv
        self.dark_path = dark_path
        self.bp_low = bp_low
        self.bp_high = bp_high
        self.max_frames = max_frames
        self.roi = roi
        self.trim_start_s = float(trim_start_s)
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = run_pulse_analysis(
                video_path=self.video_path,
                modality=self.modality,
                mode=self.mode,
                pulse_csv_path=self.pulse_csv,
                dark_frame_path=self.dark_path,
                roi=self.roi,
                bp_low=self.bp_low,
                bp_high=self.bp_high,
                max_frames=self.max_frames,
                trim_start_s=self.trim_start_s,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                cancel_event=self._cancel_event,
            )
            self.finished_result.emit(res)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class _PulseExportWorker(QThread):
    finished_export = Signal(object)  # out_dir Path
    failed = Signal(str)

    def __init__(self, result: PulseAnalysisResult, results_root: Path):
        super().__init__()
        self.result = result
        self.results_root = results_root

    def run(self) -> None:
        try:
            out_dir = export_pulse_results(self.result, self.results_root)
            self.finished_export.emit(out_dir)
        except Exception as exc:
            self.failed.emit(str(exc))


class PulseTab(QWidget):
    """Cardiovascular pulse analysis: Waveform Overlay, SQI Heatmap, FFT, Morphology & Bland-Altman."""

    status_message = Signal(str)

    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.cfg = config
        self._result: Optional[PulseAnalysisResult] = None
        self._worker: Optional[_PulseWorker] = None
        self._export_worker: Optional[_PulseExportWorker] = None
        self._dark_map_lookup: dict[int, Path] = {}
        self._pulse_csv: Optional[Path] = None
        self._live_roi: Optional[tuple[int, int, int, int]] = None
        self._last_export_dir: Path = REPO_ROOT / "results"

        self._build_ui()
        self._populate_datasets()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # ---- Structured Elevated Toolbar Card ----
        toolbar = QFrame()
        toolbar.setProperty("role", "toolbar_card")
        tb_lay = QVBoxLayout(toolbar)
        tb_lay.setContentsMargins(12, 8, 12, 8)
        tb_lay.setSpacing(7)

        # ---- Control Bar Row 1 ----
        bar1 = QHBoxLayout()
        bar1.setSpacing(8)

        bar1.addWidget(QLabel("ชุดข้อมูล:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dataset_combo.setMinimumContentsLength(14)
        self.dataset_combo.setMinimumWidth(150)
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        bar1.addWidget(self.dataset_combo)

        self.browse_btn = QPushButton()
        self.browse_btn.setProperty("role", "icon_btn")
        self.browse_btn.setFixedSize(30, 28)
        self.browse_btn.setIcon(svg_icon("folder_open", COLORS["icon_default"], 15))
        self.browse_btn.setIconSize(icon_size(15))
        self.browse_btn.setToolTip("เลือกโฟลเดอร์ชุดข้อมูลอื่น")
        self.browse_btn.clicked.connect(self._browse_dataset)
        bar1.addWidget(self.browse_btn)

        bar1.addWidget(QLabel("วิดีโอ:"))
        self.video_combo = QComboBox()
        self.video_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.video_combo.setMinimumContentsLength(18)
        self.video_combo.setMinimumWidth(180)
        bar1.addWidget(self.video_combo)

        bar1.addWidget(QLabel("สัญญาณ:"))
        self.mod_combo = QComboBox()
        self.mod_combo.addItems(["SPG", "iPPG"])
        bar1.addWidget(self.mod_combo)

        bar1.addWidget(QLabel("โหมดกรอง:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["SQI Advanced", "Baseline"])
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        bar1.addWidget(self.mode_combo)

        self.trim_start_chk = QCheckBox("ตัดช่วงต้น 5 วิ")
        self.trim_start_chk.setChecked(True)
        self.trim_start_chk.setToolTip("ตัด 5 วินาทีแรกทิ้งตามสูตรทีมเพื่อกันคลื่นกระชากตอนเริ่มอัด (ใช้เมื่อคลิปยาวเกิน 10 วิ)")
        bar1.addWidget(self.trim_start_chk)

        bar1.addStretch(1)
        tb_lay.addLayout(bar1)

        # ---- Control Bar Row 2 ----
        bar2 = QHBoxLayout()
        bar2.setSpacing(8)

        bar2.addWidget(QLabel("กรองความถี่:"))
        self.bp_low_spin = QDoubleSpinBox()
        self.bp_low_spin.setRange(0.2, 2.0)
        self.bp_low_spin.setSingleStep(0.1)
        self.bp_low_spin.setValue(0.5)
        self.bp_low_spin.setSuffix(" Hz")
        bar2.addWidget(self.bp_low_spin)

        bar2.addWidget(QLabel("ถึง"))
        self.bp_high_spin = QDoubleSpinBox()
        self.bp_high_spin.setRange(1.5, 10.0)
        self.bp_high_spin.setSingleStep(0.5)
        self.bp_high_spin.setValue(5.0)
        self.bp_high_spin.setSuffix(" Hz")
        bar2.addWidget(self.bp_high_spin)

        bar2.addWidget(QLabel("เฟรมสูงสุด:"))
        self.frames_spin = QSpinBox()
        self.frames_spin.setRange(60, 3600)
        self.frames_spin.setSingleStep(60)
        self.frames_spin.setValue(900)
        bar2.addWidget(self.frames_spin)

        self.use_roi_chk = QCheckBox("ใช้ ROI จากหน้าบันทึก")
        self.use_roi_chk.setEnabled(False)
        self.use_roi_chk.setToolTip("ใช้กรอบ ROI ที่ลากเลือกไว้ในแท็บบันทึกข้อมูล (หากไม่ติ๊กจะใช้กลางภาพ 40%)")
        bar2.addWidget(self.use_roi_chk)

        self.run_btn = QPushButton("วิเคราะห์ชีพจร")
        self.run_btn.setProperty("accent", "primary")
        self.run_btn.setIcon(svg_icon("play", "#FFFFFF", 14))
        self.run_btn.setIconSize(icon_size(14))
        self.run_btn.clicked.connect(self.run_analysis)
        bar2.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("ยกเลิก")
        self.cancel_btn.setProperty("accent", "danger")
        self.cancel_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 14))
        self.cancel_btn.setIconSize(icon_size(14))
        self.cancel_btn.setToolTip("ยกเลิกการวิเคราะห์ชีพจร")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_analysis)
        bar2.addWidget(self.cancel_btn)

        self.export_btn = QPushButton("ส่งออก")
        self.export_btn.setProperty("accent", "success")
        self.export_btn.setIcon(svg_icon("download", COLORS["icon_default"], 14))
        self.export_btn.setIconSize(icon_size(14))
        self.export_btn.setToolTip("ส่งออกรายงาน PNG / CSV")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_results)
        bar2.addWidget(self.export_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(150)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        bar2.addWidget(self.progress_bar)

        self.info_lbl = QLabel("พร้อมวิเคราะห์")
        self.info_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.info_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        bar2.addWidget(self.info_lbl, 1)
        tb_lay.addLayout(bar2)
        root.addWidget(toolbar)

        # ---- KPI Row ----
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_hr = KpiCard("Est. HR", "--", "BPM", COLORS["accent_green"])
        self.kpi_ref = KpiCard("Ref HR (cPPG)", "--", "BPM", COLORS["accent_cyan"])
        self.kpi_err = KpiCard("HR Error", "--", "BPM", COLORS["accent_amber"])
        self.kpi_snr = KpiCard("SNR", "--", "dB", COLORS["accent_purple"])
        self.kpi_r = KpiCard("Pearson |r|", "--", "vs cPPG", COLORS["accent_blue"])
        self.kpi_best = KpiCard("Best Filter", "--", "BW / SG", COLORS["accent_red"])
        self.kpi_sqi = KpiCard("SQI Score", "--", "/ 100", COLORS["accent_green"])
        for c in (
            self.kpi_hr,
            self.kpi_ref,
            self.kpi_err,
            self.kpi_snr,
            self.kpi_r,
            self.kpi_best,
            self.kpi_sqi,
        ):
            kpi_row.addWidget(c)
        root.addLayout(kpi_row)

        # ---- Plots Area ----
        vsplit = QSplitter(Qt.Vertical)

        # Top: Full-width filtered waveform overlay
        self.wave_plot = pg.PlotWidget(title="Filtered Waveform Overlay (Camera vs Reference cPPG)")
        self.wave_plot.showGrid(x=True, y=True, alpha=0.25)
        self.wave_plot.setLabel("bottom", "Time", units="s")
        self.wave_plot.setLabel("left", "Z-Score")
        self.wave_plot.addLegend(offset=(10, 10))
        vsplit.addWidget(self.wave_plot)

        # Bottom 2x2 Grid: SQI Heatmap, FFT, Morphology, Bland-Altman
        self.grid_glw = pg.GraphicsLayoutWidget()

        self.p_heat = self.grid_glw.addPlot(row=0, col=0, title="SQI Filter Sweep Heatmap (BW × SG)")
        self.p_heat.setLabel("bottom", "Savitzky-Golay Window Index")
        self.p_heat.setLabel("left", "Butterworth Order")
        self.heat_img = pg.ImageItem()
        self.p_heat.addItem(self.heat_img)

        self.p_fft = self.grid_glw.addPlot(row=0, col=1, title="FFT Frequency Spectrum")
        self.p_fft.showGrid(x=True, y=True, alpha=0.25)
        self.p_fft.setLabel("bottom", "Heart Rate (BPM)")
        self.p_fft.setLabel("left", "Magnitude")
        self.p_fft.addLegend(offset=(10, 10))

        self.p_morph = self.grid_glw.addPlot(row=1, col=0, title="Averaged Beat Morphology")
        self.p_morph.showGrid(x=True, y=True, alpha=0.25)
        self.p_morph.setLabel("bottom", "Normalized Beat Phase (0–1)")
        self.p_morph.setLabel("left", "Amplitude (Z)")
        self.p_morph.addLegend(offset=(10, 10))

        self.p_ba = self.grid_glw.addPlot(row=1, col=1, title="Bland-Altman HR Agreement")
        self.p_ba.showGrid(x=True, y=True, alpha=0.25)
        self.p_ba.setLabel("bottom", "Mean HR (BPM)")
        self.p_ba.setLabel("left", "Difference (Est - Ref BPM)")

        vsplit.addWidget(self.grid_glw)
        vsplit.setSizes([210, 440])
        root.addWidget(vsplit, 1)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.browse_btn.setIcon(svg_icon("folder_open", COLORS["icon_default"], 15))
        self.cancel_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 14))
        self.export_btn.setIcon(svg_icon("download", COLORS["icon_default"], 14))
        self.wave_plot.setBackground(COLORS["bg_input"])
        self.grid_glw.setBackground(COLORS["bg_input"])
        style_pyqtgraph_plot(self.wave_plot.getPlotItem())
        for p in (self.p_heat, self.p_fft, self.p_morph, self.p_ba):
            style_pyqtgraph_plot(p)

    def _populate_datasets(self) -> None:
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        for f in discover_dataset_folders():
            self.dataset_combo.addItem(f.name, str(f))
        for i in range(self.dataset_combo.count()):
            if "flowat1mm_3ms" in self.dataset_combo.itemText(i):
                self.dataset_combo.setCurrentIndex(i)
                break
        self.dataset_combo.blockSignals(False)
        self._on_dataset_changed()

    def set_live_roi(self, x: int, y: int, w: int, h: int) -> None:
        self._live_roi = (x, y, w, h)
        self.use_roi_chk.setEnabled(True)
        self.use_roi_chk.setToolTip(f"ใช้กรอบ ROI จากหน้าบันทึก: x={x}, y={y}, {w}×{h} px")

    def load_dataset_folder(self, folder_path: str) -> None:
        p = Path(folder_path)
        for i in range(self.dataset_combo.count()):
            if self.dataset_combo.itemData(i) == str(p):
                if self.dataset_combo.currentIndex() == i:
                    self._on_dataset_changed()
                else:
                    self.dataset_combo.setCurrentIndex(i)
                return
        self.dataset_combo.addItem(p.name, str(p))
        self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)

    def _browse_dataset(self) -> None:
        start = self.dataset_combo.currentData() or str(REPO_ROOT)
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder", start)
        if folder:
            self.load_dataset_folder(folder)

    def _on_dataset_changed(self) -> None:
        self.video_combo.clear()
        self._dark_map_lookup.clear()
        self._pulse_csv = None
        ds = self.dataset_combo.currentData()
        if not ds:
            return
        videos, darks, pulse_csv = scan_dataset_videos(Path(ds), self.cfg.channels)
        self._dark_map_lookup = darks
        self._pulse_csv = pulse_csv
        for ch_id, (wl, vpath) in sorted(videos.items()):
            self.video_combo.addItem(f"CH{ch_id} ({wl} nm) — {vpath.name}", (ch_id, str(vpath)))
        # Default to CH3 (1064 nm) if available, as used in repo pipelines
        for i in range(self.video_combo.count()):
            if "1064" in self.video_combo.itemText(i):
                self.video_combo.setCurrentIndex(i)
                break
        csv_txt = "พบ pulse_data.csv (ใช้ cPPG จริง)" if pulse_csv else "ไม่พบ pulse_data.csv (ใช้ cPPG จำลองอ้างอิง)"
        self.info_lbl.setText(csv_txt)

    def _on_mode_changed(self, mode_text: str) -> None:
        if mode_text == "Baseline":
            self.bp_low_spin.setValue(0.7)
            self.bp_high_spin.setValue(3.0)
        else:
            self.bp_low_spin.setValue(0.5)
            self.bp_high_spin.setValue(5.0)

    @staticmethod
    def _is_thread_running(worker: Optional[QThread]) -> bool:
        if worker is None:
            return False
        try:
            return bool(worker.isRunning())
        except RuntimeError:
            return False

    def run_analysis(self) -> None:
        if self._is_thread_running(self._worker):
            return
        if self.bp_low_spin.value() >= self.bp_high_spin.value():
            QMessageBox.warning(
                self,
                "ค่ากรองความถี่ไม่ถูกต้อง",
                "ความถี่ต่ำสุด (Low) ต้องน้อยกว่าความถี่สูงสุด (High)",
            )
            return
        item = self.video_combo.currentData()
        if not item:
            QMessageBox.warning(self, "ไม่พบวิดีโอ", "กรุณาเลือกไฟล์วิดีโอที่ต้องการวิเคราะห์ก่อน")
            return
        ch_id, vpath_str = item
        dark_path = self._dark_map_lookup.get(ch_id)
        chosen_roi = self._live_roi if (self.use_roi_chk.isChecked() and self._live_roi is not None) else None

        self.run_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.progress_bar.setValue(0)

        self._worker = _PulseWorker(
            video_path=Path(vpath_str),
            modality=self.mod_combo.currentText(),
            mode=self.mode_combo.currentText(),
            pulse_csv=self._pulse_csv,
            dark_path=dark_path,
            bp_low=self.bp_low_spin.value(),
            bp_high=self.bp_high_spin.value(),
            max_frames=self.frames_spin.value(),
            roi=chosen_roi,
            trim_start_s=5.0 if self.trim_start_chk.isChecked() else 0.0,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _cancel_analysis(self) -> None:
        if self._is_thread_running(self._worker):
            self.cancel_btn.setEnabled(False)
            self.info_lbl.setText("กำลังยกเลิกการวิเคราะห์...")
            self._worker.cancel()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.info_lbl.setText(msg)
        self.status_message.emit(msg)

    def _on_cancelled(self) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(self._result is not None)
        self.progress_bar.setValue(0)
        self.info_lbl.setText("ยกเลิกการวิเคราะห์ชีพจรแล้ว")
        self.status_message.emit("ยกเลิกการวิเคราะห์ชีพจรแล้ว")

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(self._result is not None)
        self.info_lbl.setText(f"Error: {err}")
        QMessageBox.warning(self, "Pulse Analysis Error", err)

    def _on_finished(self, res: PulseAnalysisResult) -> None:
        self._result = res
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(True)

        # Update KPI cards
        self.kpi_hr.set_value(f"{res.est_hr_bpm:.1f}")
        ref_unit = "BPM (Synth)" if res.used_synthetic_cppg else "BPM (CSV)"
        self.kpi_ref.set_value(f"{res.ref_hr_bpm:.1f}", ref_unit)
        self.kpi_err.set_value(f"{res.hr_error_bpm:.1f}")
        self.kpi_snr.set_value(f"{res.snr_db:.1f}")
        self.kpi_r.set_value(f"{res.pearson_r:.3f}")
        sg_txt = f"SG {res.best_sg}" if res.best_sg > 0 else "No SG"
        self.kpi_best.set_value(f"BW{res.best_bw}/{sg_txt}")
        self.kpi_sqi.set_value(f"{res.best_score:.1f}", f"{res.passed_candidates}/{res.total_candidates} pass")

        # 1. Waveform Overlay
        self.wave_plot.clear()
        sig_color = COLORS["accent_green"] if res.modality == "SPG" else COLORS["accent_red"]
        self.wave_plot.plot(
            res.t_sig,
            res.sig_filtered,
            pen=pg.mkPen(sig_color, width=2),
            name=f"{res.modality} ({res.est_hr_bpm:.1f} BPM)",
        )
        self.wave_plot.plot(
            res.t_cppg,
            res.cppg_filtered,
            pen=pg.mkPen(COLORS["accent_cyan"], width=1.4, style=Qt.DashLine),
            name=f"cPPG Ref ({res.ref_hr_bpm:.1f} BPM)",
        )

        # 2. SQI Heatmap
        if res.mode == "Baseline" or not np.any(np.isfinite(res.sqi_heatmap)):
            self.heat_img.clear()
            self.p_heat.setTitle(
                f"โหมด Baseline (BW={res.best_bw}) — ไม่ได้ทำ SQI Filter Sweep"
            )
        else:
            hm = np.nan_to_num(res.sqi_heatmap, nan=0.0)
            self.heat_img.setLookupTable(_get_lut("viridis"))
            self.heat_img.setImage(hm, autoLevels=False, levels=(0.0, 100.0))
            self.p_heat.setTitle(
                f"SQI Sweep Heatmap — Best: BW={res.best_bw}, SG={res.best_sg} ({res.best_score:.1f})"
            )
            # Label axes with real SG windows & BW orders
            x_ticks = [(j + 0.5, str(w)) for j, w in enumerate(res.sg_windows)]
            y_ticks = [(i + 0.5, str(o)) for i, o in enumerate(res.orders)]
            self.p_heat.getAxis("bottom").setTicks([x_ticks])
            self.p_heat.getAxis("left").setTicks([y_ticks])

        # 3. FFT Spectrum
        self.p_fft.clear()
        s_mask = (res.freqs_sig >= 0.4) & (res.freqs_sig <= 4.0)
        c_mask = (res.freqs_cppg >= 0.4) & (res.freqs_cppg <= 4.0)
        s_mag = res.mag_sig[s_mask]
        c_mag = res.mag_cppg[c_mask]
        if s_mag.size > 0:
            s_max = float(np.nanmax(s_mag))
            if not np.isfinite(s_max) or s_max <= 0.0:
                s_max = 1.0
            self.p_fft.plot(
                res.freqs_sig[s_mask] * 60.0,
                np.nan_to_num(s_mag, nan=0.0) / (s_max + 1e-9),
                pen=pg.mkPen(sig_color, width=2),
                name=res.modality,
            )
        if c_mag.size > 0:
            c_max = float(np.nanmax(c_mag))
            if not np.isfinite(c_max) or c_max <= 0.0:
                c_max = 1.0
            self.p_fft.plot(
                res.freqs_cppg[c_mask] * 60.0,
                np.nan_to_num(c_mag, nan=0.0) / (c_max + 1e-9),
                pen=pg.mkPen(COLORS["accent_cyan"], width=1.4, style=Qt.DashLine),
                name="cPPG",
            )

        # 4. Averaged Beat Morphology
        self.p_morph.clear()
        upper = self.p_morph.plot(
            res.beat_phase, res.mean_beat_sig + res.std_beat_sig, pen=pg.mkPen(None)
        )
        lower = self.p_morph.plot(
            res.beat_phase, res.mean_beat_sig - res.std_beat_sig, pen=pg.mkPen(None)
        )
        fill = pg.FillBetweenItem(upper, lower, brush=pg.mkBrush(16, 185, 129, 55))
        self.p_morph.addItem(fill)
        self.p_morph.plot(
            res.beat_phase, res.mean_beat_sig, pen=pg.mkPen(sig_color, width=2.2), name=f"Mean {res.modality}"
        )
        self.p_morph.plot(
            res.beat_phase,
            res.mean_beat_cppg,
            pen=pg.mkPen(COLORS["accent_cyan"], width=1.6, style=Qt.DashLine),
            name="Mean cPPG",
        )

        # 5. Bland-Altman Plot
        self.p_ba.clear()
        scatter = pg.ScatterPlotItem(
            x=res.ba_means,
            y=res.ba_diffs,
            size=9,
            brush=pg.mkBrush(COLORS["accent_amber"]),
            pen=pg.mkPen("#ffffff", width=0.8),
        )
        self.p_ba.addItem(scatter)
        self.p_ba.addLine(y=res.ba_bias, pen=pg.mkPen(COLORS["accent_green"], width=1.8))
        self.p_ba.addLine(
            y=res.ba_loa_upper, pen=pg.mkPen(COLORS["accent_red"], width=1.4, style=Qt.DashLine)
        )
        self.p_ba.addLine(
            y=res.ba_loa_lower, pen=pg.mkPen(COLORS["accent_red"], width=1.4, style=Qt.DashLine)
        )
        self.p_ba.setTitle(
            f"Bland-Altman (Bias={res.ba_bias:+.1f}, LoA=[{res.ba_loa_lower:.1f}, {res.ba_loa_upper:.1f}])"
        )

    def _export_results(self) -> None:
        if self._result is None:
            return
        if self._is_thread_running(self._export_worker):
            self.status_message.emit("กำลังส่งออกรายงาน SPG/iPPG อยู่ กรุณารอสักครู่...")
            return
        self._last_export_dir.mkdir(parents=True, exist_ok=True)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "เลือกโฟลเดอร์ปลายทางสำหรับส่งออกรายงาน SPG / iPPG",
            str(self._last_export_dir),
        )
        if not chosen:
            return
        self._last_export_dir = Path(chosen)
        self.export_btn.setEnabled(False)
        self.info_lbl.setText("กำลังส่งออกรายงาน PNG (250 dpi) เบื้องหลัง...")
        self.status_message.emit("กำลังส่งออกรายงาน SPG/iPPG (250 dpi) เบื้องหลัง...")

        worker = _PulseExportWorker(self._result, self._last_export_dir)
        worker.finished_export.connect(self._on_export_finished)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(worker.deleteLater)
        self._export_worker = worker
        worker.start()

    def _on_export_finished(self, out_dir: Path) -> None:
        self._export_worker = None
        self.export_btn.setEnabled(self._result is not None)
        self.info_lbl.setText(f"ส่งออกรายงานสำเร็จ: {out_dir.name}")
        self.status_message.emit(f"ส่งออกรายงาน SPG/iPPG แล้วที่: {out_dir}")
        show_saved_folder_dialog(
            self,
            "ส่งออกรายงานสำเร็จ",
            f"บันทึก summary.json, ไฟล์ .npy และภาพรายงาน PNG ไว้ที่:\n{out_dir}",
            out_dir,
        )

    def _on_export_failed(self, err: str) -> None:
        self._export_worker = None
        self.export_btn.setEnabled(self._result is not None)
        self.info_lbl.setText(f"ส่งออกรายงานไม่สำเร็จ: {err}")
        QMessageBox.warning(self, "ส่งออกรายงานไม่สำเร็จ", err)

    def shutdown(self) -> None:
        if self._is_thread_running(self._worker):
            try:
                self._worker.cancel()
                self._worker.wait(4000)
            except RuntimeError:
                pass
        if self._is_thread_running(self._export_worker):
            try:
                self._export_worker.wait(6000)
            except RuntimeError:
                pass
