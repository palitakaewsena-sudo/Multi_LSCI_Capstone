"""Tab 2: 2D Temporal LSCI, BFI (1/K^2), Spatial Profile & Wavelength Differencing."""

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
from dashboard.core.models import AppConfig, LsciBatchResult
from dashboard.core.processing.lsci_mapper import (
    export_lsci_results,
    run_lsci_dataset_analysis,
)
from dashboard.ui.dialogs import show_saved_folder_dialog
from dashboard.ui.icons import icon_size, svg_icon
from dashboard.ui.theme import COLORS, style_pyqtgraph_plot
from dashboard.ui.widgets.roi_viewport import _get_lut


class _LsciWorker(QThread):
    progress = Signal(int, str)
    finished_result = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, dataset_dir: Path, cfg: AppConfig, max_frames: int, apply_fpn: bool):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.cfg = cfg
        self.max_frames = max_frames
        self.apply_fpn = apply_fpn
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            res = run_lsci_dataset_analysis(
                dataset_dir=self.dataset_dir,
                channels_cfg=self.cfg.channels,
                differencing_pairs=self.cfg.differencing_pairs,
                max_frames=self.max_frames,
                apply_fpn=self.apply_fpn,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                cancel_event=self._cancel_event,
            )
            self.finished_result.emit(res)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class _LsciExportWorker(QThread):
    finished_export = Signal(object)  # out_dir Path
    failed = Signal(str)

    def __init__(self, batch: LsciBatchResult, output_root: Path, bfi_cmap: str):
        super().__init__()
        self.batch = batch
        self.output_root = output_root
        self.bfi_cmap = bfi_cmap

    def run(self) -> None:
        try:
            out_dir = export_lsci_results(
                self.batch,
                self.output_root,
                bfi_cmap=self.bfi_cmap,
            )
            self.finished_export.emit(out_dir)
        except Exception as exc:
            self.failed.emit(str(exc))


class LsciTab(QWidget):
    """2D Perfusion Mapping tab: Mean Intensity, Temporal K, BFI, Wavelength Differencing & Profile."""

    status_message = Signal(str)

    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.cfg = config
        self._batch: Optional[LsciBatchResult] = None
        self._worker: Optional[_LsciWorker] = None
        self._export_worker: Optional[_LsciExportWorker] = None
        self._last_export_dir: Path = REPO_ROOT / "results" / "temporal_apu"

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

        # Row 1: Dataset & Compute
        bar = QHBoxLayout()
        bar.setSpacing(8)

        bar.addWidget(QLabel("ชุดข้อมูล:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.dataset_combo.setMinimumContentsLength(16)
        self.dataset_combo.setMinimumWidth(160)
        bar.addWidget(self.dataset_combo)

        self.browse_btn = QPushButton()
        self.browse_btn.setProperty("role", "icon_btn")
        self.browse_btn.setFixedSize(30, 28)
        self.browse_btn.setIcon(svg_icon("folder_open", COLORS["icon_default"], 15))
        self.browse_btn.setIconSize(icon_size(15))
        self.browse_btn.setToolTip("เลือกโฟลเดอร์ชุดข้อมูลอื่น")
        self.browse_btn.clicked.connect(self._browse_dataset)
        bar.addWidget(self.browse_btn)

        bar.addWidget(QLabel("จำนวนเฟรม:"))
        self.frames_spin = QSpinBox()
        self.frames_spin.setRange(20, 1800)
        self.frames_spin.setSingleStep(30)
        self.frames_spin.setValue(300)
        bar.addWidget(self.frames_spin)

        self.fpn_chk = QCheckBox("แก้ FPN (Dark Frame)")
        self.fpn_chk.setChecked(True)
        bar.addWidget(self.fpn_chk)

        bar.addWidget(QLabel("โทนสี BFI:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["inferno", "turbo", "viridis", "plasma", "gray"])
        self.cmap_combo.currentTextChanged.connect(self._render_maps)
        bar.addWidget(self.cmap_combo)

        self.run_btn = QPushButton("คำนวณ 2D LSCI")
        self.run_btn.setProperty("accent", "primary")
        self.run_btn.setIcon(svg_icon("play", "#FFFFFF", 14))
        self.run_btn.setIconSize(icon_size(14))
        self.run_btn.clicked.connect(self.run_analysis)
        bar.addWidget(self.run_btn)

        self.cancel_btn = QPushButton("ยกเลิก")
        self.cancel_btn.setProperty("accent", "danger")
        self.cancel_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 14))
        self.cancel_btn.setIconSize(icon_size(14))
        self.cancel_btn.setToolTip("ยกเลิกการคำนวณ 2D LSCI")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_analysis)
        bar.addWidget(self.cancel_btn)

        self.export_btn = QPushButton("ส่งออก")
        self.export_btn.setProperty("accent", "success")
        self.export_btn.setIcon(svg_icon("download", COLORS["icon_default"], 14))
        self.export_btn.setIconSize(icon_size(14))
        self.export_btn.setToolTip("ส่งออกแผนที่ PNG / NPY")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_results)
        bar.addWidget(self.export_btn)

        bar.addStretch(1)
        tb_lay.addLayout(bar)

        # Row 2: Channel / Diff Selector + Sleek Progress Bar
        sub_bar = QHBoxLayout()
        sub_bar.setSpacing(8)
        sub_bar.addWidget(QLabel("ช่องที่ดู:"))
        self.ch_combo = QComboBox()
        self.ch_combo.setMinimumWidth(145)
        self.ch_combo.currentIndexChanged.connect(self._render_maps)
        sub_bar.addWidget(self.ch_combo)

        sub_bar.addWidget(QLabel("คู่เปรียบเทียบความลึก:"))
        self.diff_combo = QComboBox()
        self.diff_combo.setMinimumWidth(145)
        self.diff_combo.currentIndexChanged.connect(self._render_diff_map)
        sub_bar.addWidget(self.diff_combo)

        self.diff_mode_combo = QComboBox()
        self.diff_mode_combo.addItem("สูตร ΔBFI (ปรับสเกล)", "bfi")
        self.diff_mode_combo.addItem("สูตร ΔK ดิบ (สูตรทีม)", "k")
        self.diff_mode_combo.setToolTip("สลับสูตรเปรียบเทียบความลึกระหว่าง ΔBFI แบบปรับสเกล กับ ΔK ดิบตามสคริปต์ของทีม")
        self.diff_mode_combo.currentIndexChanged.connect(self._render_diff_map)
        sub_bar.addWidget(self.diff_mode_combo)

        self.summary_lbl = QLabel("เลือกชุดข้อมูลแล้วกด 'คำนวณ 2D LSCI'")
        self.summary_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.summary_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        sub_bar.addWidget(self.summary_lbl, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        sub_bar.addWidget(self.progress_bar)
        tb_lay.addLayout(sub_bar)
        root.addWidget(toolbar)

        # ---- Main Visual Area (Splitter: 2x2 Maps top, Spatial Profile bottom) ----
        vsplit = QSplitter(Qt.Vertical)

        self.maps_glw = pg.GraphicsLayoutWidget()

        self.p_mean = self.maps_glw.addPlot(row=0, col=0, title="Mean Intensity")
        self.p_k = self.maps_glw.addPlot(row=0, col=1, title="Temporal Speckle Contrast (K)")
        self.p_bfi = self.maps_glw.addPlot(row=1, col=0, title="Blood Flow Index — BFI (1/K²)")
        self.p_diff = self.maps_glw.addPlot(row=1, col=1, title="Wavelength Differencing (Deep - Shallow)")

        self.img_mean = pg.ImageItem()
        self.img_k = pg.ImageItem()
        self.img_bfi = pg.ImageItem()
        self.img_diff = pg.ImageItem()

        for p, img in (
            (self.p_mean, self.img_mean),
            (self.p_k, self.img_k),
            (self.p_bfi, self.img_bfi),
            (self.p_diff, self.img_diff),
        ):
            p.setAspectLocked(True)
            p.invertY(True)
            p.hideAxis("left")
            p.hideAxis("bottom")
            p.getViewBox().setDefaultPadding(0.01)
            p.addItem(img)

        # Live scientific pixel hover inspector across all 4 maps
        self.maps_glw.scene().sigMouseMoved.connect(self._on_map_mouse_moved)

        # Quantitative Colorbars (Medical LSCI scale legends)
        self.cb_k = pg.ColorBarItem(
            values=(0.0, 0.35),
            colorMap=pg.colormap.get("gray", source="matplotlib"),
            width=12,
            interactive=False,
            label="K",
        )
        self.cb_k.setImageItem(self.img_k, insert_in=self.p_k)

        self.cb_bfi = pg.ColorBarItem(
            values=(0.0, 100.0),
            colorMap=pg.colormap.get("inferno", source="matplotlib"),
            width=12,
            interactive=False,
            label="BFI (1/K²)",
        )
        self.cb_bfi.setImageItem(self.img_bfi, insert_in=self.p_bfi)

        self.cb_diff = pg.ColorBarItem(
            values=(-1.0, 1.0),
            colorMap=pg.colormap.get("coolwarm", source="matplotlib"),
            width=12,
            interactive=False,
            label="ΔBFI",
        )
        self.cb_diff.setImageItem(self.img_diff, insert_in=self.p_diff)

        vsplit.addWidget(self.maps_glw)

        # Bottom: Horizontal Midline Cross-Section Profile comparing wavelengths
        self.profile_plot = pg.PlotWidget(title="Horizontal Midline Speckle Contrast (K) Profile Across Wavelengths")
        self.profile_plot.showGrid(x=True, y=True, alpha=0.25)
        self.profile_plot.setLabel("bottom", "Horizontal Pixel X")
        self.profile_plot.setLabel("left", "Speckle Contrast (K)")
        self.profile_plot.addLegend(offset=(10, 6), colCount=4)
        vsplit.addWidget(self.profile_plot)
        vsplit.setSizes([520, 180])

        root.addWidget(vsplit, 1)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.browse_btn.setIcon(svg_icon("folder_open", COLORS["icon_default"], 15))
        self.cancel_btn.setIcon(svg_icon("stop", COLORS["alarm_high"], 14))
        self.export_btn.setIcon(svg_icon("download", COLORS["icon_default"], 14))
        self.maps_glw.setBackground(COLORS["bg_input"])
        self.profile_plot.setBackground(COLORS["bg_input"])
        style_pyqtgraph_plot(self.profile_plot.getPlotItem())
        for p in (self.p_mean, self.p_k, self.p_bfi, self.p_diff):
            style_pyqtgraph_plot(p)
        for cb in (self.cb_k, self.cb_bfi, self.cb_diff):
            ax = cb.axis
            if ax is not None:
                ax.setPen(pg.mkPen(COLORS["border"], width=1))
                ax.setTextPen(pg.mkPen(COLORS["text_muted"]))

    def _populate_datasets(self) -> None:
        self.dataset_combo.clear()
        for f in discover_dataset_folders():
            self.dataset_combo.addItem(f.name, str(f))
        for i in range(self.dataset_combo.count()):
            if "flowat1mm_3ms" in self.dataset_combo.itemText(i):
                self.dataset_combo.setCurrentIndex(i)
                break

    def load_dataset_folder(self, folder_path: str) -> None:
        p = Path(folder_path)
        for i in range(self.dataset_combo.count()):
            if self.dataset_combo.itemData(i) == str(p):
                self.dataset_combo.setCurrentIndex(i)
                return
        self.dataset_combo.addItem(p.name, str(p))
        self.dataset_combo.setCurrentIndex(self.dataset_combo.count() - 1)

    def _browse_dataset(self) -> None:
        start = self.dataset_combo.currentData() or str(REPO_ROOT)
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder", start)
        if folder:
            self.load_dataset_folder(folder)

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
        ds = self.dataset_combo.currentData()
        if not ds:
            QMessageBox.warning(self, "No Dataset", "Please select a dataset folder first.")
            return

        self.run_btn.setEnabled(False)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.progress_bar.setValue(0)

        self._worker = _LsciWorker(
            dataset_dir=Path(ds),
            cfg=self.cfg,
            max_frames=self.frames_spin.value(),
            apply_fpn=self.fpn_chk.isChecked(),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _cancel_analysis(self) -> None:
        if self._is_thread_running(self._worker):
            self.cancel_btn.setEnabled(False)
            self.summary_lbl.setText("กำลังยกเลิกการคำนวณ...")
            self._worker.cancel()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.summary_lbl.setText(msg)
        self.status_message.emit(msg)

    def _on_cancelled(self) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(self._batch is not None)
        self.progress_bar.setValue(0)
        self.summary_lbl.setText("ยกเลิกการคำนวณ 2D LSCI แล้ว")
        self.status_message.emit("ยกเลิกการคำนวณ 2D LSCI แล้ว")

    def _on_failed(self, err: str) -> None:
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(self._batch is not None)
        self.summary_lbl.setText(f"Error: {err}")
        QMessageBox.warning(self, "LSCI Analysis Error", err)

    def _on_finished(self, batch: LsciBatchResult) -> None:
        self._batch = batch
        self.run_btn.setEnabled(True)
        self.cancel_btn.setVisible(False)
        self.export_btn.setEnabled(True)

        self.ch_combo.blockSignals(True)
        self.ch_combo.clear()
        for ch_id, res in sorted(batch.channels.items()):
            fpn_tag = " [FPN]" if res.fpn_corrected else ""
            self.ch_combo.addItem(f"{res.label}{fpn_tag}", ch_id)
        self.ch_combo.blockSignals(False)

        self.diff_combo.blockSignals(True)
        self.diff_combo.clear()
        for name in batch.diff_maps:
            self.diff_combo.addItem(name, name)
        if not batch.diff_maps:
            self.diff_combo.addItem("(Need ≥2 paired wavelengths)", None)
        self.diff_combo.blockSignals(False)

        self.summary_lbl.setText(
            f"ประมวลผลสำเร็จ: {len(batch.channels)} ช่องสัญญาณ · {len(batch.diff_maps)} คู่ความลึก ({batch.dataset_dir.name})"
        )
        self._render_maps()
        self._render_diff_map()
        self._render_spatial_profiles()

    def _render_maps(self) -> None:
        if self._batch is None:
            return
        ch_id = self.ch_combo.currentData()
        if ch_id is None or ch_id not in self._batch.channels:
            return
        res = self._batch.channels[ch_id]

        self.p_mean.setTitle(f"Mean Intensity — {res.label} ({res.frame_count} เฟรม)")
        self.img_mean.setImage(res.mean_map, autoLevels=True)
        self.p_mean.autoRange(padding=0.01)

        fpn_txt = " (FPN)" if res.fpn_corrected else ""
        self.p_k.setTitle(f"Temporal Speckle Contrast K — {res.label}{fpn_txt}")
        self.img_k.setImage(res.k_map, autoLevels=False, levels=(0.0, 0.35))
        self.cb_k.setLevels((0.0, 0.35))
        self.p_k.autoRange(padding=0.01)

        cmap_name = self.cmap_combo.currentText()
        try:
            cm_bfi = pg.colormap.get(cmap_name, source="matplotlib")
            self.cb_bfi.setColorMap(cm_bfi)
        except Exception:
            self.img_bfi.setLookupTable(_get_lut(cmap_name))
        vmax = float(np.nanpercentile(res.bfi_map, 95))
        vmax = vmax if np.isfinite(vmax) and vmax > 0 else 1.0
        self.p_bfi.setTitle(f"BFI (1/K²) — {res.label} (p95={vmax:.1f})")
        self.img_bfi.setImage(res.bfi_map, autoLevels=False, levels=(0.0, vmax))
        self.cb_bfi.setLevels((0.0, vmax))
        self.p_bfi.autoRange(padding=0.01)

    def _active_diff_dict(self) -> tuple[dict[str, np.ndarray], str]:
        if self._batch is None:
            return {}, "ΔBFI"
        use_k = self.diff_mode_combo.currentData() == "k" and bool(self._batch.diff_maps_k)
        return (self._batch.diff_maps_k, "ΔK") if use_k else (self._batch.diff_maps, "ΔBFI")

    def _render_diff_map(self) -> None:
        if self._batch is None:
            return
        pair_name = self.diff_combo.currentData()
        diff_src, metric_tag = self._active_diff_dict()
        if not pair_name or pair_name not in diff_src:
            self.img_diff.clear()
            self.p_diff.setTitle("Wavelength Differencing (ต้องมีคู่ 520 / 787 / 1064 nm)")
            return

        dmap = diff_src[pair_name]
        lim = float(np.nanpercentile(np.abs(dmap), 98)) or 1.0
        try:
            self.cb_diff.setColorMap(pg.colormap.get("coolwarm", source="matplotlib"))
        except Exception:
            lut = _get_lut("coolwarm")
            if lut is None:
                lut = _get_lut("plasma")
            self.img_diff.setLookupTable(lut)
        self.cb_diff.axis.setLabel(metric_tag)
        self.p_diff.setTitle(f"Wavelength Differencing ({metric_tag}): {pair_name}")
        self.img_diff.setImage(dmap, autoLevels=False, levels=(-lim, lim))
        self.cb_diff.setLevels((-lim, lim))
        self.p_diff.autoRange(padding=0.01)

    def _render_spatial_profiles(self) -> None:
        self.profile_plot.clear()
        if self._batch is None:
            return
        palette = [
            COLORS["accent_cyan"],
            COLORS["accent_green"],
            COLORS["accent_amber"],
            COLORS["accent_red"],
        ]
        for idx, (_, res) in enumerate(sorted(self._batch.channels.items())):
            mid_y = res.k_map.shape[0] // 2
            y0 = max(0, mid_y - 5)
            y1 = min(res.k_map.shape[0], mid_y + 5)
            profile = np.mean(res.k_map[y0:y1, :], axis=0)
            color = palette[idx % len(palette)]
            self.profile_plot.plot(
                np.arange(len(profile)),
                profile,
                pen=pg.mkPen(color, width=1.8),
                name=res.label,
            )

    def _on_map_mouse_moved(self, scene_pos) -> None:
        if self._batch is None:
            return
        ch_id = self.ch_combo.currentData()
        if ch_id is None or ch_id not in self._batch.channels:
            return
        res = self._batch.channels[ch_id]
        h, w = res.k_map.shape[:2]
        for plot_item in (self.p_mean, self.p_k, self.p_bfi, self.p_diff):
            vb = plot_item.getViewBox()
            if vb.sceneBoundingRect().contains(scene_pos):
                pt = vb.mapSceneToView(scene_pos)
                x, y = int(pt.x()), int(pt.y())
                if 0 <= x < w and 0 <= y < h:
                    mean_v = float(res.mean_map[y, x])
                    k_v = float(res.k_map[y, x])
                    bfi_v = float(res.bfi_map[y, x])
                    diff_txt = ""
                    pair_name = self.diff_combo.currentData()
                    diff_src, metric_tag = self._active_diff_dict()
                    if pair_name and pair_name in diff_src:
                        dm = diff_src[pair_name]
                        if y < dm.shape[0] and x < dm.shape[1]:
                            diff_txt = f"  ·  {metric_tag}: {float(dm[y, x]):+.3f}"
                    self.status_message.emit(
                        f"พิกัด ({x}, {y})  ·  Mean: {mean_v:.1f}  ·  K: {k_v:.3f}  ·  BFI: {bfi_v:.1f}{diff_txt}"
                    )
                return

    def _export_results(self) -> None:
        if self._batch is None:
            return
        if self._is_thread_running(self._export_worker):
            self.status_message.emit("กำลังส่งออกแผนที่ LSCI อยู่ กรุณารอสักครู่...")
            return
        self._last_export_dir.mkdir(parents=True, exist_ok=True)
        chosen = QFileDialog.getExistingDirectory(
            self,
            "เลือกโฟลเดอร์ปลายทางสำหรับส่งออกแผนที่ 2D LSCI",
            str(self._last_export_dir),
        )
        if not chosen:
            return
        self._last_export_dir = Path(chosen)
        self.export_btn.setEnabled(False)
        self.summary_lbl.setText("กำลังส่งออกแผนที่ PNG (250 dpi) และไฟล์ .npy เบื้องหลัง...")
        self.status_message.emit("กำลังส่งออกแผนที่ 2D LSCI (250 dpi) เบื้องหลัง...")

        worker = _LsciExportWorker(
            self._batch,
            self._last_export_dir,
            bfi_cmap=self.cmap_combo.currentText(),
        )
        worker.finished_export.connect(self._on_export_finished)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(worker.deleteLater)
        self._export_worker = worker
        worker.start()

    def _on_export_finished(self, out_dir: Path) -> None:
        self._export_worker = None
        self.export_btn.setEnabled(self._batch is not None)
        self.summary_lbl.setText(f"ส่งออกแผนที่ LSCI สำเร็จ: {out_dir.name}")
        self.status_message.emit(f"ส่งออกแผนที่ LSCI แล้วที่: {out_dir}")
        show_saved_folder_dialog(
            self,
            "ส่งออกข้อมูลสำเร็จ",
            f"บันทึกแผนที่ PNG, กราฟ Profile, ตาราง lsci_summary.csv และไฟล์ .npy ไว้ที่:\n{out_dir}",
            out_dir,
        )

    def _on_export_failed(self, err: str) -> None:
        self._export_worker = None
        self.export_btn.setEnabled(self._batch is not None)
        self.summary_lbl.setText(f"ส่งออกข้อมูลไม่สำเร็จ: {err}")
        QMessageBox.warning(self, "ส่งออกข้อมูลไม่สำเร็จ", err)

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
