"""Clean optical viewport with draggable RectROI, IEC 60825-1 Laser/Replay badge & live exposure readout."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from dashboard.core.processing.realtime_engine import compute_spatial_k_map
from dashboard.ui.icons import icon_size, svg_icon, svg_pixmap
from dashboard.ui.theme import COLORS

TABULAR_FONT = "'Bahnschrift', 'Arial', 'Segoe UI', sans-serif"


def _get_lut(cmap_name: str) -> Optional[np.ndarray]:
    if cmap_name == "gray":
        return None
    try:
        cmap = pg.colormap.get(cmap_name, source="matplotlib")
        return cmap.getLookupTable(0.0, 1.0, 256)
    except Exception:
        try:
            cmap = pg.colormap.get(cmap_name)
            return cmap.getLookupTable(0.0, 1.0, 256)
        except Exception:
            return None


class RoiViewport(QWidget):
    """Clinical optical camera viewport with REPLAY/LASER mode badge, live Mean/Max/Clip & RectROI."""

    roi_changed = Signal(int, int, int, int)
    active_channel_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mode = "Single"
        self._selected_channel: int = 0
        self._auto_levels = True
        self._latest_frames: dict[int, tuple[int, np.ndarray]] = {}
        self._roi_initialized = False
        self._stream_state: str = "standby"  # "standby" | "replay" | "live_laser"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(5)

        # ---- Single Slim Header Bar: Camera + Mode Badge + Exposure Telemetry + Icon Controls ----
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)
        bar.setSpacing(6)

        self._cam_ico = QLabel()
        self._cam_ico.setStyleSheet("background: transparent;")
        self._cam_ico.setPixmap(svg_pixmap("camera", COLORS["icon_default"], 15))
        bar.addWidget(self._cam_ico)

        self.title_lbl = QLabel("CS135MUN")
        self.title_lbl.setStyleSheet(
            f"background: transparent; font-weight: 700; color: {COLORS['text_primary']};"
        )
        bar.addWidget(self.title_lbl)

        # Unmistakable IEC 62366-1 / IEC 60825-1 Mode Pill (REPLAY vs LIVE LASER)
        self.mode_badge_frame = QFrame()
        self.mode_badge_frame.setObjectName("modeBadge")
        mb_lay = QHBoxLayout(self.mode_badge_frame)
        mb_lay.setContentsMargins(7, 2, 8, 2)
        mb_lay.setSpacing(4)
        self._badge_ico = QLabel()
        self._badge_ico.setStyleSheet("background: transparent;")
        self._badge_lbl = QLabel("STANDBY")
        mb_lay.addWidget(self._badge_ico)
        mb_lay.addWidget(self._badge_lbl)
        bar.addWidget(self.mode_badge_frame)

        # Live Exposure Telemetry (Mean / Max / Clip %) + ROI size in tabular digits
        self.exposure_lbl = QLabel("Mean -- · Max -- · Clip 0.0%")
        self.exposure_lbl.setToolTip("ค่าความสว่างเซ็นเซอร์ในกรอบ ROI (0–255) เพื่อช่วยปรับ Exposure / กำลังเลเซอร์")
        bar.addWidget(self.exposure_lbl)

        self.roi_info_lbl = QLabel("")
        bar.addWidget(self.roi_info_lbl)
        bar.addStretch(1)

        # Segmented Icon View Toggle: [ Single | Quad 2x2 | Live BFI ]
        seg = QFrame()
        seg.setProperty("role", "seg_group")
        seg_lay = QHBoxLayout(seg)
        seg_lay.setContentsMargins(2, 2, 2, 2)
        seg_lay.setSpacing(2)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_btns: dict[str, tuple[QPushButton, str]] = {}

        mode_specs = [
            ("Single", "single_frame", "แสดงภาพเดี่ยว (Single Channel)"),
            ("Quad", "map_grid", "แสดงพร้อมกัน 4 เลเซอร์ (Quad 2×2)"),
            ("BFI", "bfi_layers", "แผนที่การไหลเวียนเลือดแบบสด (Live BFI 1/K²)"),
        ]
        for key, ico_name, tip in mode_specs:
            b = QPushButton()
            b.setProperty("role", "seg_btn")
            b.setCheckable(True)
            b.setFixedSize(30, 24)
            b.setIconSize(icon_size(14))
            b.setToolTip(tip)
            b.clicked.connect(lambda checked=False, k=key: self.set_view_mode(k))
            self._mode_group.addButton(b)
            seg_lay.addWidget(b)
            self._mode_btns[key] = (b, ico_name)

        self._mode_btns["Single"][0].setChecked(True)
        bar.addWidget(seg)

        # Channel selector (shown in Single & BFI modes)
        self.ch_combo = QComboBox()
        self.ch_combo.addItem("CH0 · 786 nm", 0)
        self.ch_combo.addItem("CH1 · 520 nm", 1)
        self.ch_combo.addItem("CH2 · 787 nm", 2)
        self.ch_combo.addItem("CH3 · 1064 nm", 3)
        self.ch_combo.currentIndexChanged.connect(self._on_channel_changed)
        bar.addWidget(self.ch_combo)

        # Reset ROI icon button
        self.reset_roi_btn = QPushButton()
        self.reset_roi_btn.setProperty("role", "icon_btn")
        self.reset_roi_btn.setFixedSize(28, 28)
        self.reset_roi_btn.setIconSize(icon_size(15))
        self.reset_roi_btn.setToolTip("รีเซ็ตกรอบ ROI กลับตรงกลาง")
        self.reset_roi_btn.clicked.connect(self.reset_roi)
        bar.addWidget(self.reset_roi_btn)

        root.addLayout(bar)

        # Stacked optical canvas
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        # Page 0: Single View
        self.single_glw = pg.GraphicsLayoutWidget()
        self.single_glw.setBackground(COLORS["cam_bed"])
        self.single_plot = self.single_glw.addPlot()
        self.single_plot.setAspectLocked(True)
        self.single_plot.invertY(True)
        self.single_plot.hideAxis("bottom")
        self.single_plot.hideAxis("left")
        self.single_img = pg.ImageItem()
        self.single_plot.addItem(self.single_img)

        self.roi_item = pg.RectROI(
            [120, 120],
            [180, 180],
            pen=pg.mkPen("#F59E0B", width=1.8),
            hoverPen=pg.mkPen("#38BDF8", width=2.2),
        )
        self.roi_item.sigRegionChangeFinished.connect(self._emit_roi)
        self.single_plot.addItem(self.roi_item)
        self.stack.addWidget(self.single_glw)

        # Page 1: Quad 2x2 View
        self.quad_glw = pg.GraphicsLayoutWidget()
        self.quad_glw.setBackground(COLORS["cam_bed"])
        self._quad_plots: dict[int, pg.PlotItem] = {}
        self._quad_imgs: dict[int, pg.ImageItem] = {}
        for row, col, ch_id in ((0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)):
            p = self.quad_glw.addPlot(row=row, col=col, title=f"CH{ch_id}")
            p.setAspectLocked(True)
            p.invertY(True)
            p.hideAxis("bottom")
            p.hideAxis("left")
            img_item = pg.ImageItem()
            p.addItem(img_item)
            self._quad_plots[ch_id] = p
            self._quad_imgs[ch_id] = img_item
        self.stack.addWidget(self.quad_glw)

        self.set_stream_state("standby")
        self.refresh_theme()

    def set_stream_state(self, state: str) -> None:
        """Update IEC 62366-1 / IEC 60825-1 mode badge ('standby' | 'replay' | 'live_laser')."""
        self._stream_state = state
        if state == "live_laser":
            fg, bg, bd = COLORS["alarm_high"], COLORS["alarm_high_bg"], COLORS["alarm_high"]
            ico, txt = "laser_beam", "LASER ACTIVE · 4-CH NIR"
            tip = "กำลังยิง Trigger กล้องและเลเซอร์จริง (520 / 786 / 787 / 1064 nm)"
        elif state == "replay":
            fg, bg, bd = COLORS["alarm_low"], COLORS["alarm_low_bg"], COLORS["alarm_low"]
            ico, txt = "replay_badge", "REPLAY MODE"
            tip = "กำลังเล่นข้อมูลวิดีโอย้อนหลัง (ไม่ใช่สัญญาณคนไข้สด)"
        else:
            fg, bg, bd = COLORS["text_muted"], COLORS["bg_card"], COLORS["border"]
            ico, txt = "circle_idle", "STANDBY"
            tip = "กล้องยังไม่เริ่มสตรีม"

        self._badge_ico.setPixmap(svg_pixmap(ico, fg, 13))
        self._badge_lbl.setText(txt)
        self._badge_lbl.setStyleSheet(
            f"background: transparent; color: {fg}; font-family: {TABULAR_FONT}; font-size: 11.5px; font-weight: 700;"
        )
        self.mode_badge_frame.setStyleSheet(
            f"#modeBadge {{ background-color: {bg}; border: 1px solid {bd}; border-radius: 10px; }}"
        )
        self.mode_badge_frame.setToolTip(tip)

    def update_exposure_readout(self, mean_val: float, max_val: float, clip_pct: float) -> None:
        if clip_pct >= 5.0:
            col = COLORS["alarm_high"]
        elif clip_pct >= 1.0 or mean_val < 20.0:
            col = COLORS["alarm_med"]
        else:
            col = COLORS["text_muted"]
        self.exposure_lbl.setText(f"Mean {mean_val:5.1f} · Max {max_val:3.0f} · Clip {clip_pct:4.1f}%")
        self.exposure_lbl.setStyleSheet(
            f"background: transparent; color: {col}; font-family: {TABULAR_FONT}; font-size: 12px; font-weight: 600; padding-left: 4px;"
        )

    def _refresh_icons(self) -> None:
        self._cam_ico.setPixmap(svg_pixmap("camera", COLORS["icon_default"], 15))
        self.reset_roi_btn.setIcon(svg_icon("crosshair", COLORS["icon_default"], 15))
        for key, (btn, ico_name) in self._mode_btns.items():
            col = COLORS["action_start"] if key == self._mode else COLORS["text_muted"]
            btn.setIcon(svg_icon(ico_name, col, 14))

    def set_view_mode(self, mode_key: str) -> None:
        self._mode = mode_key
        if mode_key in self._mode_btns:
            self._mode_btns[mode_key][0].setChecked(True)
        if mode_key == "Quad":
            self.stack.setCurrentIndex(1)
            self.ch_combo.setVisible(False)
        else:
            self.stack.setCurrentIndex(0)
            self.ch_combo.setVisible(True)
            lut = _get_lut("inferno") if mode_key == "BFI" else None
            self.single_img.setLookupTable(lut)
        self._refresh_icons()
        self.refresh_display()

    def set_available_channels(self, ch_list: list[tuple[int, int]]) -> None:
        if not ch_list:
            return
        self.ch_combo.blockSignals(True)
        self.ch_combo.clear()
        for ch_id, wl in ch_list:
            self.ch_combo.addItem(f"CH{ch_id} · {wl} nm", ch_id)
            if ch_id in self._quad_plots:
                self._quad_plots[ch_id].setTitle(f"CH{ch_id} · {wl} nm", color="#CBD5E1")
        self.ch_combo.setCurrentIndex(0)
        self._selected_channel = ch_list[0][0]
        self.ch_combo.blockSignals(False)
        self.active_channel_changed.emit(self._selected_channel)

    def _on_channel_changed(self) -> None:
        ch = self.ch_combo.currentData()
        if ch is not None:
            self._selected_channel = int(ch)
            self.active_channel_changed.emit(self._selected_channel)
            self.refresh_display()

    def _emit_roi(self) -> None:
        pos = self.roi_item.pos()
        size = self.roi_item.size()
        x, y = max(0, int(round(pos.x()))), max(0, int(round(pos.y())))
        w, h = max(16, int(round(size.x()))), max(16, int(round(size.y())))
        self.roi_info_lbl.setText(f"ROI {w}×{h}")
        self.roi_changed.emit(x, y, w, h)

    def reset_roi(self) -> None:
        if self._selected_channel in self._latest_frames:
            img = self._latest_frames[self._selected_channel][1]
            h, w = img.shape[:2]
            rx, ry = int(w * 0.3), int(h * 0.3)
            rw, rh = max(32, int(w * 0.4)), max(32, int(h * 0.4))
            self.roi_item.setPos([rx, ry])
            self.roi_item.setSize([rw, rh])
            self._emit_roi()

    def get_current_image(self) -> Optional[np.ndarray]:
        if self._selected_channel in self._latest_frames:
            return self._latest_frames[self._selected_channel][1]
        if self._latest_frames:
            return next(iter(self._latest_frames.values()))[1]
        return None

    def update_frame(self, channel_id: int, wavelength_nm: int, image: np.ndarray) -> None:
        self._latest_frames[channel_id] = (wavelength_nm, image)
        if not self._roi_initialized:
            h, w = image.shape[:2]
            rx, ry = int(w * 0.3), int(h * 0.3)
            rw, rh = max(32, int(w * 0.4)), max(32, int(h * 0.4))
            self.roi_item.setPos([rx, ry])
            self.roi_item.setSize([rw, rh])
            self._roi_initialized = True
            self._emit_roi()

    def refresh_theme(self) -> None:
        self.single_glw.setBackground(COLORS["cam_bed"])
        self.quad_glw.setBackground(COLORS["cam_bed"])
        self.title_lbl.setStyleSheet(
            f"background: transparent; font-weight: 700; color: {COLORS['text_primary']};"
        )
        self.exposure_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-family: {TABULAR_FONT}; font-size: 12px; padding-left: 4px;"
        )
        self.roi_info_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-family: {TABULAR_FONT}; font-size: 11.5px; padding-left: 4px;"
        )
        self.set_stream_state(self._stream_state)
        self._refresh_icons()
        self.refresh_display()

    def refresh_display(self) -> None:
        if not self._latest_frames:
            return
        if self._mode == "Quad":
            for ch_id, (wl, img) in self._latest_frames.items():
                if ch_id in self._quad_imgs:
                    self._quad_plots[ch_id].setTitle(f"CH{ch_id} · {wl} nm", color="#CBD5E1")
                    self._quad_imgs[ch_id].setImage(img, autoLevels=self._auto_levels)
            return

        entry = self._latest_frames.get(self._selected_channel)
        if entry is None:
            ch_fallback, entry = next(iter(self._latest_frames.items()))
            self._selected_channel = ch_fallback
        wl, img = entry

        if self._mode == "BFI":
            step = 2 if max(img.shape[:2]) > 400 else 1
            _, bfi = compute_spatial_k_map(img[::step, ::step], window_size=7)
            vmax = float(np.nanpercentile(bfi, 95)) or 1.0
            self.single_img.setImage(bfi, autoLevels=False, levels=(0.0, vmax))
            self.single_img.setRect(0, 0, img.shape[1], img.shape[0])
        else:
            self.single_img.setImage(img, autoLevels=self._auto_levels)
            self.single_img.setRect(0, 0, img.shape[1], img.shape[0])
