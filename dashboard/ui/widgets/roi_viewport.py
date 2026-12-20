"""Clean optical viewport with draggable RectROI, Low-Res Preview, IEC 60825-1 badge & exposure readout."""

from __future__ import annotations

import math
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
PREVIEW_MAX_LONG_SIDE = 360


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


def downsample_preview_image(img: np.ndarray, max_long_side: int = PREVIEW_MAX_LONG_SIDE) -> np.ndarray:
    """Downsample a 2D/3D camera frame for lightweight UI display without copying unnecessarily.

    Halves standard sensor frames (`img[::2, ::2]`) and ensures the displayed long side
    stays <= ~360 px while leaving small frames (<= 200 px) untouched.
    """
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side > max_long_side:
        step = max(2, int(math.ceil(long_side / float(max_long_side))))
    elif long_side > 200:
        step = 2
    else:
        step = 1
    return np.ascontiguousarray(img[::step, ::step]) if step > 1 else img


class RoiViewport(QWidget):
    """Clinical optical camera viewport with Low-Res Preview, REPLAY/LASER badge & full-res RectROI."""

    roi_changed = Signal(int, int, int, int)
    active_channel_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mode = "Single"
        self._selected_channel: int = 0
        self._latest_frames: dict[int, tuple[int, np.ndarray]] = {}
        self._roi_initialized = False
        self._stream_state: str = "standby"  # "standby" | "replay" | "live_laser"
        self._recording_mode: bool = False

        # Dirty-state caches to avoid redundant setStyleSheet / svg_pixmap / setTitle / autoLevels / setRect
        self._last_badge_key: Optional[tuple] = None
        self._last_exp_color: Optional[str] = None
        self._last_exp_text: str = ""
        self._quad_titles: dict[int, str] = {}
        self._quad_levels: dict[int, tuple[float, float]] = {}
        self._single_levels: dict[int, tuple[float, float]] = {}
        self._bfi_vmax_cache: float = 1.0
        self._single_rect_key: Optional[tuple[int, int, int, int]] = None
        self._quad_rect_keys: dict[int, tuple[int, int, int, int]] = {}
        self._dirty_display: bool = False
        self._display_tick_count: int = 0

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
            title = f"CH{ch_id}"
            p = self.quad_glw.addPlot(row=row, col=col, title=title)
            p.setAspectLocked(True)
            p.invertY(True)
            p.hideAxis("bottom")
            p.hideAxis("left")
            img_item = pg.ImageItem()
            p.addItem(img_item)
            self._quad_plots[ch_id] = p
            self._quad_imgs[ch_id] = img_item
            self._quad_titles[ch_id] = title
        self.stack.addWidget(self.quad_glw)

        self.set_stream_state("standby")
        self.refresh_theme()

    def set_recording_mode(self, recording: bool) -> None:
        """Toggle recording display optimization (pauses live full-frame BFI calculation)."""
        rec = bool(recording)
        if self._recording_mode == rec:
            return
        self._recording_mode = rec
        # Restore/switch LUT when entering or leaving recording while in BFI mode
        if self._mode == "BFI":
            lut = None if rec else _get_lut("inferno")
            self.single_img.setLookupTable(lut)
        self._dirty_display = True

    def set_stream_state(self, state: str, force: bool = False) -> None:
        """Update IEC 62366-1 / IEC 60825-1 mode badge ('standby' | 'replay' | 'live_laser' | 'webcam')."""
        self._stream_state = state
        if state == "live_laser":
            fg, bg, bd = COLORS["alarm_high"], COLORS["alarm_high_bg"], COLORS["alarm_high"]
            ico, txt = "laser_beam", "LASER ACTIVE · 4-CH NIR"
            tip = "กำลังยิง Trigger กล้องและเลเซอร์จริง (520 / 786 / 787 / 1064 nm)"
        elif state == "webcam":
            fg, bg, bd = COLORS["alarm_med"], COLORS["alarm_med_bg"], COLORS["alarm_med"]
            ico, txt = "camera", "WEBCAM TEST"
            tip = "กำลังใช้กล้องเว็บแคมทดสอบ (สำหรับลองลาก ROI และทดสอบระบบ ไม่ใช่เลเซอร์จริง)"
        elif state == "replay":
            fg, bg, bd = COLORS["alarm_low"], COLORS["alarm_low_bg"], COLORS["alarm_low"]
            ico, txt = "replay_badge", "REPLAY MODE"
            tip = "กำลังเล่นข้อมูลวิดีโอย้อนหลัง (ไม่ใช่สัญญาณคนไข้สด)"
        else:
            fg, bg, bd = COLORS["text_muted"], COLORS["bg_card"], COLORS["border"]
            ico, txt = "circle_idle", "STANDBY"
            tip = "กล้องยังไม่เริ่มสตรีม"

        key = (state, fg, bg, bd)
        if not force and key == self._last_badge_key:
            return
        self._last_badge_key = key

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

        txt = f"Mean {mean_val:5.1f} · Max {max_val:3.0f} · Clip {clip_pct:4.1f}%"
        if txt != self._last_exp_text:
            self._last_exp_text = txt
            self.exposure_lbl.setText(txt)
        if col != self._last_exp_color:
            self._last_exp_color = col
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
            if mode_key == "BFI" and not self._recording_mode:
                lut = _get_lut("inferno")
            else:
                lut = None
            self.single_img.setLookupTable(lut)
        self._refresh_icons()
        self._dirty_display = True
        self.refresh_display(force=True)

    def set_available_channels(self, ch_list: list[tuple[int, int]]) -> None:
        if not ch_list:
            return
        self.ch_combo.blockSignals(True)
        self.ch_combo.clear()
        for ch_id, wl in ch_list:
            self.ch_combo.addItem(f"CH{ch_id} · {wl} nm", ch_id)
            if ch_id in self._quad_plots:
                title = f"CH{ch_id} · {wl} nm"
                if self._quad_titles.get(ch_id) != title:
                    self._quad_plots[ch_id].setTitle(title, color="#CBD5E1")
                    self._quad_titles[ch_id] = title
        self.ch_combo.setCurrentIndex(0)
        self._selected_channel = ch_list[0][0]
        self.ch_combo.blockSignals(False)
        self._quad_levels.clear()
        self._single_levels.clear()
        self.active_channel_changed.emit(self._selected_channel)

    def _on_channel_changed(self) -> None:
        ch = self.ch_combo.currentData()
        if ch is not None:
            self._selected_channel = int(ch)
            self.active_channel_changed.emit(self._selected_channel)
            self._dirty_display = True
            self.refresh_display(force=True)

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

    def reset_roi_for_new_source(self) -> None:
        """Clear cached frames so RectROI re-centers automatically when switching source resolution."""
        self._latest_frames.clear()
        self._quad_levels.clear()
        self._single_levels.clear()
        self._roi_initialized = False

    def get_current_image(self) -> Optional[np.ndarray]:
        """Return full-resolution image of the currently selected channel (for Snapshots)."""
        if self._selected_channel in self._latest_frames:
            return self._latest_frames[self._selected_channel][1]
        if self._latest_frames:
            return next(iter(self._latest_frames.values()))[1]
        return None

    def update_frame(self, channel_id: int, wavelength_nm: int, image: np.ndarray) -> None:
        """Store latest full-resolution frame for a channel and initialize full-res RectROI once."""
        self._latest_frames[channel_id] = (wavelength_nm, image)
        self._dirty_display = True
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
        self._last_exp_color = None
        self.exposure_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-family: {TABULAR_FONT}; font-size: 12px; padding-left: 4px;"
        )
        self.roi_info_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-family: {TABULAR_FONT}; font-size: 11.5px; padding-left: 4px;"
        )
        self.set_stream_state(self._stream_state, force=True)
        self._refresh_icons()
        self.refresh_display(force=True)

    @staticmethod
    def _estimate_levels(preview: np.ndarray) -> tuple[float, float]:
        lo = float(np.min(preview))
        hi = float(np.max(preview))
        if hi - lo < 8.0:
            hi = min(255.0, lo + 32.0)
        return lo, hi

    def refresh_display(self, force: bool = False) -> None:
        if not self._latest_frames or (not force and not self._dirty_display):
            return
        self._dirty_display = False

        self._display_tick_count += 1
        recalc_levels = (self._display_tick_count % 12 == 1)

        if self._mode == "Quad":
            for ch_id, (wl, img) in self._latest_frames.items():
                if ch_id not in self._quad_imgs:
                    continue
                title = f"CH{ch_id} · {wl} nm"
                if self._quad_titles.get(ch_id) != title:
                    self._quad_plots[ch_id].setTitle(title, color="#CBD5E1")
                    self._quad_titles[ch_id] = title

                preview = downsample_preview_image(img, max_long_side=240)
                if recalc_levels or ch_id not in self._quad_levels:
                    self._quad_levels[ch_id] = self._estimate_levels(preview)
                levels = self._quad_levels[ch_id]
                item = self._quad_imgs[ch_id]
                item.setImage(preview, autoLevels=False, levels=levels)
                rkey = (preview.shape[0], preview.shape[1], img.shape[0], img.shape[1])
                if self._quad_rect_keys.get(ch_id) != rkey:
                    item.setRect(0, 0, img.shape[1], img.shape[0])
                    self._quad_rect_keys[ch_id] = rkey
            return

        entry = self._latest_frames.get(self._selected_channel)
        if entry is None:
            ch_fallback, entry = next(iter(self._latest_frames.items()))
            self._selected_channel = ch_fallback
        wl, img = entry
        full_h, full_w = img.shape[:2]
        preview = downsample_preview_image(img, max_long_side=PREVIEW_MAX_LONG_SIDE)

        if self._mode == "BFI" and not self._recording_mode:
            _, bfi = compute_spatial_k_map(preview, window_size=7)
            if recalc_levels or self._bfi_vmax_cache <= 0.0:
                sub_bfi = bfi[::2, ::2] if bfi.size > 1024 else bfi
                vmax = float(np.percentile(sub_bfi, 95))
                self._bfi_vmax_cache = vmax if np.isfinite(vmax) and vmax > 0.0 else 1.0
            self.single_img.setImage(bfi, autoLevels=False, levels=(0.0, self._bfi_vmax_cache))
            rkey = (bfi.shape[0], bfi.shape[1], full_h, full_w)
            if self._single_rect_key != rkey:
                self.single_img.setRect(0, 0, full_w, full_h)
                self._single_rect_key = rkey
        else:
            if recalc_levels or self._selected_channel not in self._single_levels:
                self._single_levels[self._selected_channel] = self._estimate_levels(preview)
            levels = self._single_levels[self._selected_channel]
            self.single_img.setImage(preview, autoLevels=False, levels=levels)
            rkey = (preview.shape[0], preview.shape[1], full_h, full_w)
            if self._single_rect_key != rkey:
                self.single_img.setRect(0, 0, full_w, full_h)
                self._single_rect_key = rkey
