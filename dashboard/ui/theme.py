"""Laboratory & Clinical Instrument Neutral-Gray Theme (ISA-101 / IEC 62366-1).

Design rules:
- Default mode is calibrated Neutral Lab Gray (#E4E8EE canvas, #F2F4F7 panels, #F9FAFB plot bed)
  for zero eye glare under bright lab lighting and maximum waveform/optical contrast.
- Crisp vector SVG icon buttons (role="icon_btn", role="seg_btn") eliminate verbose text clutter.
- Clean Thai/Latin typography ("Leelawadee UI", "Segoe UI") — never Consolas on Thai labels.
"""

from __future__ import annotations

from pathlib import Path

import pyqtgraph as pg

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _asset_url(filename: str) -> str:
    return (_ASSETS_DIR / filename).as_posix()

THEMES: dict[str, dict[str, str]] = {
    "isa101_light": {
        "mode_id": "isa101_light",
        "mode_label": "Neutral Lab Gray",
        "bg_dark": "#E4E8EE",          # Calibrated cool neutral lab gray workspace
        "bg_panel": "#F2F4F7",         # Clean elevated sidebar / header
        "bg_card": "#E7ECF2",          # Subtle interactive button / pill surface
        "bg_hover": "#DCE3EC",         # Tactile hover state
        "bg_input": "#F9FAFB",         # Soft off-white waveform bed & inputs
        "border": "#C7D0DB",           # Crisp subtle hairline separator
        "border_hi": "#93A1B2",
        "text_primary": "#1B2430",     # Deep slate charcoal
        "text_muted": "#566475",       # Calm muted steel gray
        "icon_default": "#3B4859",     # Clean instrument icon gray
        "normal_ok": "#485666",
        # IEC 60601-1-8 / Clinical instrument semantic colors
        "action_start": "#0B63CE",     # Clinical Instrument Blue (Primary)
        "action_start_hover": "#0954B0",
        "action_start_border": "#084896",
        "alarm_low": "#0369A1",
        "alarm_low_bg": "#E0F2FE",
        "alarm_med": "#B45309",
        "alarm_med_bg": "#FEF3C7",
        "alarm_high": "#C81E1E",
        "alarm_high_bg": "#FEE2E2",
        "ok_green_bg": "#DCFCE7",
        # Vital & 4-Laser trace colors (high contrast on #F9FAFB lab plot bed)
        "accent_cyan": "#0284C7",
        "accent_green": "#15803D",
        "accent_red": "#C81E1E",
        "accent_orange": "#C2410C",
        "accent_amber": "#B45309",
        "accent_blue": "#0B63CE",
        "accent_purple": "#7E22CE",
        "disabled_btn": "#D7DEE7",
        "cppg_red": "#D12635",         # Arterial Pleth Red
        "laser_786": "#0284C7",        # CH0 786 nm — Lab Blue
        "laser_520": "#15803D",        # CH1 520 nm — Emerald Green
        "laser_787": "#7E22CE",        # CH2 787 nm — Violet
        "laser_1064": "#C2410C",       # CH3 1064 nm — Deep Amber/Rust
        "cam_bed": "#161B22",          # Neutral dark optical bed for accurate speckle contrast
    },
    "he75_dark": {
        "mode_id": "he75_dark",
        "mode_label": "Clinical Dark",
        "bg_dark": "#12161B",
        "bg_panel": "#181D24",
        "bg_card": "#1F2630",
        "bg_hover": "#283240",
        "bg_input": "#0E1217",
        "border": "#262F3A",
        "border_hi": "#394656",
        "text_primary": "#E6EDF3",
        "text_muted": "#7D8A99",
        "icon_default": "#B0BCC9",
        "normal_ok": "#94A3B8",
        "action_start": "#0E86D4",
        "action_start_hover": "#1A96E6",
        "action_start_border": "#38BDF8",
        "alarm_low": "#38BDF8",
        "alarm_low_bg": "#112636",
        "alarm_med": "#F59E0B",
        "alarm_med_bg": "#33240D",
        "alarm_high": "#EF4444",
        "alarm_high_bg": "#381518",
        "ok_green_bg": "#132A1E",
        "accent_cyan": "#38BDF8",
        "accent_green": "#22C55E",
        "accent_red": "#FF5A5F",
        "accent_orange": "#F59E0B",
        "accent_amber": "#F59E0B",
        "accent_blue": "#0E86D4",
        "accent_purple": "#C084FC",
        "disabled_btn": "#222933",
        "cppg_red": "#FF5A5F",
        "laser_786": "#38BDF8",
        "laser_520": "#22C55E",
        "laser_787": "#C084FC",
        "laser_1064": "#F59E0B",
        "cam_bed": "#0A0D10",
    },
}

_CURRENT_MODE = "isa101_light"
COLORS: dict[str, str] = dict(THEMES[_CURRENT_MODE])


def get_theme_mode() -> str:
    return _CURRENT_MODE


def get_palette(mode: str | None = None) -> dict[str, str]:
    return THEMES.get(mode or _CURRENT_MODE, THEMES["isa101_light"])


def style_pyqtgraph_plot(plot_item: pg.PlotItem) -> None:
    """Explicitly re-theme PyQtGraph axes and legend text so plots stay crisp."""
    fg = COLORS["text_muted"]
    bd = COLORS["border"]
    for axis_name in ("left", "bottom", "right", "top"):
        ax = plot_item.getAxis(axis_name)
        if ax is not None:
            ax.setPen(pg.mkPen(bd, width=1))
            ax.setTextPen(pg.mkPen(fg))
    if plot_item.legend is not None:
        plot_item.legend.setLabelTextColor(COLORS["text_primary"])
    plot_item.getViewBox().setBorder(pg.mkPen(bd, width=1))


def build_stylesheet(palette: dict[str, str]) -> str:
    c = palette
    ico_down = _asset_url("chevron_down.svg")
    ico_up = _asset_url("chevron_up.svg")
    ico_chk = _asset_url("check_white.svg")
    return f"""
QMainWindow, QWidget, QDialog {{
    background-color: {c['bg_dark']};
    color: {c['text_primary']};
    font-family: "Leelawadee UI", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QFrame[role="top_header"] {{
    background-color: {c['bg_panel']};
    border-bottom: 1px solid {c['border']};
}}

QFrame[role="sidebar"] {{
    background-color: {c['bg_panel']};
    border-right: 1px solid {c['border']};
}}

QFrame[role="divider"] {{
    background-color: {c['border']};
    max-height: 1px;
    min-height: 1px;
}}

QFrame[role="seg_group"] {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 6px;
}}

QFrame[role="toolbar_card"] {{
    background-color: {c['bg_panel']};
    border: 1px solid {c['border']};
    border-radius: 8px;
}}

QFrame[role="toolbar_card"] QLabel {{
    background: transparent;
}}

QPushButton {{
    background-color: {c['bg_input']};
    color: {c['text_primary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 5px 12px;
    min-height: 20px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['border_hi']};
}}

QPushButton:pressed {{
    background-color: {c['bg_card']};
    border-color: {c['action_start']};
}}

QPushButton:disabled {{
    color: {c['text_muted']};
    background-color: {c['disabled_btn']};
    border-color: {c['border']};
}}

QPushButton[role="tool_pill"] {{
    background-color: {c['bg_input']};
    color: {c['text_primary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 5px 5px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton[role="tool_pill"]:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['border_hi']};
}}

QPushButton[role="tool_pill"]:pressed {{
    background-color: {c['bg_card']};
}}

QPushButton[role="nav_tab"] {{
    background-color: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 8px 12px;
    color: {c['text_muted']};
    font-weight: 600;
}}

QPushButton[role="nav_tab"]:hover {{
    color: {c['text_primary']};
    background-color: transparent;
}}

QPushButton[role="nav_tab"][active="true"] {{
    color: {c['action_start']};
    border-bottom: 2px solid {c['action_start']};
}}

QPushButton[role="ghost"] {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {c['text_muted']};
    padding: 4px 8px;
    border-radius: 5px;
}}

QPushButton[role="ghost"]:hover {{
    color: {c['text_primary']};
    background-color: {c['bg_hover']};
    border-color: {c['border']};
}}

QPushButton[role="icon_btn"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px;
}}

QPushButton[role="icon_btn"]:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['border']};
}}

QPushButton[role="icon_btn"]:checked {{
    background-color: {c['alarm_low_bg']};
    border-color: {c['action_start']};
}}

QPushButton[role="seg_btn"] {{
    background-color: transparent;
    border: none;
    border-radius: 5px;
    padding: 4px 8px;
    color: {c['text_muted']};
}}

QPushButton[role="seg_btn"]:hover {{
    background-color: {c['bg_hover']};
}}

QPushButton[role="seg_btn"]:checked {{
    background-color: {c['bg_input']};
    border: 1px solid {c['border_hi']};
    color: {c['action_start']};
}}

QPushButton[accent="primary"] {{
    background-color: {c['action_start']};
    border: 1px solid {c['action_start']};
    color: #FFFFFF;
}}

QPushButton[accent="primary"]:hover {{
    background-color: {c['action_start_hover']};
}}

QPushButton[accent="start_ready"] {{
    background-color: {c['action_start']};
    border: none;
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    padding: 10px 14px;
    border-radius: 7px;
}}

QPushButton[accent="start_ready"]:hover {{
    background-color: {c['action_start_hover']};
}}

QPushButton[accent="recording"] {{
    background-color: {c['alarm_med']};
    border: none;
    color: #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    padding: 10px 14px;
    border-radius: 7px;
}}

QPushButton[accent="danger"] {{
    background-color: {c['bg_input']};
    border: 1px solid {c['alarm_high']};
    color: {c['alarm_high']};
    font-weight: 700;
}}

QPushButton[accent="danger"]:hover {{
    background-color: {c['alarm_high']};
    color: #FFFFFF;
}}

QPushButton[accent="success"] {{
    background-color: {c['bg_input']};
    border: 1px solid {c['border_hi']};
    color: {c['text_primary']};
}}

QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {c['bg_input']};
    color: {c['text_primary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 4px 9px;
    min-height: 22px;
}}

QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
    border-color: {c['border_hi']};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 22px;
    border: none;
    background: transparent;
}}

QComboBox::down-arrow {{
    image: url("{ico_down}");
    width: 12px;
    height: 12px;
}}

QSpinBox, QDoubleSpinBox {{
    padding-right: 18px;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 17px;
    border: none;
    background: transparent;
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{ico_up}");
    width: 9px;
    height: 9px;
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{ico_down}");
    width: 9px;
    height: 9px;
}}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {c['bg_hover']};
}}

QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {c['action_start']};
}}

QComboBox QAbstractItemView {{
    background-color: {c['bg_input']};
    color: {c['text_primary']};
    border: 1px solid {c['border_hi']};
    selection-background-color: {c['action_start']};
    selection-color: #FFFFFF;
}}

QCheckBox {{
    spacing: 7px;
    background: transparent;
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {c['border_hi']};
    background-color: {c['bg_input']};
}}

QCheckBox::indicator:hover {{
    border-color: {c['action_start']};
}}

QCheckBox::indicator:checked {{
    background-color: {c['action_start']};
    border-color: {c['action_start']};
    image: url("{ico_chk}");
}}

QProgressBar {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 5px;
    max-height: 10px;
    min-height: 10px;
}}

QProgressBar::chunk {{
    background-color: {c['action_start']};
    border-radius: 4px;
}}

QSplitter::handle {{
    background-color: {c['border']};
}}

QStatusBar {{
    background-color: {c['bg_panel']};
    border-top: 1px solid {c['border']};
    color: {c['text_muted']};
    font-size: 12px;
}}

QMenu {{
    background-color: {c['bg_input']};
    color: {c['text_primary']};
    border: 1px solid {c['border_hi']};
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 16px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background-color: {c['action_start']};
    color: #FFFFFF;
}}

QToolTip {{
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #334155;
    padding: 4px 8px;
    border-radius: 4px;
    font-size: 12px;
}}
"""


def set_theme_mode(mode: str, app=None) -> dict[str, str]:
    global _CURRENT_MODE
    if mode not in THEMES:
        mode = "isa101_light"
    _CURRENT_MODE = mode
    COLORS.clear()
    COLORS.update(THEMES[mode])
    configure_pyqtgraph()
    if app is not None:
        app.setStyleSheet(build_stylesheet(COLORS))
    return COLORS


def configure_pyqtgraph() -> None:
    pg.setConfigOptions(
        antialias=False,
        background=COLORS["bg_input"],
        foreground=COLORS["text_muted"],
        imageAxisOrder="row-major",
    )


LAB_GRAY_STYLESHEET = build_stylesheet(THEMES["isa101_light"])
MEDICAL_STYLESHEET = LAB_GRAY_STYLESHEET
PEACH_STYLESHEET = LAB_GRAY_STYLESHEET
DARK_STYLESHEET = LAB_GRAY_STYLESHEET
