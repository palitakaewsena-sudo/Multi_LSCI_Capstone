"""Compact clinical instrument KPI telemetry readout card."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from dashboard.ui.theme import COLORS


class KpiCard(QFrame):
    """Displays a calibrated biomedical telemetry readout (HR, SpO2, SNR, SQI)."""

    def __init__(
        self,
        title: str,
        initial_value: str = "--",
        unit: str = "",
        accent_color: str = COLORS["accent_cyan"],
        parent=None,
    ):
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(
            f"""
            KpiCard {{
                background-color: {COLORS['bg_panel']};
                border: 1px solid {COLORS['border']};
                border-top: 2px solid {accent_color};
                border-radius: 5px;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)

        self._title_lbl = QLabel(title.upper())
        self._title_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-size: 11px; font-weight: 700; letter-spacing: 0.4px;"
        )

        self._value_lbl = QLabel(initial_value)
        self._value_lbl.setStyleSheet(
            f"background: transparent; color: {accent_color}; font-family: 'Bahnschrift', 'Arial', 'Segoe UI', sans-serif; font-size: 21px; font-weight: 700;"
        )
        self._value_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self._unit_lbl = QLabel(unit, self)
        self._unit_lbl.setStyleSheet(
            f"background: transparent; color: {COLORS['text_muted']}; font-size: 11px;"
        )
        self._unit_lbl.setVisible(bool(unit))

        layout.addWidget(self._title_lbl)
        layout.addWidget(self._value_lbl)
        layout.addWidget(self._unit_lbl)

    def set_value(self, text: str, unit: str | None = None) -> None:
        self._value_lbl.setText(text)
        if unit is not None:
            self._unit_lbl.setText(unit)
            self._unit_lbl.setVisible(bool(unit))
