"""IEC 60601-1-8 / ISA-18.2 Diagnostic Event & Alarm Audit Log Dialog."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from dashboard.core.alarms import PRIORITY_GLYPH, PRIORITY_TAG, AlarmManager
from dashboard.ui.icons import icon_size, svg_icon
from dashboard.ui.theme import COLORS


class AlarmLogDialog(QDialog):
    """Audit Log viewer with ACK All and Export Log (.txt) file picker."""

    def __init__(self, alarm_mgr: AlarmManager, parent=None):
        super().__init__(parent)
        self.alarm_mgr = alarm_mgr
        self.setWindowTitle("ประวัติการแจ้งเตือน (Event & Alarm Log)")
        self.resize(640, 400)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        self._hdr = QLabel()
        self._hdr.setStyleSheet("background: transparent; font-weight: 700;")
        lay.addWidget(self._hdr)

        self._txt = QPlainTextEdit()
        self._txt.setReadOnly(True)
        self._txt.setStyleSheet(
            f"background-color: {COLORS['bg_input']}; color: {COLORS['text_primary']}; "
            f"border: 1px solid {COLORS['border']}; border-radius: 6px; "
            f"font-family: 'Bahnschrift', 'Consolas', monospace; font-size: 12px; padding: 6px;"
        )
        lay.addWidget(self._txt, 1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._ack_btn = QPushButton("รับทราบทั้งหมด (ACK)")
        self._ack_btn.setIcon(svg_icon("check_circle", COLORS["icon_default"], 14))
        self._ack_btn.setIconSize(icon_size(14))
        self._ack_btn.clicked.connect(self._on_ack_all)
        btn_row.addWidget(self._ack_btn)

        export_btn = QPushButton("ส่งออก Log (.txt)...")
        export_btn.setIcon(svg_icon("download", COLORS["icon_default"], 14))
        export_btn.setIconSize(icon_size(14))
        export_btn.clicked.connect(self._on_export_log)
        btn_row.addWidget(export_btn)

        btn_row.addStretch(1)

        close_btn = QPushButton("ปิด")
        close_btn.setProperty("accent", "primary")
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        self._refresh()

    def _refresh(self) -> None:
        active = self.alarm_mgr.active_alarms()
        events = self.alarm_mgr.event_log()
        self._hdr.setText(f"แจ้งเตือนที่ค้างอยู่: {len(active)} รายการ   ·   ประวัติทั้งหมด: {len(events)} รายการ")
        self._ack_btn.setEnabled(any(not a.acknowledged for a in active))

        lines: list[str] = []
        if active:
            lines.append("=== แจ้งเตือนที่กำลังทำงาน (ACTIVE ALARMS) ===")
            for a in active:
                ack = "ACK" if a.acknowledged else "UNACK"
                lines.append(
                    f"[{a.timestamp}] [{PRIORITY_GLYPH[a.priority]} {PRIORITY_TAG[a.priority]}] ({ack}) {a.code}: {a.message}"
                )
            lines.append("")
        lines.append("=== ประวัติเหตุการณ์ (EVENT HISTORY) ===")
        lines.extend(reversed(events))
        self._txt.setPlainText("\n".join(lines) if lines else "(ยังไม่มีบันทึกเหตุการณ์)")

    def _on_ack_all(self) -> None:
        self.alarm_mgr.acknowledge_all()
        self._refresh()

    def _on_export_log(self) -> None:
        default_name = f"ms_lsci_event_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "บันทึกไฟล์ประวัติการแจ้งเตือน (Event Log)",
            default_name,
            "Text File (*.txt)",
        )
        if not path_str:
            return
        try:
            Path(path_str).write_text(self._txt.toPlainText(), encoding="utf-8")
            QMessageBox.information(self, "ส่งออกสำเร็จ", f"บันทึก Event Log ไว้ที่:\n{path_str}")
        except Exception as exc:
            QMessageBox.warning(self, "ส่งออกไม่สำเร็จ", str(exc))
