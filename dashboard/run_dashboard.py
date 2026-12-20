#!/usr/bin/env python3
"""Entry point for the MS-LSCI Multimodal Biomedical Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication

from dashboard.core.runtime_guard import install_runtime_guards
from dashboard.core.sources.thorlabs_camera import register_thorlabs_sdk
from dashboard.ui.main_window import MainWindow
from dashboard.ui.theme import LAB_GRAY_STYLESHEET, configure_pyqtgraph


def main() -> int:
    # Install crash shield, rotating diagnostic log, and 1 ms Windows timer resolution
    install_runtime_guards()

    # Register Camera_SDK + DLL folder early so Thorlabs SDK works out of the box
    register_thorlabs_sdk()

    app = QApplication(sys.argv)
    app.setApplicationName("MS-LSCI Dashboard")
    app.setStyleSheet(LAB_GRAY_STYLESHEET)
    configure_pyqtgraph()

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
