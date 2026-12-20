"""Runtime stability guards: Windows 1 ms timer precision, crash shield, rotating log, GC pacing & UI tick profiler."""

from __future__ import annotations

import atexit
import ctypes
import faulthandler
import gc
import logging
import sys
import threading
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import numpy as np

_GUARDS_INSTALLED = False
_TIMER_PERIOD_ACTIVE = False
_FAULT_FILE_HANDLE = None

LOGGER = logging.getLogger("ms_lsci.dashboard")


def _enable_windows_high_res_timer() -> bool:
    """Request 1 ms OS timer resolution on Windows so short sleeps (1-2 ms) don't quantize to 15.6 ms."""
    global _TIMER_PERIOD_ACTIVE
    if sys.platform != "win32" or _TIMER_PERIOD_ACTIVE:
        return _TIMER_PERIOD_ACTIVE
    try:
        winmm = ctypes.WinDLL("winmm")
        if winmm.timeBeginPeriod(1) == 0:
            _TIMER_PERIOD_ACTIVE = True

            def _restore_timer() -> None:
                global _TIMER_PERIOD_ACTIVE
                if _TIMER_PERIOD_ACTIVE:
                    try:
                        winmm.timeEndPeriod(1)
                    except Exception:
                        pass
                    _TIMER_PERIOD_ACTIVE = False

            atexit.register(_restore_timer)
            return True
    except Exception:
        pass
    return False


def install_runtime_guards(log_dir: Optional[Path] = None) -> Path:
    """Install rotating diagnostic log, faulthandler, uncaught exception hooks, Qt log handler, and 1 ms timer.

    Idempotent: safe to call multiple times. Returns the resolved log directory.
    """
    global _GUARDS_INSTALLED, _FAULT_FILE_HANDLE
    target_dir = Path(log_dir) if log_dir is not None else (Path(__file__).resolve().parents[1] / "logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    if _GUARDS_INSTALLED:
        return target_dir

    # 1. Rotating UTF-8 diagnostic log (2 MB x 3 backups)
    log_path = target_dir / "dashboard.log"
    LOGGER.setLevel(logging.INFO)
    if not LOGGER.handlers:
        handler = RotatingFileHandler(
            str(log_path),
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(threadName)s: %(message)s")
        )
        LOGGER.addHandler(handler)
        LOGGER.propagate = False

    # 2. Native segfault / fatal crash traceback file (survives pythonw.exe silent exit)
    try:
        crash_path = target_dir / "crash_traceback.log"
        _FAULT_FILE_HANDLE = crash_path.open("a", encoding="utf-8")
        faulthandler.enable(file=_FAULT_FILE_HANDLE, all_threads=True)

        def _close_fault_handle() -> None:
            global _FAULT_FILE_HANDLE
            if _FAULT_FILE_HANDLE is not None:
                try:
                    faulthandler.disable()
                    _FAULT_FILE_HANDLE.close()
                except Exception:
                    pass
                _FAULT_FILE_HANDLE = None

        atexit.register(_close_fault_handle)
    except Exception:
        pass

    # 3. Global Python & worker-thread uncaught exception shields
    def _sys_excepthook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        LOGGER.error("Uncaught main-thread exception", exc_info=(exc_type, exc_value, exc_tb))

    def _thread_excepthook(args) -> None:
        if issubclass(args.exc_type, SystemExit):
            return
        LOGGER.error(
            "Uncaught thread exception in %s",
            getattr(args.thread, "name", "unknown"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _sys_excepthook
    threading.excepthook = _thread_excepthook

    # 4. Qt message handler (captures Qt warnings/criticals under pythonw.exe)
    try:
        from PySide6.QtCore import QtMsgType, qInstallMessageHandler

        def _qt_msg_handler(mode, _context, message) -> None:
            if mode == QtMsgType.QtCriticalMsg or mode == QtMsgType.QtFatalMsg:
                LOGGER.error("Qt: %s", message)
            elif mode == QtMsgType.QtWarningMsg:
                LOGGER.warning("Qt: %s", message)

        qInstallMessageHandler(_qt_msg_handler)
    except Exception:
        pass

    # 5. Windows 1 ms multimedia timer resolution
    timer_ok = _enable_windows_high_res_timer()
    LOGGER.info("Runtime guards installed (win_1ms_timer=%s, log_dir=%s)", timer_ok, target_dir)
    _GUARDS_INSTALLED = True
    return target_dir


def shutdown_runtime_guards() -> None:
    """Release log & faulthandler file handles cleanly (useful for clean shutdown & tests)."""
    global _GUARDS_INSTALLED, _FAULT_FILE_HANDLE
    if _FAULT_FILE_HANDLE is not None:
        try:
            faulthandler.disable()
            _FAULT_FILE_HANDLE.close()
        except Exception:
            pass
        _FAULT_FILE_HANDLE = None
    for h in list(LOGGER.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
        LOGGER.removeHandler(h)
    _GUARDS_INSTALLED = False


class RecordingGcGuard:
    """Pause Python cyclic GC during high-speed recording to eliminate stop-the-world GIL spikes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paused_by_us = False
        self._was_enabled = True

    def pause_for_recording(self) -> None:
        with self._lock:
            if self._paused_by_us:
                return
            self._was_enabled = gc.isenabled()
            if self._was_enabled:
                gc.collect(0)
                gc.disable()
            self._paused_by_us = True

    def resume_after_recording(self, run_collect: bool = True) -> None:
        with self._lock:
            if not self._paused_by_us:
                return
            self._paused_by_us = False
            if self._was_enabled:
                gc.enable()
                if run_collect:
                    gc.collect()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused_by_us


class UiTickProfiler:
    """Tracks rolling UI tick durations (ms) to quantify smoothness and detect jank."""

    def __init__(self, maxlen: int = 240, jank_threshold_ms: float = 33.0) -> None:
        self._samples_ms: deque[float] = deque(maxlen=max(16, int(maxlen)))
        self._jank_threshold_ms = float(jank_threshold_ms)
        self.jank_count: int = 0
        self.total_ticks: int = 0

    def record(self, duration_ms: float) -> None:
        val = max(0.0, float(duration_ms))
        self._samples_ms.append(val)
        self.total_ticks += 1
        if val > self._jank_threshold_ms:
            self.jank_count += 1

    def stats(self) -> dict[str, float]:
        if not self._samples_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "jank_count": 0.0, "ticks": 0.0}
        arr = np.fromiter(self._samples_ms, dtype=np.float64, count=len(self._samples_ms))
        return {
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "max_ms": float(np.max(arr)),
            "jank_count": float(self.jank_count),
            "ticks": float(self.total_ticks),
        }
