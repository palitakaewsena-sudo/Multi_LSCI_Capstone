"""Abstract Qt frame source interface shared by Replay and Live Hardware backends."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from dashboard.core.models import CameraSettings, FramePacket

_RETIRED_LOCK = threading.Lock()
_RETIRED_WORKERS: list[tuple[QThread, Optional[QObject]]] = []


def retire_worker_thread(
    worker: Optional[QThread],
    wait_ms: int = 250,
    owner: Optional[QObject] = None,
) -> bool:
    """Wait briefly for a QThread to stop; if still hung in I/O, detach safely without blocking UI.

    Returns True if the worker exited cleanly within wait_ms, False if retired to background.
    """
    if worker is None:
        return True
    try:
        if not worker.isRunning():
            return True
        if worker.wait(max(10, int(wait_ms))):
            return True
        if not worker.isRunning():
            return True
    except RuntimeError:
        return True

    # Detach from parent QObject so deleting the FrameSource never destroys a live QThread
    try:
        worker.setParent(None)
    except RuntimeError:
        return True
    if owner is not None:
        try:
            owner.setParent(None)
        except RuntimeError:
            pass

    entry = (worker, owner)
    with _RETIRED_LOCK:
        _RETIRED_WORKERS.append(entry)

    def _cleanup() -> None:
        with _RETIRED_LOCK:
            if entry in _RETIRED_WORKERS:
                _RETIRED_WORKERS.remove(entry)
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
        if owner is not None:
            try:
                owner.deleteLater()
            except RuntimeError:
                pass

    try:
        worker.finished.connect(_cleanup)
        if not worker.isRunning():
            _cleanup()
    except RuntimeError:
        _cleanup()
    return False


def active_retired_worker_count() -> int:
    with _RETIRED_LOCK:
        alive = 0
        for w, _ in list(_RETIRED_WORKERS):
            try:
                if w.isRunning():
                    alive += 1
            except RuntimeError:
                pass
        return alive


class FrameSource(QObject):
    """Base interface for emitting synchronized FramePacket objects."""

    frame_ready = Signal(object)  # FramePacket (backward-compatible Qt signal)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    playback_progress = Signal(int, int)  # (current_idx, total_frames)
    dark_frame_captured = Signal(int, object)  # (channel_id, std_map ndarray)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frame_sink: Optional[Callable[[FramePacket], None]] = None
        self._sink_lock = threading.Lock()
        self._has_retired_worker: bool = False

    @property
    def has_retired_worker(self) -> bool:
        return self._has_retired_worker

    def set_frame_sink(self, callback: Optional[Callable[[FramePacket], None]]) -> None:
        """Register a thread-safe direct callback invoked on the acquisition thread.

        Using a direct sink avoids flooding the Qt main-thread event queue at 120–240 Hz.
        When set to None, frames fall back to emitting the `frame_ready` Qt signal.
        """
        with self._sink_lock:
            self._frame_sink = callback

    def _dispatch_frame(self, pkt: FramePacket) -> None:
        """Deliver frame packet directly to registered sink, or emit Qt signal if unset."""
        with self._sink_lock:
            sink = self._frame_sink
        if sink is not None:
            sink(pkt)
        else:
            self.frame_ready.emit(pkt)

    def start_stream(self) -> None:
        raise NotImplementedError

    def stop_stream(self) -> None:
        raise NotImplementedError

    def apply_camera_settings(self, settings: CameraSettings) -> None:
        raise NotImplementedError

    def capture_dark_frames(self, num_frames: int = 30) -> None:
        raise NotImplementedError

    def is_running(self) -> bool:
        return False
