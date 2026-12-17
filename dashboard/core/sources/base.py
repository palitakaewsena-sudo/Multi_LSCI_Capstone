"""Abstract Qt frame source interface shared by Replay and Live Hardware backends."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from dashboard.core.models import CameraSettings


class FrameSource(QObject):
    """Base interface for emitting synchronized FramePacket objects."""

    frame_ready = Signal(object)  # FramePacket
    status_changed = Signal(str)
    error_occurred = Signal(str)
    playback_progress = Signal(int, int)  # (current_idx, total_frames)
    dark_frame_captured = Signal(int, object)  # (channel_id, std_map ndarray)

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
