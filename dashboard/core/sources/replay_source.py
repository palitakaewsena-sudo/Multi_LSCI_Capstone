"""Replay / Simulator FrameSource for testing with real lab .mkv datasets."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from PySide6.QtCore import QThread

from dashboard.core.models import CameraSettings, ChannelConfig, FramePacket
from dashboard.core.sources.base import FrameSource, retire_worker_thread

CHANNEL_RE = re.compile(r"CH(\d+)_?(\d+)?nm", re.IGNORECASE)


def load_dark_std_map(npy_path: Path) -> Optional[np.ndarray]:
    """Load dark frame .npy supporting 3D image stack, 2D temporal std map, or 2D mean dark offset."""
    if not npy_path.is_file():
        return None
    try:
        arr = np.load(str(npy_path)).astype(np.float32)
        if arr.ndim == 3:
            return np.std(arr, axis=0).astype(np.float32)
        if arr.ndim == 2:
            # 2D mean dark offset frames (e.g. CS135MUN dark pedestal ~3.7 ADU) would wipe out
            # low-signal 1064 nm variance if squared directly; extract their spatial FPN residual instead.
            med = float(np.median(arr))
            if med > 1.5:
                return np.abs(arr - med).astype(np.float32)
            return arr
    except Exception:
        return None
    return None


def scan_dataset_videos(
    dataset_dir: Path,
    default_channels: list[ChannelConfig] | None = None,
) -> tuple[dict[int, tuple[int, Path]], dict[int, Path], Optional[Path]]:
    """Discover per-channel videos, dark frame .npy files, and pulse_data.csv."""
    videos: dict[int, tuple[int, Path]] = {}
    dark_maps: dict[int, Path] = {}
    pulse_csv: Optional[Path] = None

    if not dataset_dir.is_dir():
        return videos, dark_maps, pulse_csv

    wl_lookup = {c.channel_id: c.wavelength_nm for c in (default_channels or [])}

    for p in sorted(dataset_dir.iterdir()):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith((".mkv", ".avi", ".mp4")):
            m = CHANNEL_RE.search(p.name)
            if m:
                ch_id = int(m.group(1))
                wl = int(m.group(2)) if m.group(2) else wl_lookup.get(ch_id, 0)
                videos[ch_id] = (wl, p)
        elif low.startswith("dark_frame_ch") and low.endswith(".npy"):
            m = re.search(r"ch(\d+)", low)
            if m:
                dark_maps[int(m.group(1))] = p
        elif low == "pulse_data.csv":
            pulse_csv = p

    # Fallback: single unlabelled video (e.g. from ThorImageCAM or raw recording.mkv)
    if not videos:
        for ext in ("*.mkv", "*.avi", "*.mp4"):
            matches = sorted(dataset_dir.glob(ext))
            if matches:
                videos[0] = (wl_lookup.get(0, 786), matches[0])
                break

    return videos, dark_maps, pulse_csv


def _synthetic_cppg_sample(t: float, base_hr_bpm: float = 72.0) -> tuple[float, float, float]:
    """Generate a realistic, phase-continuous physiological cPPG waveform with dicrotic notch."""
    # Proper phase-integrated respiratory sinus arrhythmia (~0.25 Hz) so cadence stays steady at any t
    f_resp = 0.25
    hr_inst = base_hr_bpm + 2.0 * np.sin(2.0 * np.pi * f_resp * t)
    phase = (
        2.0 * np.pi * (base_hr_bpm / 60.0) * t
        - (2.0 / 60.0) / f_resp * np.cos(2.0 * np.pi * f_resp * t)
    )
    # Systolic peak + dicrotic notch harmonic blend
    wave = (
        1.00 * np.sin(phase)
        + 0.42 * np.sin(2.0 * phase - 0.65)
        + 0.14 * np.sin(3.0 * phase - 1.2)
    )
    ir_val = float(np.clip(128.0 - 38.0 * wave, 10.0, 245.0))
    spo2 = float(98.0 + 0.4 * np.sin(2.0 * np.pi * 0.08 * t))
    return ir_val, float(hr_inst), spo2


class _ReplayWorker(QThread):
    def __init__(self, parent: "ReplaySource"):
        super().__init__(parent)
        self._owner = parent

    def run(self) -> None:
        self._owner._run_loop()


class ReplaySource(FrameSource):
    """Plays recorded multispectral video folders as a synchronized FramePacket stream."""

    def __init__(
        self,
        dataset_dir: str | Path,
        channels: list[ChannelConfig] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._dataset_dir = Path(dataset_dir)
        self._default_channels = channels or []
        self._worker: Optional[_ReplayWorker] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._lock = threading.Lock()

        self._speed: float = 1.0
        self._loop: bool = True
        self._seek_target: Optional[int] = None
        self._synthetic_hr_bpm: float = 72.0

        self.videos: dict[int, tuple[int, Path]] = {}
        self.dark_paths: dict[int, Path] = {}
        self.dark_maps: dict[int, np.ndarray] = {}
        self.pulse_csv_path: Optional[Path] = None
        self._pulse_df: Optional[pd.DataFrame] = None
        self._total_frames_per_ch: int = 0
        self._native_fps: float = 30.0

        self.set_dataset_dir(self._dataset_dir)

    @property
    def dataset_dir(self) -> Path:
        return self._dataset_dir

    @property
    def loaded_channels(self) -> list[tuple[int, int]]:
        return [(ch, info[0]) for ch, info in sorted(self.videos.items())]

    def set_dataset_dir(self, path: str | Path) -> None:
        was_running = self.is_running()
        if was_running:
            self.stop_stream()

        self._dataset_dir = Path(path)
        self.videos, self.dark_paths, self.pulse_csv_path = scan_dataset_videos(
            self._dataset_dir, self._default_channels
        )
        self.dark_maps.clear()
        for ch_id, dp in self.dark_paths.items():
            dmap = load_dark_std_map(dp)
            if dmap is not None:
                self.dark_maps[ch_id] = dmap

        self._pulse_df = None
        if self.pulse_csv_path and self.pulse_csv_path.is_file():
            try:
                self._pulse_df = pd.read_csv(self.pulse_csv_path)
            except Exception:
                self._pulse_df = None

        self._probe_video_metadata()

        if was_running and self.videos:
            self.start_stream()

    def _probe_video_metadata(self) -> None:
        self._total_frames_per_ch = 0
        self._native_fps = 30.0
        if not self.videos:
            return
        first_path = next(iter(self.videos.values()))[1]
        cap = cv2.VideoCapture(str(first_path))
        if cap.isOpened():
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            self._total_frames_per_ch = max(fc, 1)
            if fps > 1.0 and not np.isnan(fps):
                self._native_fps = fps
            cap.release()

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self._speed = float(np.clip(speed, 0.1, 4.0))

    def set_loop(self, enabled: bool) -> None:
        with self._lock:
            self._loop = bool(enabled)

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
            self.status_changed.emit("Replay Paused")
        else:
            self._pause_event.clear()
            self.status_changed.emit(f"Replaying: {self._dataset_dir.name}")

    def seek(self, frame_idx: int) -> None:
        with self._lock:
            self._seek_target = max(0, int(frame_idx))

    def is_running(self) -> bool:
        try:
            return self._worker is not None and self._worker.isRunning()
        except RuntimeError:
            return False

    def start_stream(self) -> None:
        if self.is_running():
            return
        if not self.videos:
            self.error_occurred.emit(
                f"No video files (.mkv/.avi/.mp4) found in: {self._dataset_dir}"
            )
            return

        self._stop_event.clear()
        self._pause_event.clear()
        self._has_retired_worker = False
        self._worker = _ReplayWorker(self)
        self._worker.start()

    def stop_stream(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        worker = self._worker
        self._worker = None
        if worker is not None:
            stopped_cleanly = retire_worker_thread(worker, wait_ms=300, owner=self)
            if not stopped_cleanly:
                self._has_retired_worker = True
        try:
            self.status_changed.emit("Stopped")
        except RuntimeError:
            pass

    def apply_camera_settings(self, settings: CameraSettings) -> None:
        # In Replay Mode settings are persisted to config.yaml and ready for live hardware
        self.status_changed.emit(
            f"Replay Mode (config updated: Exp={settings.exposure_time_us} µs, Gain={settings.gain})"
        )

    def capture_dark_frames(self, num_frames: int = 30) -> None:
        if self.dark_maps:
            for ch_id, dmap in self.dark_maps.items():
                self.dark_frame_captured.emit(ch_id, dmap)
            self.status_changed.emit(
                f"Loaded {len(self.dark_maps)} Dark Frame FPN map(s) from dataset"
            )
        else:
            self.status_changed.emit("No dark_frame_CH*.npy found in current replay folder")

    @staticmethod
    def _safe_float(val: object, default: float) -> float:
        try:
            f = float(val)
            return f if np.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    def _get_pulse_sample(self, global_idx: int, elapsed_s: float) -> tuple[float, float, float]:
        if self._pulse_df is not None and len(self._pulse_df) > 0:
            row_idx = global_idx % len(self._pulse_df)
            row = self._pulse_df.iloc[row_idx]
            ir = self._safe_float(row.get("IR", row.get("ir", 128.0)), 128.0)
            hr = self._safe_float(row.get("HR", row.get("hr", self._synthetic_hr_bpm)), self._synthetic_hr_bpm)
            spo2 = self._safe_float(row.get("SpO2", row.get("spo2", 98.0)), 98.0)
            return ir, hr, spo2
        return _synthetic_cppg_sample(elapsed_s, self._synthetic_hr_bpm)

    def _run_loop(self) -> None:
        caps: dict[int, tuple[int, cv2.VideoCapture]] = {}
        try:
            for ch_id, (wl, path) in sorted(self.videos.items()):
                cap = cv2.VideoCapture(str(path))
                if cap.isOpened():
                    caps[ch_id] = (wl, cap)

            if not caps:
                self.error_occurred.emit("Failed to open any video streams in replay folder.")
                return

            # Emit preloaded dark frames right away so FPN correction can use them
            for ch_id, dmap in self.dark_maps.items():
                self.dark_frame_captured.emit(ch_id, dmap)

            ch_ids = sorted(caps.keys())
            n_ch = len(ch_ids)
            cycle_idx = 0
            global_frame_id = 0
            start_wall = time.perf_counter()

            self.status_changed.emit(
                f"Replaying {self._dataset_dir.name} ({n_ch} ch @ {self._native_fps:.0f} fps/ch)"
            )

            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.03)
                    continue

                with self._lock:
                    speed = self._speed
                    loop = self._loop
                    seek_to = self._seek_target
                    self._seek_target = None

                if seek_to is not None:
                    for _, cap in caps.values():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                    cycle_idx = seek_to

                cycle_t0 = time.perf_counter()
                any_eof = False

                for ch_id in ch_ids:
                    if self._stop_event.is_set():
                        break
                    wl, cap = caps[ch_id]
                    ret, frame = cap.read()
                    if not ret:
                        any_eof = True
                        break

                    if frame.ndim == 3:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    else:
                        gray = frame

                    now = time.perf_counter()
                    elapsed_sim = cycle_idx / max(self._native_fps, 1.0)
                    ir, hr, spo2 = self._get_pulse_sample(global_frame_id, elapsed_sim)

                    pkt = FramePacket(
                        frame_id=global_frame_id,
                        timestamp=now - start_wall,
                        channel_id=ch_id,
                        wavelength_nm=wl,
                        image=gray,
                        ir=ir,
                        hr=hr,
                        spo2=spo2,
                        source_name=f"replay:{self._dataset_dir.name}",
                    )
                    self._dispatch_frame(pkt)
                    global_frame_id += 1

                if any_eof:
                    if cycle_idx == 0:
                        self.error_occurred.emit("Replay video stream returned 0 readable frames.")
                        break
                    if loop:
                        for _, cap in caps.values():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        cycle_idx = 0
                        continue
                    else:
                        self.status_changed.emit("Replay Finished")
                        break

                cycle_idx += 1
                self.playback_progress.emit(cycle_idx, max(self._total_frames_per_ch, cycle_idx))

                target_cycle_dt = 1.0 / max(self._native_fps * speed, 1.0)
                elapsed_cycle = time.perf_counter() - cycle_t0
                sleep_s = target_cycle_dt - elapsed_cycle
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            for _, cap in caps.values():
                cap.release()
