"""Shared data models for the MS-LSCI Desktop Dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class ChannelConfig:
    channel_id: int
    wavelength_nm: int
    enabled: bool = True

    @property
    def label(self) -> str:
        return f"CH{self.channel_id} ({self.wavelength_nm} nm)"

    @property
    def file_tag(self) -> str:
        return f"CH{self.channel_id}_{self.wavelength_nm}nm"


@dataclass
class CameraSettings:
    expected_model: str = "CS135MUN"
    serial_number: Optional[str] = None
    exposure_time_us: int = 6000
    gain: int = 0
    bin_x: int = 1
    bin_y: int = 1
    roi_x: int = 0
    roi_y: int = 0
    roi_w: int = 520
    roi_h: int = 680
    trigger_mode: str = "Hardware (Arduino 120 Hz)"  # or "Software (Free Run)"
    frame_buffer_size: int = 2048
    image_poll_timeout_ms: int = 10


@dataclass
class ArduinoSettings:
    port: Optional[str] = None
    baud_rate: int = 115200
    trigger_rate_hz: int = 120
    handshake_timeout_s: float = 5.0
    reset_wait_s: float = 2.0


@dataclass
class AcquisitionSettings:
    duration_s: int = 30
    target_fps: int = 120
    output_dir: str = "data/input"
    video_codec: str = "FFV1"
    video_filename: str = "recording.mkv"
    metadata_filename: str = "metadata.csv"
    pulse_filename: str = "pulse_data.csv"


@dataclass
class AppConfig:
    camera: CameraSettings = field(default_factory=CameraSettings)
    arduino: ArduinoSettings = field(default_factory=ArduinoSettings)
    acquisition: AcquisitionSettings = field(default_factory=AcquisitionSettings)
    channels: list[ChannelConfig] = field(
        default_factory=lambda: [
            ChannelConfig(0, 786),
            ChannelConfig(1, 520),
            ChannelConfig(2, 787),
            ChannelConfig(3, 1064),
        ]
    )
    differencing_pairs: list[tuple[int, int]] = field(
        default_factory=lambda: [(520, 787), (520, 1064), (787, 1064)]
    )
    colormap: str = "inferno"
    vmin_percentile: float = 2.0
    vmax_percentile: float = 98.0
    default_dataset_dir: str = ""

    def wavelength_for_channel(self, channel_id: int) -> int:
        for ch in self.channels:
            if ch.channel_id == channel_id:
                return ch.wavelength_nm
        return 0


@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    channel_id: int
    wavelength_nm: int
    image: np.ndarray  # 2D grayscale (uint8 or uint16)
    ir: float = 0.0
    hr: float = 0.0
    spo2: float = 0.0
    source_name: str = "replay"


@dataclass
class PatientInfo:
    full_name: str = ""
    subject_id: str = ""
    age: int = 0
    weight_kg: float = 0.0
    height_cm: float = 0.0
    measurement_site: str = "ปลายนิ้ว (Fingertip)"
    protocol_condition: str = "Baseline (พักปกติ)"
    anonymize_folder: bool = True
    notes: str = "ปกติ"

    @property
    def is_valid(self) -> bool:
        return bool(self.subject_id.strip() or self.full_name.strip())

    @property
    def display_title(self) -> str:
        sid = self.subject_id.strip()
        name = self.full_name.strip()
        if sid and name:
            return f"{sid} · {name}"
        return sid or name

    @property
    def folder_token(self) -> str:
        sid = self.subject_id.strip()
        name = self.full_name.strip()
        if self.anonymize_folder and sid:
            return sid
        return name or sid

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "full_name": self.full_name,
            "age": self.age,
            "weight_kg": self.weight_kg,
            "height_cm": self.height_cm,
            "measurement_site": self.measurement_site,
            "protocol_condition": self.protocol_condition,
            "anonymize_folder": self.anonymize_folder,
            "notes": self.notes,
        }


@dataclass
class RealtimeMetrics:
    timestamp: float
    frame_id: int
    channel_id: int
    wavelength_nm: int
    mean_intensity: float
    spatial_k: float
    bfi: float
    ippg_val: float
    spg_val: float
    cppg_ir: float
    hr_bpm: float
    spo2: float
    live_fps: float
    dropped_frames: int = 0
    is_hand_stable: bool = False
    stability_text: str = "กำลังรอสัญญาณ..."
    motion_score: float = 0.0
    clip_pct: float = 0.0
    max_intensity: float = 0.0
    is_exposure_ok: bool = True
    bfi_roi_map: Optional[np.ndarray] = None


@dataclass
class LsciChannelResult:
    channel_id: int
    wavelength_nm: int
    label: str
    frame_count: int
    fpn_corrected: bool
    mean_map: np.ndarray
    k_map: np.ndarray
    bfi_map: np.ndarray


@dataclass
class LsciBatchResult:
    dataset_dir: Path
    channels: dict[int, LsciChannelResult]
    diff_maps: dict[str, np.ndarray]  # Normalized BFI diff: "787nm - 520nm" -> 2D array
    diff_maps_k: dict[str, np.ndarray] = field(default_factory=dict)  # Team raw K diff (K_deep - K_shallow)


def max_safe_exposure_us(target_fps: int) -> tuple[int, int]:
    """Return (frame_period_us, recommended_max_exposure_us) for a target frame rate.

    Leaves ~16% readout/trigger margin so camera exposure never stalls Arduino triggers:
      - 120 Hz -> period 8,333 µs, safe <= ~7,000 µs
      - 240 Hz -> period 4,167 µs, safe <= ~3,500 µs
    """
    fps = max(1, int(target_fps))
    period_us = int(round(1_000_000.0 / fps))
    safe_us = max(100, int(round(period_us * 0.84)))
    return period_us, safe_us
