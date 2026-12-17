"""Lossless multispectral video + metadata + pulse oximeter recorder."""

from __future__ import annotations

import csv
import json
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from dashboard.core.models import FramePacket, PatientInfo


class SessionRecorder:
    """Records per-channel lossless .mkv videos, metadata.csv, and pulse_data.csv."""

    def __init__(self, output_dir: str | Path, codec: str = "FFV1", fps_per_channel: float = 30.0):
        self.base_dir = Path(output_dir)
        self.codec = codec
        self.fps_per_channel = max(1.0, float(fps_per_channel))
        self.session_dir: Optional[Path] = None
        self._writers: dict[int, cv2.VideoWriter] = {}
        self._meta_file = None
        self._meta_writer = None
        self._pulse_file = None
        self._pulse_writer = None
        self.frame_count: int = 0
        self.active: bool = False

    def start(
        self,
        session_name: Optional[str] = None,
        patient: Optional[PatientInfo] = None,
    ) -> Path:
        safe_patient = ""
        if patient and patient.folder_token:
            # Preserve Unicode letters + Thai vowel/tone combining marks (category 'M') + digits
            kept = []
            for ch in patient.folder_token:
                cat = unicodedata.category(ch)
                if cat and cat[0] in ("L", "M", "N"):
                    kept.append(ch)
                elif ch in ("_", "-", " "):
                    kept.append("_")
            cleaned = "_".join(part for part in "".join(kept).split("_") if part)
            if cleaned:
                safe_patient = f"{cleaned}_"
        stamp = session_name or f"{safe_patient}{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = self.base_dir / stamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        if patient is not None:
            (self.session_dir / "patient_info.json").write_text(
                json.dumps(patient.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        self._meta_file = (self.session_dir / "metadata.csv").open("w", newline="", encoding="utf-8")
        self._meta_writer = csv.writer(self._meta_file)
        self._meta_writer.writerow(["FrameID", "Timestamp_s", "Channel", "Wavelength_nm"])

        self._pulse_file = (self.session_dir / "pulse_data.csv").open("w", newline="", encoding="utf-8")
        self._pulse_writer = csv.writer(self._pulse_file)
        self._pulse_writer.writerow(["Timestamp", "FrameID", "Channel", "IR", "HR", "SpO2"])

        self.frame_count = 0
        self.active = True
        return self.session_dir

    def _get_writer(self, pkt: FramePacket) -> Optional[cv2.VideoWriter]:
        if pkt.channel_id in self._writers:
            return self._writers[pkt.channel_id]
        if self.session_dir is None:
            return None

        h, w = pkt.image.shape[:2]
        ext = ".mkv" if self.codec.upper() == "FFV1" else ".avi"
        fname = f"recording_CH{pkt.channel_id}_{pkt.wavelength_nm}nm{ext}"
        fpath = self.session_dir / fname

        fourcc = cv2.VideoWriter_fourcc(*self.codec[:4])
        writer = cv2.VideoWriter(str(fpath), fourcc, self.fps_per_channel, (w, h), isColor=True)
        if not writer.isOpened():
            # Fallback to MJPG .avi if FFV1 is unavailable in local OpenCV build
            fpath = self.session_dir / f"recording_CH{pkt.channel_id}_{pkt.wavelength_nm}nm.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(fpath), fourcc, self.fps_per_channel, (w, h), isColor=True)

        self._writers[pkt.channel_id] = writer
        return writer

    def write_frame(self, pkt: FramePacket) -> None:
        if not self.active:
            return
        writer = self._get_writer(pkt)
        if writer is not None and writer.isOpened():
            img = pkt.image
            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            writer.write(bgr)

        if self._meta_writer is not None:
            self._meta_writer.writerow(
                [pkt.frame_id, f"{pkt.timestamp:.6f}", pkt.channel_id, pkt.wavelength_nm]
            )
        if self._pulse_writer is not None:
            iso_now = datetime.now().isoformat(timespec="milliseconds")
            self._pulse_writer.writerow(
                [iso_now, pkt.frame_id, pkt.channel_id, f"{pkt.ir:.2f}", f"{pkt.hr:.1f}", f"{pkt.spo2:.1f}"]
            )
        self.frame_count += 1

    def save_dark_maps(self, dark_maps: dict[int, np.ndarray]) -> None:
        if self.session_dir is None:
            return
        for ch_id, dmap in dark_maps.items():
            np.save(str(self.session_dir / f"dark_frame_CH{ch_id}.npy"), dmap)

    def stop(self) -> Optional[Path]:
        self.active = False
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        if self._meta_file is not None:
            self._meta_file.close()
            self._meta_file = None
            self._meta_writer = None
        if self._pulse_file is not None:
            self._pulse_file.close()
            self._pulse_file = None
            self._pulse_writer = None
        return self.session_dir


def save_snapshot_to_path(image: np.ndarray, file_path: str | Path) -> Path:
    """Save a grayscale/BGR frame to an explicit PNG path (Unicode / Thai path safe)."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = image
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode snapshot PNG for {path}")
    buf.tofile(str(path))
    return path


def save_snapshot(image: np.ndarray, output_dir: str | Path, prefix: str = "snapshot") -> Path:
    """Save a single grayscale/BGR frame as PNG into output_dir with timestamp."""
    out_dir = Path(output_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return save_snapshot_to_path(image, out_dir / f"{prefix}_{stamp}.png")
