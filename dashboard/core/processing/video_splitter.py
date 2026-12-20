"""Standalone 4-channel video splitter matching Split_video/split_channels_video.py."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Callable, Optional

import cv2

from dashboard.core.models import ChannelConfig


def split_multiplexed_video(
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    metadata_path: Optional[str | Path] = None,
    channels: list[ChannelConfig] | None = None,
    roi: Optional[tuple[int, int, int, int]] = None,
    compressed: bool = False,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> dict[int, Path]:
    """Split a single 4-channel multiplexed video into per-wavelength recordings."""
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    out_dir = Path(output_dir) if output_dir else vpath.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = Path(metadata_path) if metadata_path else (vpath.parent / "metadata.csv")
    ch_names = {0: "CH0_786nm", 1: "CH1_520nm", 2: "CH2_787nm", 3: "CH3_1064nm"}
    if channels:
        for ch in channels:
            ch_names[ch.channel_id] = ch.file_tag

    frame_ch_map: dict[int, int] = {}
    if meta_path.is_file():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                f_idx = header.index("FrameID") if "FrameID" in header else 0
                c_idx = header.index("Channel") if "Channel" in header else 2
                for row in reader:
                    if len(row) > max(f_idx, c_idx):
                        try:
                            frame_ch_map[int(row[f_idx])] = int(row[c_idx])
                        except ValueError:
                            continue
        except Exception:
            frame_ch_map.clear()

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vpath}")

    raw_total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = int(raw_total) if (math.isfinite(raw_total) and raw_total > 0) else 1
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 120.0
    per_ch_fps = max(1.0, fps / 4.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video frame dimensions ({w}x{h}): {vpath}")

    if roi is not None:
        rx, ry, rw, rh = roi
        min_side = min(8, w, h)
        rx = max(0, min(int(rx), max(0, w - min_side)))
        ry = max(0, min(int(ry), max(0, h - min_side)))
        rw = max(min_side, min(int(rw), w - rx))
        rh = max(min_side, min(int(rh), h - ry))
    else:
        rx, ry, rw, rh = 0, 0, w, h

    ext = ".avi" if compressed else ".mkv"
    codec = "MJPG" if compressed else "FFV1"
    fourcc = cv2.VideoWriter_fourcc(*codec)

    writers: dict[int, cv2.VideoWriter] = {}
    outputs: dict[int, Path] = {}

    try:
        for ch_id, tag in ch_names.items():
            out_path = out_dir / f"recording_{tag}{ext}"
            wr = cv2.VideoWriter(str(out_path), fourcc, per_ch_fps, (rw, rh), isColor=True)
            if not wr.isOpened():
                out_path = out_dir / f"recording_{tag}.avi"
                wr = cv2.VideoWriter(
                    str(out_path), cv2.VideoWriter_fourcc(*"MJPG"), per_ch_fps, (rw, rh), isColor=True
                )
            writers[ch_id] = wr
            outputs[ch_id] = out_path

        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            ch_id = frame_ch_map.get(idx, idx % 4)
            crop = frame[ry : ry + rh, rx : rx + rw]
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            if ch_id in writers:
                writers[ch_id].write(crop)
            idx += 1
            if progress_cb and idx % 30 == 0:
                progress_cb(int(min(idx / total_frames, 1.0) * 100), f"Splitting frame {idx}/{total_frames}...")
    finally:
        cap.release()
        for wr in writers.values():
            wr.release()

    if progress_cb:
        progress_cb(100, "Split complete (4 wavelength videos saved).")
    return outputs
