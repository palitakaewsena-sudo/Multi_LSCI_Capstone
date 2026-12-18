"""Configuration loader/saver compatible with Recording_camera/config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from dashboard.core.models import (
    AcquisitionSettings,
    AppConfig,
    ArduinoSettings,
    CameraSettings,
    ChannelConfig,
)

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
DEFAULT_CONFIG_PATH = DASHBOARD_DIR / "config.yaml"
LEGACY_CONFIG_PATH = REPO_ROOT / "Recording_camera" / "config.yaml"
DEFAULT_SAMPLE_CANDIDATES = [
    REPO_ROOT.parent / "MS-LSCI" / "Allfile" / "video_data" / "flowat1mm_3ms",
    REPO_ROOT.parent / "MS-LSCI" / "Allfile" / "video_data",
    REPO_ROOT / "data" / "input",
]


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def discover_default_dataset_dir() -> str:
    """Return the first existing dataset directory with sample .mkv files."""
    for candidate in DEFAULT_SAMPLE_CANDIDATES:
        if not _safe_is_dir(candidate):
            continue
        try:
            if any(candidate.glob("*.mkv")) or any(candidate.glob("*.avi")):
                return str(candidate)
            # Check one level deeper
            for sub in sorted(candidate.iterdir()):
                if _safe_is_dir(sub) and (any(sub.glob("*.mkv")) or any(sub.glob("*.avi"))):
                    return str(sub)
            return str(candidate)
        except OSError:
            continue
    return str(REPO_ROOT / "data" / "input")


def discover_dataset_folders() -> list[Path]:
    """Find available dataset directories containing video recordings."""
    found: list[Path] = []
    search_roots = [
        REPO_ROOT / "data" / "input",
        REPO_ROOT.parent / "MS-LSCI" / "Allfile" / "video_data",
    ]
    for root in search_roots:
        if not _safe_is_dir(root):
            continue
        try:
            if any(root.glob("*.mkv")) or any(root.glob("*.avi")):
                found.append(root)
            for sub in sorted(root.iterdir()):
                if _safe_is_dir(sub) and (any(sub.glob("*.mkv")) or any(sub.glob("*.avi"))):
                    found.append(sub)
        except OSError:
            continue
    return found


def load_app_config(config_path: Path | None = None) -> AppConfig:
    """Load AppConfig from dashboard/config.yaml (read-only fallback to legacy config)."""
    if config_path is not None:
        path = config_path
    elif DEFAULT_CONFIG_PATH.is_file():
        path = DEFAULT_CONFIG_PATH
    else:
        path = LEGACY_CONFIG_PATH
    cfg = AppConfig(default_dataset_dir=discover_default_dataset_dir())

    if not path.is_file():
        return cfg

    try:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return cfg

    cam = raw.get("camera") or {}
    roi = cam.get("roi") or {}
    cfg.camera = CameraSettings(
        expected_model=str(cam.get("expected_model", "CS135MUN")),
        serial_number=cam.get("serial_number"),
        exposure_time_us=int(cam.get("exposure_time_us", 6000)),
        gain=min(max(int(cam.get("gain", 0)), 0), 3),
        bin_x=int(cam.get("bin_x", 1)),
        bin_y=int(cam.get("bin_y", 1)),
        roi_x=int(roi.get("x", 0)),
        roi_y=int(roi.get("y", 0)),
        roi_w=int(roi.get("width", 520)),
        roi_h=int(roi.get("height", 680)),
        trigger_mode=str(cam.get("trigger_mode", "Hardware (Arduino 120 Hz)")),
        frame_buffer_size=int(cam.get("frame_buffer_size", 2048)),
        image_poll_timeout_ms=int(cam.get("image_poll_timeout_ms", 10)),
    )

    ard = raw.get("arduino") or {}
    cfg.arduino = ArduinoSettings(
        port=ard.get("port"),
        baud_rate=int(ard.get("baud_rate", 115200)),
        trigger_rate_hz=int(ard.get("trigger_rate_hz", 120)),
        handshake_timeout_s=float(ard.get("handshake_timeout_s", 5.0)),
        reset_wait_s=float(ard.get("reset_wait_s", 2.0)),
    )

    acq = raw.get("acquisition") or {}
    po_cap = (raw.get("pulse_oximeter") or {}).get("capture") or {}
    cfg.acquisition = AcquisitionSettings(
        duration_s=int(acq.get("duration_s", 30)),
        target_fps=int(acq.get("target_fps", 120)),
        output_dir=str(acq.get("output_dir", "data/input")),
        video_codec=str(acq.get("video_codec", "FFV1")),
        video_filename=str(acq.get("video_filename", "recording.mkv")),
        metadata_filename=str(acq.get("metadata_filename", "metadata.csv")),
        pulse_filename=str(po_cap.get("csv_filename", "pulse_data.csv")),
    )

    raw_channels = raw.get("channels")
    if isinstance(raw_channels, list) and raw_channels:
        cfg.channels = [
            ChannelConfig(
                channel_id=int(ch.get("id", idx)),
                wavelength_nm=int(ch.get("wavelength_nm", 0)),
            )
            for idx, ch in enumerate(raw_channels)
        ]

    sp = raw.get("speckle_analysis") or {}
    raw_pairs = sp.get("differencing_pairs")
    if isinstance(raw_pairs, list) and raw_pairs:
        cfg.differencing_pairs = [(int(p[0]), int(p[1])) for p in raw_pairs if len(p) == 2]
    cfg.colormap = str(sp.get("colormap", "inferno"))
    cfg.vmin_percentile = float(sp.get("vmin_percentile", 2.0))
    cfg.vmax_percentile = float(sp.get("vmax_percentile", 98.0))

    return cfg


def save_app_config(cfg: AppConfig, config_path: Path | None = None) -> Path:
    """Save updated settings inside dashboard/config.yaml without touching outside folders."""
    path = config_path or DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    seed_path = path if path.is_file() else (LEGACY_CONFIG_PATH if config_path is None and LEGACY_CONFIG_PATH.is_file() else None)
    if seed_path is not None:
        try:
            raw = yaml.safe_load(seed_path.read_text(encoding="utf-8")) or {}
        except Exception:
            raw = {}

    raw.setdefault("camera", {})
    raw["camera"]["expected_model"] = cfg.camera.expected_model
    raw["camera"]["serial_number"] = cfg.camera.serial_number
    raw["camera"]["exposure_time_us"] = int(cfg.camera.exposure_time_us)
    raw["camera"]["gain"] = int(cfg.camera.gain)
    raw["camera"]["bin_x"] = int(cfg.camera.bin_x)
    raw["camera"]["bin_y"] = int(cfg.camera.bin_y)
    raw["camera"]["trigger_mode"] = cfg.camera.trigger_mode
    raw["camera"]["roi"] = {
        "x": int(cfg.camera.roi_x),
        "y": int(cfg.camera.roi_y),
        "width": int(cfg.camera.roi_w),
        "height": int(cfg.camera.roi_h),
    }

    raw.setdefault("arduino", {})
    raw["arduino"]["port"] = cfg.arduino.port
    raw["arduino"]["baud_rate"] = int(cfg.arduino.baud_rate)
    raw["arduino"]["trigger_rate_hz"] = int(cfg.arduino.trigger_rate_hz)

    raw.setdefault("acquisition", {})
    raw["acquisition"]["duration_s"] = int(cfg.acquisition.duration_s)
    raw["acquisition"]["target_fps"] = int(cfg.acquisition.target_fps)
    raw["acquisition"]["output_dir"] = str(cfg.acquisition.output_dir)
    raw["acquisition"]["video_codec"] = cfg.acquisition.video_codec

    raw["channels"] = [
        {"id": ch.channel_id, "wavelength_nm": ch.wavelength_nm} for ch in cfg.channels
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
