"""Async raw-spool multispectral recorder + background lossless FFV1 .mkv transcoder."""

from __future__ import annotations

import csv
import json
import queue
import shutil
import struct
import threading
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from dashboard.core.models import FramePacket, PatientInfo

# 16-byte per-frame header: frame_id(u32), channel_id(u16), wavelength_nm(u16), height(u16), width(u16), nbytes(u32)
_FRAME_HDR = struct.Struct("<IHHHHI")
RAW_SPOOL_FILENAME = "raw_spool.bin"
RAW_MANIFEST_FILENAME = "raw_manifest.json"
DEFAULT_MAX_BUFFER_MB = 350.0


def compute_safe_queue_maxsize(
    width: int,
    height: int,
    max_buffer_mb: float = DEFAULT_MAX_BUFFER_MB,
    hard_cap: int = 600,
    min_frames: int = 8,
) -> int:
    """Compute a RAM-bounded queue frame limit so high-res sensors (e.g. 1440x1080) stay <= max_buffer_mb."""
    frame_bytes = max(1, int(width) * int(height))
    budget_bytes = max(8.0, float(max_buffer_mb)) * 1024.0 * 1024.0
    by_ram = int(budget_bytes // frame_bytes)
    floor = min(max(2, int(min_frames)), max(2, by_ram))
    return max(floor, min(max(2, int(hard_cap)), by_ram))


def _nearest_existing_parent(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    return cur


def check_disk_space(
    output_dir: str | Path,
    width: int = 520,
    height: int = 680,
    target_fps: int = 240,
    duration_s: int = 30,
    safety_factor: float = 1.6,
    min_margin_mb: float = 100.0,
) -> tuple[bool, float, float]:
    """Verify free disk space before high-speed raw spooling.

    Returns (has_enough, free_mb, required_mb).
    """
    target = _nearest_existing_parent(Path(output_dir))
    usage = shutil.disk_usage(str(target))
    free_mb = usage.free / (1024.0 * 1024.0)
    raw_bytes = max(1, int(width)) * max(1, int(height)) * max(1, int(target_fps)) * max(1, int(duration_s))
    required_mb = (raw_bytes * float(safety_factor)) / (1024.0 * 1024.0) + float(min_margin_mb)
    return free_mb >= required_mb, free_mb, required_mb


def _open_channel_writer(
    session_dir: Path,
    channel_id: int,
    wavelength_nm: int,
    codec: str,
    fps_per_channel: float,
    width: int,
    height: int,
) -> tuple[cv2.VideoWriter, bool, Path]:
    """Open VideoWriter preferring FFV1 grayscale (isColor=False) with safe fallbacks.

    Returns (writer, is_color, output_path).
    """
    codec_up = (codec or "FFV1").upper()
    ext = ".mkv" if codec_up == "FFV1" else ".avi"
    fpath = session_dir / f"recording_CH{channel_id}_{wavelength_nm}nm{ext}"
    fourcc = cv2.VideoWriter_fourcc(*codec_up[:4])

    # 1. Try grayscale (isColor=False) first — ~3x less data & faster for mono speckle sensors
    writer = cv2.VideoWriter(str(fpath), fourcc, fps_per_channel, (width, height), isColor=False)
    if writer.isOpened():
        return writer, False, fpath
    writer.release()

    # 2. Fallback to requested codec with isColor=True (BGR)
    writer = cv2.VideoWriter(str(fpath), fourcc, fps_per_channel, (width, height), isColor=True)
    if writer.isOpened():
        return writer, True, fpath
    writer.release()

    # 3. Last-resort fallback to MJPG .avi with isColor=True
    fb_path = session_dir / f"recording_CH{channel_id}_{wavelength_nm}nm.avi"
    fb_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(fb_path), fb_fourcc, fps_per_channel, (width, height), isColor=True)
    return writer, True, fb_path


def transcode_raw_session(
    session_dir: str | Path,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    delete_raw_on_success: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> dict[int, Path]:
    """Transcode a recorded raw_spool.bin + raw_manifest.json into per-channel .mkv/.avi videos."""
    sdir = Path(session_dir)
    raw_path = sdir / RAW_SPOOL_FILENAME
    manifest_path = sdir / RAW_MANIFEST_FILENAME

    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw spool file not found: {raw_path}")

    manifest: dict = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    codec = str(manifest.get("codec", "FFV1"))
    measured_fps = manifest.get("measured_fps_per_channel")
    if measured_fps is not None and float(measured_fps) >= 1.0:
        fps_per_channel = float(measured_fps)
    else:
        fps_per_channel = max(1.0, float(manifest.get("fps_per_channel", 30.0)))
    total_size = raw_path.stat().st_size
    if total_size == 0:
        if delete_raw_on_success:
            raw_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        return {}

    writers: dict[int, tuple[cv2.VideoWriter, bool, Path, int, int]] = {}
    written_per_ch: dict[int, int] = {}
    frames_processed = 0
    bytes_read = 0
    cancelled = False

    if progress_cb:
        progress_cb(0, f"กำลังแปลงไฟล์ .mkv ({sdir.name})...")

    try:
        with raw_path.open("rb", buffering=1024 * 1024) as rf:
            hdr_size = _FRAME_HDR.size
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                hdr_bytes = rf.read(hdr_size)
                if len(hdr_bytes) < hdr_size:
                    break
                frame_id, ch_id, wl_nm, h, w, nbytes = _FRAME_HDR.unpack(hdr_bytes)
                remaining = total_size - bytes_read - hdr_size
                if (
                    h == 0
                    or w == 0
                    or h > 16384
                    or w > 16384
                    or nbytes != h * w
                    or nbytes > remaining
                ):
                    # Truncated/corrupt tail from unexpected power loss — stop cleanly with intact prefix
                    break

                payload = rf.read(nbytes)
                if len(payload) < nbytes:
                    break
                bytes_read += hdr_size + nbytes

                img = np.frombuffer(payload, dtype=np.uint8).reshape((h, w))

                if ch_id not in writers:
                    w_obj, is_col, out_p = _open_channel_writer(
                        session_dir=sdir,
                        channel_id=ch_id,
                        wavelength_nm=wl_nm,
                        codec=codec,
                        fps_per_channel=fps_per_channel,
                        width=w,
                        height=h,
                    )
                    writers[ch_id] = (w_obj, is_col, out_p, w, h)
                    written_per_ch[ch_id] = 0

                writer, is_color, _, exp_w, exp_h = writers[ch_id]
                if w != exp_w or h != exp_h:
                    # Dimension mismatch in corrupt tail — preserve intact prefix
                    break
                if writer.isOpened():
                    if is_color:
                        writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
                    else:
                        writer.write(img)
                    written_per_ch[ch_id] += 1

                frames_processed += 1
                if progress_cb and (frames_processed % 30 == 0 or bytes_read >= total_size):
                    pct = int(min(99, (bytes_read / max(total_size, 1)) * 100))
                    progress_cb(pct, f"กำลังแปลง .mkv ({sdir.name}): {pct}% ({frames_processed} เฟรม)")
    finally:
        for writer, _, _, _, _ in writers.values():
            writer.release()

    if cancelled:
        # Preserve raw spool if cancelled so user never loses recorded data
        return {}

    outputs: dict[int, Path] = {}
    all_ok = len(writers) > 0
    for ch_id, (_, _, out_path, _, _) in writers.items():
        if out_path.is_file() and out_path.stat().st_size > 0 and written_per_ch.get(ch_id, 0) > 0:
            outputs[ch_id] = out_path
        else:
            all_ok = False

    if all_ok and delete_raw_on_success:
        try:
            raw_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
        except Exception:
            pass
    elif manifest_path.is_file():
        manifest["status"] = "transcoded" if all_ok else "transcode_incomplete"
        manifest["transcoded_frames"] = frames_processed
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb(100, f"แปลงไฟล์ .mkv เสร็จสิ้น ({len(outputs)} ช่อง, {frames_processed} เฟรม)")
    return outputs


class SessionRecorder:
    """High-speed async raw-spool recorder supporting 240 fps without blocking acquisition.

    Frames are pushed non-blockingly into a RAM-bounded queue (<= max_buffer_mb, default 350 MB,
    and <= queue_maxsize frames) and streamed sequentially by a dedicated background writer thread
    into a single contiguous `raw_spool.bin` + `raw_manifest.json` alongside buffered CSVs.
    """

    def __init__(
        self,
        output_dir: str | Path,
        codec: str = "FFV1",
        fps_per_channel: float = 30.0,
        queue_maxsize: int = 600,
        max_buffer_mb: float = DEFAULT_MAX_BUFFER_MB,
    ):
        self.base_dir = Path(output_dir)
        self.codec = codec
        self.fps_per_channel = max(1.0, float(fps_per_channel))
        self.queue_maxsize = max(8, int(queue_maxsize))
        self.max_buffer_mb = max(8.0, float(max_buffer_mb))
        self._max_buffer_bytes = int(self.max_buffer_mb * 1024.0 * 1024.0)
        self.effective_queue_maxsize: int = self.queue_maxsize
        self.session_dir: Optional[Path] = None

        self._queue: queue.Queue[Optional[tuple[FramePacket, int]]] = queue.Queue(
            maxsize=self.queue_maxsize
        )
        self._writer_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._raw_file = None
        self._meta_file = None
        self._meta_writer = None
        self._pulse_file = None
        self._pulse_writer = None
        self._files_finalized: bool = True

        self._start_dt: Optional[datetime] = None
        self._first_pkt_ts: Optional[float] = None
        self._ch_ts_bounds: dict[int, list] = {}
        self._non_uint8_shift: Optional[int] = None
        self._manifest: dict = {}
        self._manifest_dirty: bool = False
        self._channels_seen: dict[int, int] = {}
        self._state_lock = threading.Lock()
        self._queued_bytes: int = 0
        self._last_error: Optional[str] = None

        self.frame_count: int = 0
        self.written_frames: int = 0
        self.dropped_frames: int = 0
        self._align_to_ch0: bool = False
        self._aligned_started: bool = True
        self.skipped_pre_ch0_frames: int = 0
        self.active: bool = False

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def queued_mb(self) -> float:
        with self._state_lock:
            return self._queued_bytes / (1024.0 * 1024.0)

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def is_draining(self) -> bool:
        t = self._writer_thread
        return t is not None and t.is_alive()

    def check_disk_space(
        self,
        width: int = 520,
        height: int = 680,
        target_fps: int = 240,
        duration_s: int = 30,
    ) -> tuple[bool, float, float]:
        return check_disk_space(
            self.base_dir,
            width=width,
            height=height,
            target_fps=target_fps,
            duration_s=duration_s,
        )

    def _write_manifest(self) -> None:
        if self.session_dir is None:
            return
        try:
            (self.session_dir / RAW_MANIFEST_FILENAME).write_text(
                json.dumps(self._manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _finalize_files(self) -> None:
        """Flush and close spool & CSV files idempotently (called from writer thread finally)."""
        with self._state_lock:
            if self._files_finalized:
                return
            self._files_finalized = True

        if self._raw_file is not None:
            try:
                self._raw_file.flush()
                self._raw_file.close()
            except Exception:
                pass
            finally:
                self._raw_file = None
        if self._meta_file is not None:
            try:
                self._meta_file.flush()
                self._meta_file.close()
            except Exception:
                pass
            finally:
                self._meta_file = None
                self._meta_writer = None
        if self._pulse_file is not None:
            try:
                self._pulse_file.flush()
                self._pulse_file.close()
            except Exception:
                pass
            finally:
                self._pulse_file = None
                self._pulse_writer = None

        ch_fps_vals: list[float] = []
        for _cid, (t_first, t_last, cnt) in self._ch_ts_bounds.items():
            dt_ch = float(t_last) - float(t_first)
            if cnt >= 4 and dt_ch >= 0.2:
                ch_fps_vals.append(float(cnt - 1) / dt_ch)
        if ch_fps_vals:
            measured_fps = float(np.clip(float(np.median(ch_fps_vals)), 1.0, 240.0))
            self._manifest["measured_fps_per_channel"] = round(measured_fps, 3)
        self._manifest["status"] = "spooled"
        self._manifest["total_frames"] = int(self.written_frames)
        self._manifest["dropped_frames"] = int(self.dropped_frames)
        self._manifest["stopped_at"] = datetime.now().isoformat(timespec="milliseconds")
        self._write_manifest()

    def start(
        self,
        session_name: Optional[str] = None,
        patient: Optional[PatientInfo] = None,
        frame_shape: Optional[tuple[int, int]] = None,
        align_to_ch0: bool = False,
    ) -> Path:
        if self.active or self.is_draining:
            self.stop()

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

        self._raw_file = (self.session_dir / RAW_SPOOL_FILENAME).open("wb", buffering=1024 * 1024)
        self._meta_file = (self.session_dir / "metadata.csv").open(
            "w", newline="", encoding="utf-8", buffering=65536
        )
        self._meta_writer = csv.writer(self._meta_file)
        self._meta_writer.writerow(["FrameID", "Timestamp_s", "Channel", "Wavelength_nm"])

        self._pulse_file = (self.session_dir / "pulse_data.csv").open(
            "w", newline="", encoding="utf-8", buffering=65536
        )
        self._pulse_writer = csv.writer(self._pulse_file)
        self._pulse_writer.writerow(["Timestamp", "FrameID", "Channel", "IR", "HR", "SpO2"])

        self._start_dt = datetime.now()
        self._first_pkt_ts = None
        self._ch_ts_bounds = {}
        self._non_uint8_shift = None
        self._channels_seen = {}
        self._manifest = {
            "version": 1,
            "status": "recording",
            "raw_file": RAW_SPOOL_FILENAME,
            "header_format": "<IHHHHI",
            "codec": self.codec,
            "fps_per_channel": self.fps_per_channel,
            "started_at": self._start_dt.isoformat(timespec="milliseconds"),
            "width": 0,
            "height": 0,
            "dtype": "uint8",
            "channels": {},
            "total_frames": 0,
            "dropped_frames": 0,
        }
        self._write_manifest()

        if frame_shape is not None and len(frame_shape) >= 2:
            eff_q = compute_safe_queue_maxsize(
                width=int(frame_shape[1]),
                height=int(frame_shape[0]),
                max_buffer_mb=self.max_buffer_mb,
                hard_cap=self.queue_maxsize,
            )
        else:
            eff_q = self.queue_maxsize
        self.effective_queue_maxsize = eff_q
        self._queue = queue.Queue(maxsize=eff_q)
        self._stop_event.clear()
        with self._state_lock:
            self._queued_bytes = 0
            self._files_finalized = False
        self._last_error = None
        self.frame_count = 0
        self.written_frames = 0
        self.dropped_frames = 0
        self._align_to_ch0 = bool(align_to_ch0)
        self._aligned_started = not self._align_to_ch0
        self.skipped_pre_ch0_frames = 0
        self.active = True

        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            name="SessionRecorderWriter",
            daemon=True,
        )
        self._writer_thread.start()
        return self.session_dir

    def write_frame(self, pkt: FramePacket) -> None:
        """Non-blocking O(1) enqueue enforcing CH0 start alignment, frame-count, and RAM ceiling."""
        if not self.active:
            return
        nbytes = int(pkt.image.nbytes)
        with self._state_lock:
            if not self.active:
                return
            if not self._aligned_started:
                if int(pkt.channel_id) == 0 or self.skipped_pre_ch0_frames >= 8:
                    self._aligned_started = True
                    self._manifest["aligned_start_ch0"] = int(pkt.channel_id) == 0
                    self._manifest["skipped_pre_ch0_frames"] = int(self.skipped_pre_ch0_frames)
                    self._manifest_dirty = True
                else:
                    self.skipped_pre_ch0_frames += 1
                    return
            if self._queued_bytes > 0 and (self._queued_bytes + nbytes) > self._max_buffer_bytes:
                self.dropped_frames += 1
                return
            try:
                self._queue.put_nowait((pkt, nbytes))
                self._queued_bytes += nbytes
                self.frame_count += 1
            except queue.Full:
                self.dropped_frames += 1

    def _writer_loop(self) -> None:
        raw_f = self._raw_file
        meta_w = self._meta_writer
        pulse_w = self._pulse_writer
        start_dt = self._start_dt or datetime.now()
        pack_hdr = _FRAME_HDR.pack

        try:
            while True:
                try:
                    item = self._queue.get(timeout=0.05)
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue

                if item is None:
                    self._queue.task_done()
                    break

                pkt, queued_nbytes = item
                try:
                    img = pkt.image
                    if img.ndim == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if img.dtype != np.uint8:
                        if img.dtype == np.uint16:
                            if self._non_uint8_shift is None:
                                max_v = int(img.max()) if img.size else 255
                                if max_v <= 1023:
                                    self._non_uint8_shift = 2
                                elif max_v <= 4095:
                                    self._non_uint8_shift = 4
                                else:
                                    self._non_uint8_shift = 8
                            img = np.right_shift(img, self._non_uint8_shift).astype(np.uint8)
                        else:
                            img = np.clip(img, 0, 255).astype(np.uint8)
                    if not img.flags["C_CONTIGUOUS"]:
                        img = np.ascontiguousarray(img)

                    h, w = img.shape[:2]
                    nbytes = h * w
                    pkt_ts = float(pkt.timestamp)

                    if self._first_pkt_ts is None:
                        self._first_pkt_ts = pkt_ts
                        self._manifest["width"] = int(w)
                        self._manifest["height"] = int(h)
                        self._manifest_dirty = True

                    bounds = self._ch_ts_bounds.get(pkt.channel_id)
                    if bounds is None:
                        self._ch_ts_bounds[pkt.channel_id] = [pkt_ts, pkt_ts, 1]
                    else:
                        bounds[1] = pkt_ts
                        bounds[2] += 1

                    if pkt.channel_id not in self._channels_seen:
                        self._channels_seen[pkt.channel_id] = int(pkt.wavelength_nm)
                        self._manifest["channels"][str(pkt.channel_id)] = int(pkt.wavelength_nm)
                        self._manifest_dirty = True

                    if self._manifest_dirty:
                        self._write_manifest()
                        self._manifest_dirty = False

                    if raw_f is not None:
                        raw_f.write(
                            pack_hdr(
                                int(pkt.frame_id) & 0xFFFFFFFF,
                                int(pkt.channel_id) & 0xFFFF,
                                int(pkt.wavelength_nm) & 0xFFFF,
                                int(h) & 0xFFFF,
                                int(w) & 0xFFFF,
                                int(nbytes) & 0xFFFFFFFF,
                            )
                        )
                        raw_f.write(memoryview(img))

                    if meta_w is not None:
                        meta_w.writerow(
                            [pkt.frame_id, f"{pkt.timestamp:.6f}", pkt.channel_id, pkt.wavelength_nm]
                        )
                    if pulse_w is not None:
                        rel_s = max(0.0, float(pkt.timestamp) - self._first_pkt_ts)
                        iso_ts = (start_dt + timedelta(seconds=rel_s)).isoformat(timespec="milliseconds")
                        pulse_w.writerow(
                            [
                                iso_ts,
                                pkt.frame_id,
                                pkt.channel_id,
                                f"{pkt.ir:.2f}",
                                f"{pkt.hr:.1f}",
                                f"{pkt.spo2:.1f}",
                            ]
                        )
                    self.written_frames += 1
                except Exception as exc:
                    self._last_error = str(exc)
                finally:
                    with self._state_lock:
                        self._queued_bytes = max(0, self._queued_bytes - queued_nbytes)
                    self._queue.task_done()
        finally:
            self._finalize_files()

    def save_dark_maps(self, dark_maps: dict[int, np.ndarray]) -> None:
        if self.session_dir is None:
            return
        for ch_id, dmap in dark_maps.items():
            np.save(str(self.session_dir / f"dark_frame_CH{ch_id}.npy"), dmap)

    def save_sync_stats(self, sync_stats: dict) -> None:
        """Persist hardware frame-sync statistics alongside the recorded session."""
        if self.session_dir is None or not sync_stats:
            return
        payload = dict(sync_stats)
        payload["aligned_start_ch0"] = bool(self._manifest.get("aligned_start_ch0", False))
        payload["skipped_pre_ch0_frames"] = int(self.skipped_pre_ch0_frames)
        payload["recorder_dropped_frames"] = int(self.dropped_frames)
        try:
            (self.session_dir / "sync_stats.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def request_stop(self) -> None:
        """Non-blocking stop signal: immediately stops accepting new frames and lets writer drain."""
        with self._state_lock:
            self.active = False
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            # Queue is full on slow disk; writer will still exit cleanly once drained via _stop_event
            pass

    def wait_stopped(self, timeout_s: float = 15.0) -> bool:
        """Wait up to timeout_s for writer thread to finish draining and closing files."""
        t = self._writer_thread
        if t is None:
            self._finalize_files()
            return True
        t.join(timeout=max(0.0, float(timeout_s)))
        if not t.is_alive():
            self._writer_thread = None
            self._finalize_files()
            return True
        return False

    def stop(self, timeout_s: float = 15.0) -> Optional[Path]:
        if not self.active and self._writer_thread is None:
            return self.session_dir
        self.request_stop()
        self.wait_stopped(timeout_s=timeout_s)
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
