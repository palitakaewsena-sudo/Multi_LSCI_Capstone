"""Real-time LSCI / 4-Laser NIR-iPPG / cPPG extraction and hand-stability monitor."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import butter, detrend, filtfilt

from dashboard.core.models import FramePacket, RealtimeMetrics


def compute_spatial_k_map(
    img: np.ndarray,
    window_size: int = 7,
    dark_std_map: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D spatial speckle contrast K and BFI (1/K^2) using a box filter."""
    arr = img.astype(np.float32, copy=False)
    mean = uniform_filter(arr, size=window_size, mode="reflect")
    sq_mean = uniform_filter(arr * arr, size=window_size, mode="reflect")
    var = np.maximum(sq_mean - mean * mean, 0.0)

    if dark_std_map is not None:
        h = min(var.shape[0], dark_std_map.shape[0])
        w = min(var.shape[1], dark_std_map.shape[1])
        var[:h, :w] = np.maximum(var[:h, :w] - dark_std_map[:h, :w] ** 2, 0.0)

    k_map = np.sqrt(var) / (mean + 1e-6)
    bfi_map = np.zeros_like(k_map)
    valid = mean > 5.0
    bfi_map[valid] = 1.0 / (k_map[valid] ** 2 + 1e-6)
    return k_map, bfi_map


def estimate_hr_bpm(signal_vals: np.ndarray, fs: float) -> float:
    """Estimate heart rate (BPM) via bandpass + FFT peak search in 0.7-3.0 Hz (42-180 BPM)."""
    n = len(signal_vals)
    if n < 64 or fs <= 5.0:
        return 0.0
    sig = detrend(np.nan_to_num(signal_vals.astype(np.float64)))
    nyq = 0.5 * fs
    low = 0.6 / nyq
    high = min(3.5 / nyq, 0.95)
    if low <= 0 or low >= high:
        return 0.0
    try:
        b, a = butter(3, [low, high], btype="band")
        filtered = filtfilt(b, a, sig)
    except Exception:
        filtered = sig

    windowed = filtered * np.hanning(n)
    n_fft = max(1024, 1 << (n - 1).bit_length())
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(windowed, n=n_fft))
    mask = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(mask):
        return 0.0
    valid_freqs = freqs[mask]
    valid_mag = mag[mask]
    best_f = float(valid_freqs[int(np.argmax(valid_mag))])
    return best_f * 60.0


def evaluate_hand_stability(
    ippg_channels: dict[int, deque[float]],
    cppg_vals: deque[float],
    window_samples: int = 45,
) -> tuple[bool, float, str]:
    """Check whether hand motion artifacts have settled before recording.

    Uses recent relative baseline jitter across active NIR-iPPG channels and cPPG.
    Returns (is_stable, motion_score_0_to_100, thai_status_label).
    """
    ready_traces = [np.asarray(v, dtype=np.float64)[-window_samples:] for v in ippg_channels.values() if len(v) >= 20]
    if not ready_traces and len(cppg_vals) < 20:
        return False, 100.0, "กำลังรอสัญญาณ..."

    jitter_scores: list[float] = []
    for arr in ready_traces:
        mean_val = float(np.mean(np.abs(arr))) + 1e-6
        # High-frequency / step motion shows up as large relative std or sudden frame jumps
        rel_std = float(np.std(arr)) / mean_val
        max_jump = float(np.max(np.abs(np.diff(arr)))) / mean_val if len(arr) > 1 else 0.0
        # Typical still hand has rel_std < ~0.025 and max_jump < ~0.04
        score = min(100.0, (rel_std / 0.035) * 55.0 + (max_jump / 0.05) * 45.0)
        jitter_scores.append(score)

    if len(cppg_vals) >= 25:
        c = np.asarray(cppg_vals, dtype=np.float64)[-window_samples:]
        # Check sudden spike ratio compared to interquartile range
        iqr = float(np.percentile(c, 75) - np.percentile(c, 25)) + 1e-6
        peak_span = float(np.max(c) - np.min(c))
        spike_ratio = peak_span / iqr
        if spike_ratio > 4.5:
            jitter_scores.append(min(100.0, (spike_ratio - 2.5) * 22.0))

    motion_score = float(np.mean(jitter_scores)) if jitter_scores else 50.0
    if motion_score < 35.0:
        return True, motion_score, "มือนิ่งแล้ว — พร้อมบันทึก"
    if motion_score < 65.0:
        return False, motion_score, "เริ่มนิ่ง — รอสักครู่..."
    return False, motion_score, "มือขยับ — กรุณาวางมือนิ่งๆ"


class RealtimeMetricsEngine:
    """Tracks simultaneous 4-laser NIR-iPPG, cPPG, SPG, K, BFI, and hand stability."""

    def __init__(self, max_history: int = 360, spatial_window: int = 7):
        self.max_history = max_history
        self.spatial_window = spatial_window
        self.roi: Optional[tuple[int, int, int, int]] = None  # (x, y, w, h)
        self.fpn_enabled: bool = True
        self.dark_maps: dict[int, np.ndarray] = {}
        self.active_signal_channel: Optional[int] = None

        # Per-channel NIR-iPPG & SPG rolling histories (all 4 lasers simultaneously!)
        self.t_by_ch: dict[int, deque[float]] = {}
        self.ippg_by_ch: dict[int, deque[float]] = {}
        self.spg_by_ch: dict[int, deque[float]] = {}
        self.wl_by_ch: dict[int, int] = {}

        # High-rate cPPG history
        self.cppg_t_hist: deque[float] = deque(maxlen=max_history * 4)
        self.cppg_hist: deque[float] = deque(maxlen=max_history * 4)

        # Back-compat aliases for primary channel
        self.t_hist: deque[float] = deque(maxlen=max_history)
        self.spg_hist: deque[float] = deque(maxlen=max_history)
        self.ippg_hist: deque[float] = deque(maxlen=max_history)

        self._fps_times: deque[float] = deque(maxlen=60)
        self._last_hr_bpm: float = 0.0
        self._sample_count: int = 0
        self._origin_t: Optional[float] = None
        self._last_stability: tuple[bool, float, str] = (False, 100.0, "กำลังรอสัญญาณ...")

    def reset_history(self) -> None:
        self.t_by_ch.clear()
        self.ippg_by_ch.clear()
        self.spg_by_ch.clear()
        self.cppg_t_hist.clear()
        self.cppg_hist.clear()
        self.t_hist.clear()
        self.spg_hist.clear()
        self.ippg_hist.clear()
        self._fps_times.clear()
        self._last_hr_bpm = 0.0
        self._sample_count = 0
        self._origin_t = None
        self._last_stability = (False, 100.0, "กำลังรอสัญญาณ...")

    def set_roi(self, x: int, y: int, w: int, h: int) -> None:
        self.roi = (max(0, int(x)), max(0, int(y)), max(8, int(w)), max(8, int(h)))

    def set_dark_map(self, channel_id: int, std_map: np.ndarray) -> None:
        self.dark_maps[channel_id] = std_map.astype(np.float32)

    def _crop_roi(self, img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = img.shape[:2]
        if self.roi is None:
            x0, y0 = int(w * 0.3), int(h * 0.3)
            rw, rh = max(16, int(w * 0.4)), max(16, int(h * 0.4))
        else:
            x0, y0, rw, rh = self.roi
            x0 = int(np.clip(x0, 0, max(0, w - 8)))
            y0 = int(np.clip(y0, 0, max(0, h - 8)))
            rw = int(np.clip(rw, 8, w - x0))
            rh = int(np.clip(rh, 8, h - y0))
        return img[y0 : y0 + rh, x0 : x0 + rw], (x0, y0)

    def process(self, pkt: FramePacket, compute_full_bfi: bool = False) -> RealtimeMetrics:
        if self._origin_t is None:
            self._origin_t = pkt.timestamp
        t_rel = pkt.timestamp - self._origin_t

        self._fps_times.append(pkt.timestamp)
        live_fps = 0.0
        if len(self._fps_times) >= 2:
            dt = self._fps_times[-1] - self._fps_times[0]
            if dt > 1e-4:
                live_fps = (len(self._fps_times) - 1) / dt

        sub, (x0, y0) = self._crop_roi(pkt.image)
        dark_sub = None
        if self.fpn_enabled and pkt.channel_id in self.dark_maps:
            dm = self.dark_maps[pkt.channel_id]
            if y0 + sub.shape[0] <= dm.shape[0] and x0 + sub.shape[1] <= dm.shape[1]:
                dark_sub = dm[y0 : y0 + sub.shape[0], x0 : x0 + sub.shape[1]]

        k_map, bfi_map = compute_spatial_k_map(sub, self.spatial_window, dark_sub)
        mean_intensity = float(np.mean(sub))
        max_intensity = float(np.max(sub)) if sub.size > 0 else 0.0
        clip_pct = float(np.mean(sub >= 250) * 100.0)
        is_exposure_ok = (clip_pct < 1.0) and (20.0 <= mean_intensity <= 235.0)
        spatial_k = float(np.mean(k_map))
        spg_val = float(1.0 / (spatial_k ** 2 + 1e-6)) if spatial_k > 1e-5 else 0.0
        bfi_val = float(np.median(bfi_map))

        # Record cPPG sample every frame
        cppg_val = -float(pkt.ir)
        self.cppg_t_hist.append(t_rel)
        self.cppg_hist.append(cppg_val)

        # Record per-channel NIR-iPPG and SPG for ALL 4 laser channels
        ch = pkt.channel_id
        self.wl_by_ch[ch] = pkt.wavelength_nm
        if ch not in self.t_by_ch:
            self.t_by_ch[ch] = deque(maxlen=self.max_history)
            self.ippg_by_ch[ch] = deque(maxlen=self.max_history)
            self.spg_by_ch[ch] = deque(maxlen=self.max_history)
        self.t_by_ch[ch].append(t_rel)
        self.ippg_by_ch[ch].append(mean_intensity)
        self.spg_by_ch[ch].append(spg_val)

        if self.active_signal_channel is None:
            self.active_signal_channel = ch
        if ch == self.active_signal_channel:
            self.t_hist.append(t_rel)
            self.spg_hist.append(spg_val)
            self.ippg_hist.append(mean_intensity)

        self._sample_count += 1
        if self._sample_count % 16 == 0:
            self._last_stability = evaluate_hand_stability(self.ippg_by_ch, self.cppg_hist)
            if len(self.cppg_t_hist) >= 90:
                span = self.cppg_t_hist[-1] - self.cppg_t_hist[0]
                fs_c = (len(self.cppg_t_hist) - 1) / span if span > 0.5 else 60.0
                est = estimate_hr_bpm(np.asarray(self.cppg_hist), fs_c)
                if est > 35.0:
                    self._last_hr_bpm = est

        hr_display = pkt.hr if pkt.hr > 20.0 else self._last_hr_bpm
        is_stable, motion_score, stab_txt = self._last_stability

        return RealtimeMetrics(
            timestamp=pkt.timestamp,
            frame_id=pkt.frame_id,
            channel_id=pkt.channel_id,
            wavelength_nm=pkt.wavelength_nm,
            mean_intensity=mean_intensity,
            spatial_k=spatial_k,
            bfi=bfi_val,
            ippg_val=mean_intensity,
            spg_val=spg_val,
            cppg_ir=cppg_val,
            hr_bpm=hr_display,
            spo2=pkt.spo2,
            live_fps=live_fps,
            is_hand_stable=is_stable,
            stability_text=stab_txt,
            motion_score=motion_score,
            clip_pct=clip_pct,
            max_intensity=max_intensity,
            is_exposure_ok=is_exposure_ok,
            bfi_roi_map=bfi_map if compute_full_bfi else None,
        )

    def get_cppg_series(self, window_s: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
        """Return recent (t, cppg_ac) arrays for the top cPPG live plot."""
        if len(self.cppg_t_hist) < 4:
            empty = np.array([], dtype=np.float64)
            return empty, empty
        t = np.asarray(self.cppg_t_hist, dtype=np.float64)
        y = np.asarray(self.cppg_hist, dtype=np.float64)
        t_min = t[-1] - window_s
        mask = t >= t_min
        t_w = t[mask]
        y_w = y[mask]
        if len(y_w) >= 8:
            y_w = detrend(y_w)
        else:
            y_w = y_w - np.mean(y_w)
        return t_w, y_w

    def get_all_ippg_series(
        self,
        window_s: float = 10.0,
        normalize: bool = True,
    ) -> dict[int, tuple[int, np.ndarray, np.ndarray]]:
        """Return {ch_id: (wavelength_nm, t_arr, nir_ippg_arr)} for all 4 laser channels."""
        out: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
        for ch_id in sorted(self.t_by_ch.keys()):
            ts = self.t_by_ch[ch_id]
            ys = self.ippg_by_ch[ch_id]
            if len(ts) < 4:
                continue
            t = np.asarray(ts, dtype=np.float64)
            raw = np.asarray(ys, dtype=np.float64)
            mask = t >= (t[-1] - window_s)
            t_w = t[mask]
            raw_w = raw[mask]
            if len(raw_w) < 4:
                continue
            # Optical density (-log(I / I0)) matches NIR-iPPG convention
            i0 = float(np.mean(raw_w)) + 1e-9
            od = -np.log(np.maximum(raw_w / i0, 1e-6))
            sig = detrend(od) if len(od) >= 8 else od - np.mean(od)
            if normalize:
                std = float(np.std(sig))
                if std > 1e-9:
                    sig = sig / std
            out[ch_id] = (self.wl_by_ch.get(ch_id, 0), t_w, sig)
        return out

    def get_normalized_series(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Back-compat helper returning (t, spg_z, ippg_z, cppg_z) for primary channel."""
        if len(self.t_hist) < 4:
            empty = np.array([], dtype=np.float64)
            return empty, empty, empty, empty

        t = np.asarray(self.t_hist, dtype=np.float64)
        t = t - t[0]

        def _norm(vals: deque[float]) -> np.ndarray:
            arr = np.asarray(vals, dtype=np.float64)
            arr = detrend(arr) if len(arr) >= 8 else arr - np.mean(arr)
            std = float(np.std(arr))
            return arr / std if std > 1e-9 else arr

        t_c, y_c = self.get_cppg_series(window_s=60.0)
        c_interp = np.interp(np.asarray(self.t_hist, dtype=np.float64), t_c, y_c) if len(t_c) >= 2 else np.zeros_like(t)
        c_std = float(np.std(c_interp))
        if c_std > 1e-9:
            c_interp = c_interp / c_std

        return t, _norm(self.spg_hist), _norm(self.ippg_hist), c_interp
