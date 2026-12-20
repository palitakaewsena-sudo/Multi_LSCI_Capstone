"""SPG & NIR-iPPG Baseline + Advanced SQI Filter Sweep Analyzer."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, filtfilt, find_peaks, savgol_filter
from scipy.stats import pearsonr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure Thai dataset/patient names render cleanly in exported PNG titles without missing-glyph warnings
plt.rcParams["font.sans-serif"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from dashboard.core.sources.replay_source import _synthetic_cppg_sample, load_dark_std_map

SWEEP_ORDERS = [1, 2, 3, 4, 5, 6]
SWEEP_SG_WINDOWS = [5, 7, 9, 11, 15, 21, 31, 41]


@dataclass
class PulseAnalysisResult:
    modality: str  # "SPG" or "iPPG"
    mode: str  # "Baseline" or "SQI Advanced"
    video_name: str
    wavelength_label: str
    used_synthetic_cppg: bool
    fs_sig: float
    fs_cppg: float
    t_sig: np.ndarray
    t_cppg: np.ndarray
    sig_filtered: np.ndarray
    cppg_filtered: np.ndarray
    ref_hr_bpm: float
    est_hr_bpm: float
    hr_error_bpm: float
    snr_db: float
    pearson_r: float
    best_bw: int
    best_sg: int
    best_score: float
    passed_candidates: int
    total_candidates: int
    sqi_heatmap: np.ndarray  # shape (len(SWEEP_ORDERS), len(SWEEP_SG_WINDOWS))
    freqs_sig: np.ndarray
    mag_sig: np.ndarray
    freqs_cppg: np.ndarray
    mag_cppg: np.ndarray
    beat_phase: np.ndarray
    mean_beat_sig: np.ndarray
    std_beat_sig: np.ndarray
    mean_beat_cppg: np.ndarray
    ba_means: np.ndarray
    ba_diffs: np.ndarray
    ba_bias: float
    ba_loa_upper: float
    ba_loa_lower: float
    orders: list[int] = field(default_factory=lambda: list(SWEEP_ORDERS))
    sg_windows: list[int] = field(default_factory=lambda: list(SWEEP_SG_WINDOWS))


def _z_norm(arr: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(arr.astype(np.float64))
    std = float(np.std(a))
    return (a - float(np.mean(a))) / (std if std > 1e-12 else 1.0)


def _bandpass(data: np.ndarray, fs: float, low: float = 0.5, high: float = 5.0, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    lo = max(1e-4, low / nyq)
    hi = min(0.95, high / nyq)
    if lo >= hi or len(data) < 3 * (2 * order + 1):
        return detrend(data)
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, data)


def _compute_fft(sig: np.ndarray, fs: float, n_fft: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    win = np.hanning(n)
    nfft = max(n_fft, 1 << (n - 1).bit_length())
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mag = np.abs(np.fft.rfft(sig * win, n=nfft))
    return freqs, mag


def _find_hr_peak(mag: np.ndarray, freqs: np.ndarray) -> tuple[float, float]:
    mask = (freqs >= 0.7) & (freqs <= 3.0)
    if not np.any(mask):
        return 0.0, 0.0
    vf = freqs[mask]
    vm = mag[mask]
    idx = int(np.argmax(vm))
    f_peak = float(vf[idx])
    return f_peak * 60.0, f_peak


def _compute_snr_db(mag: np.ndarray, freqs: np.ndarray, f_peak: float, bw: float = 0.25) -> float:
    if f_peak <= 0.0:
        return -20.0
    p = mag ** 2
    sig_mask = (np.abs(freqs - f_peak) <= bw) | (np.abs(freqs - 2.0 * f_peak) <= bw)
    band_mask = (freqs >= 0.5) & (freqs <= 5.0)
    noise_mask = band_mask & (~sig_mask)
    p_sig = float(np.sum(p[sig_mask]))
    p_noise = float(np.sum(p[noise_mask])) + 1e-12
    return float(10.0 * np.log10((p_sig + 1e-12) / p_noise))


def extract_video_timeseries(
    video_path: Path,
    modality: str = "SPG",
    roi: Optional[tuple[int, int, int, int]] = None,
    dark_std_map: Optional[np.ndarray] = None,
    spatial_window: int = 7,
    max_frames: int = 900,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract raw 1D SPG or iPPG time series from video frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 1.0 or np.isnan(fps):
        fps = 30.0
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames, max_frames)

    vals: list[float] = []
    idx = 0
    ksize = (int(spatial_window), int(spatial_window))
    try:
        while idx < max_frames:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Pulse analysis cancelled by user.")
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            h, w = gray.shape[:2]
            if roi is None:
                x0, y0, rw, rh = int(w * 0.3), int(h * 0.3), max(16, int(w * 0.4)), max(16, int(h * 0.4))
            else:
                x0, y0, rw, rh = roi
                x0 = int(np.clip(x0, 0, max(0, w - 8)))
                y0 = int(np.clip(y0, 0, max(0, h - 8)))
                rw = int(np.clip(rw, 8, w - x0))
                rh = int(np.clip(rh, 8, h - y0))

            sub = gray[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)

            if modality.upper() == "IPPG":
                vals.append(float(np.mean(sub)))
            else:
                mean = cv2.boxFilter(
                    sub,
                    ddepth=cv2.CV_32F,
                    ksize=ksize,
                    normalize=True,
                    borderType=cv2.BORDER_REFLECT_101,
                )
                sq_mean = cv2.boxFilter(
                    sub * sub,
                    ddepth=cv2.CV_32F,
                    ksize=ksize,
                    normalize=True,
                    borderType=cv2.BORDER_REFLECT_101,
                )
                var = np.maximum(sq_mean - mean * mean, 0.0)
                if dark_std_map is not None and y0 + rh <= dark_std_map.shape[0] and x0 + rw <= dark_std_map.shape[1]:
                    dsub = dark_std_map[y0 : y0 + rh, x0 : x0 + rw]
                    var = np.maximum(var - dsub * dsub, 0.0)
                k = np.sqrt(var) / (mean + 1e-6)
                k_mean = float(np.mean(k))
                vals.append(1.0 / (k_mean * k_mean + 1e-6) if k_mean > 1e-5 else 0.0)

            idx += 1
            if progress_cb and idx % 20 == 0:
                progress_cb(int(min(idx / max(total, 1), 1.0) * 45), f"Reading frames ({idx}/{total})...")
    finally:
        cap.release()

    if len(vals) < 32:
        raise RuntimeError(f"Video too short ({len(vals)} frames) for pulse analysis.")

    arr = np.asarray(vals, dtype=np.float64)
    if modality.upper() == "IPPG":
        i0 = float(np.mean(arr)) + 1e-9
        arr = -np.log(np.maximum(arr / i0, 1e-6))

    t = np.arange(len(arr), dtype=np.float64) / fps
    return arr, t, fps


def load_or_synthesize_cppg(
    pulse_csv_path: Optional[Path],
    duration_s: float,
    target_fs: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Load real pulse_data.csv or synthesize a clean 72 BPM reference cPPG fallback."""
    if pulse_csv_path and pulse_csv_path.is_file():
        try:
            df = pd.read_csv(pulse_csv_path)
            ir_col = "IR" if "IR" in df.columns else ("ir" if "ir" in df.columns else None)
            if ir_col is not None and len(df) >= 32:
                ir = -df[ir_col].astype(float).to_numpy()
                if "Timestamp" in df.columns:
                    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
                    if ts.notna().all():
                        dt = (ts.iloc[-1] - ts.iloc[0]).total_seconds() / max(len(ts) - 1, 1)
                        fs = 1.0 / dt if dt > 1e-5 else target_fs
                    else:
                        fs = target_fs
                else:
                    fs = target_fs
                t = np.arange(len(ir), dtype=np.float64) / fs
                return ir, t, fs, False
        except Exception:
            pass

    n = max(64, int(duration_s * target_fs))
    t = np.arange(n, dtype=np.float64) / target_fs
    ir = np.array([-_synthetic_cppg_sample(float(ti), 72.0)[0] for ti in t], dtype=np.float64)
    return ir, t, target_fs, True


def _segment_averaged_morphology(
    sig: np.ndarray,
    fs: float,
    n_points: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Detect peaks and compute averaged normalized beat morphology + instantaneous BPM series."""
    z = _z_norm(sig)
    min_dist = max(4, int(fs * 0.45))
    peaks, _ = find_peaks(z, distance=min_dist, prominence=0.25)

    phase = np.linspace(0.0, 1.0, n_points)
    if len(peaks) < 3:
        return phase, np.zeros(n_points), np.zeros(n_points), np.array([], dtype=np.float64)

    beats = []
    inst_bpm = []
    for i in range(len(peaks) - 1):
        p0, p1 = int(peaks[i]), int(peaks[i + 1])
        ibi = (p1 - p0) / fs
        if 0.35 <= ibi <= 1.6:
            seg = z[p0:p1]
            resampled = np.interp(phase, np.linspace(0.0, 1.0, len(seg)), seg)
            beats.append(resampled)
            inst_bpm.append(60.0 / ibi)

    if not beats:
        return phase, np.zeros(n_points), np.zeros(n_points), np.array([], dtype=np.float64)

    mat = np.vstack(beats)
    return phase, np.mean(mat, axis=0), np.std(mat, axis=0), np.asarray(inst_bpm, dtype=np.float64)


def run_pulse_analysis(
    video_path: str | Path,
    modality: str = "SPG",
    mode: str = "SQI Advanced",
    pulse_csv_path: Optional[Path] = None,
    dark_frame_path: Optional[Path] = None,
    roi: Optional[tuple[int, int, int, int]] = None,
    bp_low: float = 0.5,
    bp_high: float = 5.0,
    baseline_order: int = 4,
    max_frames: int = 900,
    trim_start_s: float = 5.0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> PulseAnalysisResult:
    """Run Baseline or Advanced SQI Filter Sweep analysis on a video."""
    vpath = Path(video_path)
    dark_map = load_dark_std_map(dark_frame_path) if dark_frame_path else None

    raw_sig, t_sig, fs_sig = extract_video_timeseries(
        video_path=vpath,
        modality=modality,
        roi=roi,
        dark_std_map=dark_map,
        max_frames=max_frames,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )

    if progress_cb:
        progress_cb(50, "Loading reference cPPG...")

    duration_s = float(t_sig[-1]) if len(t_sig) > 1 else len(raw_sig) / fs_sig
    raw_cppg, t_cppg, fs_cppg, used_synth = load_or_synthesize_cppg(pulse_csv_path, duration_s)

    # Optionally trim initial transient (e.g. first 5 s as in team SPG/NIR-iPPG pipeline)
    # Only apply when clip is long enough (> trim_start_s + 5.0 s) so short recordings stay intact.
    if trim_start_s > 0.0 and len(t_sig) > 32 and (float(t_sig[-1]) - float(t_sig[0])) > (trim_start_s + 5.0):
        mask_s = t_sig >= float(trim_start_s)
        if int(np.sum(mask_s)) >= 32:
            raw_sig = raw_sig[mask_s]
            t_sig = t_sig[mask_s] - t_sig[mask_s][0]
        if len(t_cppg) > 32 and (float(t_cppg[-1]) - float(t_cppg[0])) > (trim_start_s + 5.0):
            mask_c = t_cppg >= float(trim_start_s)
            if int(np.sum(mask_c)) >= 32:
                raw_cppg = raw_cppg[mask_c]
                t_cppg = t_cppg[mask_c] - t_cppg[mask_c][0]

    cppg_filt = _z_norm(_bandpass(detrend(raw_cppg), fs_cppg, bp_low, bp_high, order=2))
    freqs_c, mag_c = _compute_fft(cppg_filt, fs_cppg)
    ref_hr_bpm, fpeak_c = _find_hr_peak(mag_c, freqs_c)

    sig_det = detrend(raw_sig)
    heatmap = np.full((len(SWEEP_ORDERS), len(SWEEP_SG_WINDOWS)), np.nan, dtype=np.float64)

    # Interpolate cPPG onto video timestamps for correlation
    cppg_on_sig = np.interp(t_sig, t_cppg, cppg_filt)

    def _eval_candidate(sig_cand: np.ndarray) -> tuple[bool, float, float, float, float]:
        z = _z_norm(sig_cand)
        f, m = _compute_fft(z, fs_sig)
        hr_bpm, f_pk = _find_hr_peak(m, f)
        snr = _compute_snr_db(m, f, f_pk)
        if float(np.std(z)) < 1e-12 or float(np.std(cppg_on_sig)) < 1e-12:
            r_val = 0.0
        else:
            try:
                r_val = float(abs(pearsonr(z, cppg_on_sig)[0]))
            except Exception:
                r_val = 0.0
        if np.isnan(r_val):
            r_val = 0.0
        hr_err = abs(hr_bpm - ref_hr_bpm) if ref_hr_bpm > 0 else 0.0
        gate_pass = (42.0 <= hr_bpm <= 180.0) and (snr > -6.0)
        # Composite SQI score (0..100 scale)
        snr_term = float(np.clip((snr + 10.0) / 25.0, 0.0, 1.0))
        hr_term = float(np.clip(1.0 - hr_err / 40.0, 0.0, 1.0))
        score = 100.0 * (0.45 * snr_term + 0.35 * hr_term + 0.20 * r_val)
        return gate_pass, score, hr_bpm, snr, r_val

    best_sig = _z_norm(_bandpass(sig_det, fs_sig, bp_low, bp_high, order=baseline_order))
    best_bw = baseline_order
    best_sg = 0
    best_score = -1.0
    best_hr = 0.0
    best_snr = -20.0
    best_r = 0.0
    passed_count = 0
    total_count = 1

    if mode == "Baseline":
        if progress_cb:
            progress_cb(75, "Running Baseline bandpass pipeline...")
        passed, score, hr_bpm, snr, r_val = _eval_candidate(best_sig)
        passed_count = 1 if passed else 0
        best_score, best_hr, best_snr, best_r = score, hr_bpm, snr, r_val
    else:
        total_count = len(SWEEP_ORDERS) * len(SWEEP_SG_WINDOWS)
        step = 0
        fallback_best = None
        for i, order in enumerate(SWEEP_ORDERS):
            for j, sg_w in enumerate(SWEEP_SG_WINDOWS):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Pulse analysis cancelled by user.")
                step += 1
                if progress_cb and step % 4 == 0:
                    pct = 50 + int((step / total_count) * 40)
                    progress_cb(pct, f"SQI Sweep: BW={order}, SG={sg_w} ({step}/{total_count})...")
                if sg_w >= len(sig_det):
                    continue
                try:
                    sg_sig = savgol_filter(sig_det, window_length=sg_w, polyorder=3)
                    cand = _bandpass(sg_sig, fs_sig, bp_low, bp_high, order=order)
                    passed, score, hr_bpm, snr, r_val = _eval_candidate(cand)
                    heatmap[i, j] = score
                    if passed:
                        passed_count += 1
                    item = (score, order, sg_w, _z_norm(cand), hr_bpm, snr, r_val)
                    if passed and score > best_score:
                        best_score, best_bw, best_sg, best_sig, best_hr, best_snr, best_r = item
                    if fallback_best is None or score > fallback_best[0]:
                        fallback_best = item
                except Exception:
                    continue

        if best_score < 0 and fallback_best is not None:
            best_score, best_bw, best_sg, best_sig, best_hr, best_snr, best_r = fallback_best

    if progress_cb:
        progress_cb(94, "Computing FFT, Morphology & Bland-Altman...")

    freqs_s, mag_s = _compute_fft(best_sig, fs_sig)
    phase, mean_beat_s, std_beat_s, bpm_s = _segment_averaged_morphology(best_sig, fs_sig)
    _, mean_beat_c, _, bpm_c = _segment_averaged_morphology(cppg_filt, fs_cppg)

    # Bland-Altman beat-by-beat HR comparison
    n_ba = min(len(bpm_s), len(bpm_c))
    if n_ba >= 3:
        s_arr = bpm_s[:n_ba]
        c_arr = bpm_c[:n_ba]
        ba_means = 0.5 * (s_arr + c_arr)
        ba_diffs = s_arr - c_arr
        ba_bias = float(np.mean(ba_diffs))
        ba_sd = float(np.std(ba_diffs, ddof=1))
        ba_up = ba_bias + 1.96 * ba_sd
        ba_lo = ba_bias - 1.96 * ba_sd
    else:
        ba_means = np.array([0.5 * (best_hr + ref_hr_bpm)], dtype=np.float64)
        ba_diffs = np.array([best_hr - ref_hr_bpm], dtype=np.float64)
        ba_bias = float(best_hr - ref_hr_bpm)
        ba_up = ba_bias
        ba_lo = ba_bias

    if progress_cb:
        progress_cb(100, "Pulse analysis complete.")

    return PulseAnalysisResult(
        modality=modality,
        mode=mode,
        video_name=vpath.name,
        wavelength_label=vpath.stem,
        used_synthetic_cppg=used_synth,
        fs_sig=fs_sig,
        fs_cppg=fs_cppg,
        t_sig=t_sig,
        t_cppg=t_cppg,
        sig_filtered=best_sig,
        cppg_filtered=cppg_filt,
        ref_hr_bpm=ref_hr_bpm,
        est_hr_bpm=best_hr,
        hr_error_bpm=abs(best_hr - ref_hr_bpm),
        snr_db=best_snr,
        pearson_r=best_r,
        best_bw=best_bw,
        best_sg=best_sg,
        best_score=max(best_score, 0.0),
        passed_candidates=passed_count,
        total_candidates=total_count,
        sqi_heatmap=heatmap,
        freqs_sig=freqs_s,
        mag_sig=mag_s,
        freqs_cppg=freqs_c,
        mag_cppg=mag_c,
        beat_phase=phase,
        mean_beat_sig=mean_beat_s,
        std_beat_sig=std_beat_s,
        mean_beat_cppg=mean_beat_c,
        ba_means=ba_means,
        ba_diffs=ba_diffs,
        ba_bias=ba_bias,
        ba_loa_upper=ba_up,
        ba_loa_lower=ba_lo,
    )


def export_pulse_results(res: PulseAnalysisResult, results_root: str | Path) -> Path:
    """Save JSON summary, NPY arrays, and multi-panel diagnostic figure."""
    sub = "spg" if res.modality.upper() == "SPG" else "ippg"
    out_dir = Path(results_root) / sub / res.wavelength_label
    out_dir.mkdir(parents=True, exist_ok=True)

    def _safe_round(val: float, digits: int) -> float | None:
        return round(float(val), digits) if np.isfinite(val) else None

    summary = {
        "modality": res.modality,
        "mode": res.mode,
        "video": res.video_name,
        "best_bw": res.best_bw,
        "best_sg": res.best_sg,
        "best_score": _safe_round(res.best_score, 3),
        "est_hr_bpm": _safe_round(res.est_hr_bpm, 2),
        "ref_hr_bpm": _safe_round(res.ref_hr_bpm, 2),
        "hr_error_bpm": _safe_round(res.hr_error_bpm, 2),
        "snr_db": _safe_round(res.snr_db, 2),
        "pearson_r": _safe_round(res.pearson_r, 4),
        "used_synthetic_cppg": res.used_synthetic_cppg,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    np.save(str(out_dir / f"{sub}_signal.npy"), res.sig_filtered)
    np.save(str(out_dir / "cppg_signal.npy"), res.cppg_filtered)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    try:
        axes[0, 0].plot(res.t_sig, res.sig_filtered, label=f"{res.modality} ({res.est_hr_bpm:.1f} BPM)", lw=1.2)
        axes[0, 0].plot(res.t_cppg, res.cppg_filtered, label=f"cPPG ({res.ref_hr_bpm:.1f} BPM)", lw=1.0, alpha=0.75)
        axes[0, 0].set_title("Filtered Waveform Overlay")
        axes[0, 0].set_xlabel("Time (s)")
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        f_mask = res.freqs_sig <= 5.0
        axes[0, 1].plot(res.freqs_sig[f_mask] * 60.0, res.mag_sig[f_mask], label=res.modality)
        fc_mask = res.freqs_cppg <= 5.0
        axes[0, 1].plot(res.freqs_cppg[fc_mask] * 60.0, res.mag_cppg[fc_mask], label="cPPG", alpha=0.7)
        axes[0, 1].set_title(f"FFT Spectrum (SNR: {res.snr_db:.1f} dB)")
        axes[0, 1].set_xlabel("Heart Rate (BPM)")
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        axes[1, 0].plot(res.beat_phase, res.mean_beat_sig, label=f"Mean {res.modality}", lw=2)
        axes[1, 0].fill_between(
            res.beat_phase,
            res.mean_beat_sig - res.std_beat_sig,
            res.mean_beat_sig + res.std_beat_sig,
            alpha=0.25,
        )
        axes[1, 0].plot(res.beat_phase, res.mean_beat_cppg, "--", label="Mean cPPG")
        axes[1, 0].set_title("Averaged Beat Morphology")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        axes[1, 1].scatter(res.ba_means, res.ba_diffs, alpha=0.8)
        axes[1, 1].axhline(res.ba_bias, color="tab:green", label=f"Bias: {res.ba_bias:.2f}")
        axes[1, 1].axhline(res.ba_loa_upper, color="tab:red", ls="--", label=f"+1.96SD: {res.ba_loa_upper:.2f}")
        axes[1, 1].axhline(res.ba_loa_lower, color="tab:red", ls="--", label=f"-1.96SD: {res.ba_loa_lower:.2f}")
        axes[1, 1].set_title("Bland-Altman Agreement (BPM)")
        axes[1, 1].set_xlabel("Mean HR (BPM)")
        axes[1, 1].set_ylabel("Difference (BPM)")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(alpha=0.3)

        fig.suptitle(
            f"{res.modality} {res.mode} — {res.video_name} (BW={res.best_bw}, SG={res.best_sg}, SQI={res.best_score:.1f})",
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"{sub}_analysis_report.png", dpi=250)
    finally:
        plt.close(fig)
    return out_dir
