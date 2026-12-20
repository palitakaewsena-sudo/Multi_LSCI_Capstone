"""2D Temporal LSCI, BFI, FPN Correction, and Wavelength Differencing engine."""

from __future__ import annotations

import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure Thai dataset/patient names render cleanly in exported PNG titles without missing-glyph warnings
plt.rcParams["font.sans-serif"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from dashboard.core.models import ChannelConfig, LsciBatchResult, LsciChannelResult
from dashboard.core.sources.replay_source import load_dark_std_map, scan_dataset_videos


def compute_temporal_lsci_from_video(
    video_path: Path,
    channel_id: int,
    wavelength_nm: int,
    dark_std_map: Optional[np.ndarray] = None,
    max_frames: int = 300,
    apply_fpn: bool = True,
    cancel_event: Optional[threading.Event] = None,
) -> LsciChannelResult:
    """Stream frames from a video and compute Mean, Temporal K, and BFI (1/K^2)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    sum_img: Optional[np.ndarray] = None
    sum_sq: Optional[np.ndarray] = None
    count = 0

    try:
        while count < max_frames:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("LSCI analysis cancelled by user.")
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            arr = gray.astype(np.float64)
            if sum_img is None:
                sum_img = np.zeros_like(arr, dtype=np.float64)
                sum_sq = np.zeros_like(arr, dtype=np.float64)
            sum_img += arr
            sum_sq += arr * arr
            count += 1
    finally:
        cap.release()

    if count < 2 or sum_img is None or sum_sq is None:
        raise RuntimeError(f"Insufficient frames ({count}) in {video_path.name}")

    mean_map = (sum_img / count).astype(np.float32)
    var_map = np.maximum((sum_sq / count) - (mean_map.astype(np.float64) ** 2), 0.0).astype(
        np.float32
    )

    fpn_used = False
    if apply_fpn and dark_std_map is not None:
        h = min(var_map.shape[0], dark_std_map.shape[0])
        w = min(var_map.shape[1], dark_std_map.shape[1])
        mean_map = mean_map[:h, :w]
        var_map = np.maximum(var_map[:h, :w] - (dark_std_map[:h, :w] ** 2), 0.0)
        fpn_used = True

    std_map = np.sqrt(var_map)
    k_map = std_map / (mean_map + 1e-8)

    bfi_map = np.zeros_like(k_map, dtype=np.float32)
    valid = (mean_map > 5.0) & (k_map > 1e-4)
    bfi_map[valid] = 1.0 / (k_map[valid] ** 2 + 1e-6)

    label = f"CH{channel_id} ({wavelength_nm} nm)"
    return LsciChannelResult(
        channel_id=channel_id,
        wavelength_nm=wavelength_nm,
        label=label,
        frame_count=count,
        fpn_corrected=fpn_used,
        mean_map=mean_map,
        k_map=k_map,
        bfi_map=bfi_map,
    )


def run_lsci_dataset_analysis(
    dataset_dir: str | Path,
    channels_cfg: list[ChannelConfig] | None = None,
    differencing_pairs: list[tuple[int, int]] | None = None,
    max_frames: int = 300,
    apply_fpn: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> LsciBatchResult:
    """Process all wavelength videos in parallel (4 workers) + compute wavelength differencing."""
    folder = Path(dataset_dir)
    videos, dark_paths, _ = scan_dataset_videos(folder, channels_cfg)
    if not videos:
        raise RuntimeError(f"No video files found in {folder}")

    results: dict[int, LsciChannelResult] = {}
    items = sorted(videos.items())
    total = len(items)

    if progress_cb:
        progress_cb(5, f"กำลังประมวลผล {total} ช่องสัญญาณพร้อมกัน...")

    def _run_channel(ch_id: int, wl: int, vpath: Path) -> tuple[int, LsciChannelResult]:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("LSCI analysis cancelled by user.")
        dmap = load_dark_std_map(dark_paths[ch_id]) if ch_id in dark_paths else None
        res = compute_temporal_lsci_from_video(
            video_path=vpath,
            channel_id=ch_id,
            wavelength_nm=wl,
            dark_std_map=dmap,
            max_frames=max_frames,
            apply_fpn=apply_fpn,
            cancel_event=cancel_event,
        )
        return ch_id, res

    done_count = 0
    with ThreadPoolExecutor(max_workers=min(4, max(1, total))) as pool:
        futures = {
            pool.submit(_run_channel, ch_id, wl, vpath): (ch_id, wl)
            for ch_id, (wl, vpath) in items
        }
        for fut in as_completed(futures):
            ch_id, wl = futures[fut]
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("LSCI analysis cancelled by user.")
            cid, res = fut.result()
            results[cid] = res
            done_count += 1
            if progress_cb:
                pct = 5 + int((done_count / max(total, 1)) * 80)
                progress_cb(pct, f"ประมวลผลเสร็จ CH{ch_id} ({wl} nm) [{done_count}/{total}]")

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("LSCI analysis cancelled by user.")

    if progress_cb:
        progress_cb(90, "Computing wavelength differencing maps...")

    # Wavelength differencing: normalized BFI (deep - shallow) + team raw K (K_deep - K_shallow)
    wl_to_res: dict[int, LsciChannelResult] = {r.wavelength_nm: r for r in results.values()}
    pairs = differencing_pairs or [(520, 787), (520, 1064), (787, 1064)]
    diff_maps: dict[str, np.ndarray] = {}
    diff_maps_k: dict[str, np.ndarray] = {}

    for wl_shallow, wl_deep in pairs:
        if wl_shallow in wl_to_res and wl_deep in wl_to_res:
            r_s = wl_to_res[wl_shallow]
            r_d = wl_to_res[wl_deep]
            h = min(r_s.bfi_map.shape[0], r_d.bfi_map.shape[0])
            w = min(r_s.bfi_map.shape[1], r_d.bfi_map.shape[1])
            s_bfi = r_s.bfi_map[:h, :w]
            d_bfi = r_d.bfi_map[:h, :w]
            # Robust normalization before subtraction so depths are comparable
            s_norm = s_bfi / (np.nanpercentile(s_bfi, 95) + 1e-6)
            d_norm = d_bfi / (np.nanpercentile(d_bfi, 95) + 1e-6)
            pair_key = f"{wl_deep}nm - {wl_shallow}nm"
            diff_maps[pair_key] = (d_norm - s_norm).astype(np.float32)
            diff_maps_k[pair_key] = (r_d.k_map[:h, :w] - r_s.k_map[:h, :w]).astype(np.float32)

    if progress_cb:
        progress_cb(100, "LSCI analysis complete.")

    return LsciBatchResult(
        dataset_dir=folder,
        channels=results,
        diff_maps=diff_maps,
        diff_maps_k=diff_maps_k,
    )


def export_lsci_results(
    batch: LsciBatchResult,
    output_root: str | Path,
    bfi_cmap: str = "inferno",
) -> Path:
    """Export publication-quality PNG maps, midline profile, CSV summary, and .npy arrays."""
    out_dir = Path(output_root) / batch.dataset_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[list] = []
    profile_series: list[tuple[str, np.ndarray]] = []

    for ch_id, res in sorted(batch.channels.items()):
        tag = f"CH{ch_id}_{res.wavelength_nm}nm"
        fpn_suffix = " (FPN Corrected)" if res.fpn_corrected else ""

        np.save(str(out_dir / f"{tag}_K_map.npy"), res.k_map)
        np.save(str(out_dir / f"{tag}_BFI_map.npy"), res.bfi_map)

        valid_bfi = res.bfi_map[res.bfi_map > 0]
        mean_bfi = float(np.mean(valid_bfi)) if valid_bfi.size > 0 else 0.0
        p95_bfi = float(np.nanpercentile(res.bfi_map, 95))
        p95_bfi = p95_bfi if np.isfinite(p95_bfi) and p95_bfi > 0 else 1.0
        summary_rows.append(
            [
                f"CH{ch_id}",
                res.wavelength_nm,
                res.frame_count,
                "Yes" if res.fpn_corrected else "No",
                round(float(np.mean(res.mean_map)), 3),
                round(float(np.mean(res.k_map)), 5),
                round(float(np.median(res.k_map)), 5),
                round(mean_bfi, 3),
                round(p95_bfi, 3),
            ]
        )

        mid_y = res.k_map.shape[0] // 2
        y0, y1 = max(0, mid_y - 5), min(res.k_map.shape[0], mid_y + 5)
        profile_series.append((res.label, np.mean(res.k_map[y0:y1, :], axis=0)))

        # K map
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        try:
            im = ax.imshow(res.k_map, cmap="gray", vmin=0.0, vmax=0.35)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Speckle Contrast (K)")
            ax.set_title(f"Temporal K Map - {tag}{fpn_suffix}", fontweight="bold")
            fig.tight_layout()
            fig.savefig(out_dir / f"{tag}_K_Map.png", dpi=250)
        finally:
            plt.close(fig)

        # BFI map (honors user-selected colormap)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        try:
            im = ax.imshow(res.bfi_map, cmap=bfi_cmap or "inferno", vmin=0.0, vmax=p95_bfi)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Blood Flow Index (1/K²)")
            ax.set_title(f"BFI Map - {tag}{fpn_suffix}", fontweight="bold")
            fig.tight_layout()
            fig.savefig(out_dir / f"{tag}_BFI_Map.png", dpi=250)
        finally:
            plt.close(fig)

    for name, dmap in batch.diff_maps.items():
        safe = name.replace(" ", "_").replace("-", "minus")
        lim = float(np.nanpercentile(np.abs(dmap), 98))
        if not np.isfinite(lim) or lim <= 0.0:
            lim = 1.0
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        try:
            im = ax.imshow(dmap, cmap="coolwarm", vmin=-lim, vmax=lim)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Normalized BFI Difference")
            ax.set_title(f"Wavelength Differencing ({name})", fontweight="bold")
            fig.tight_layout()
            fig.savefig(out_dir / f"Wavelength_Diff_{safe}.png", dpi=250)
        finally:
            plt.close(fig)

    # Horizontal Midline Profile comparison PNG
    if profile_series:
        fig, ax = plt.subplots(figsize=(9.0, 3.6))
        try:
            for label, prof in profile_series:
                ax.plot(np.arange(len(prof)), prof, lw=1.4, label=label)
            ax.set_title(f"Horizontal Midline Speckle Contrast (K) Profile — {batch.dataset_dir.name}", fontweight="bold")
            ax.set_xlabel("Horizontal Pixel X")
            ax.set_ylabel("Speckle Contrast (K)")
            ax.grid(alpha=0.3)
            ax.legend(ncol=min(4, len(profile_series)), fontsize=8.5)
            fig.tight_layout()
            fig.savefig(out_dir / "Horizontal_Midline_K_Profile.png", dpi=250)
        finally:
            plt.close(fig)

    # Quantitative summary CSV for reports/tables
    with (out_dir / "lsci_summary.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "Channel",
                "Wavelength_nm",
                "Frames",
                "FPN_Corrected",
                "Mean_Intensity",
                "Mean_K",
                "Median_K",
                "Mean_BFI",
                "P95_BFI",
            ]
        )
        wr.writerows(summary_rows)

    return out_dir
