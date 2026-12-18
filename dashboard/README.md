# MS-LSCI Clinical & Laboratory Console

A medical-grade PySide6 + PyQtGraph desktop workstation for the **Multi_LSCI_Capstone** project, designed around **ANSI/ISA-101**, **IEC 62366-1**, **AAMI HE75**, **IEC 60601-1-8**, and **IEC 60825-1** clinical instrument principles. Supports direct hardware control (`Thorlabs CS135MUN` + `Arduino Uno 120 Hz` + `MOD-PULSE`) and Offline Replay Mode with recorded 4-channel multispectral datasets.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r dashboard\requirements.txt
```

## Launch

```powershell
.\.venv\Scripts\python dashboard\run_dashboard.py
```

## Features

1. **Tab 1 — Live Acquisition & Pre-Recording Stability Console**
   - **Replay & Live Hardware Modes:** Plays 4-channel multispectral `.mkv` folders (`786 / 520 / 787 / 1064 nm`) with live dataset switching, or connects directly to `Thorlabs CS135MUN` via `Camera_SDK/dll/` (close ThorImageCAM first) + `Arduino_pulse_control/sync_120hz_8ms_exp/sync_120hz_8ms_exp.ino` (`0xAA 0x55` 8-byte binary packets @ 120 Hz, `CMD_CAM_OK/ERR` status LED).
   - **Optical Safety & Exposure Telemetry:** Unmistakable `REPLAY MODE` vs `LASER ACTIVE · 4-CH NIR` mode indicator, live ROI `Mean / Max / Clip %` exposure telemetry, Single / Quad 2×2 / Live BFI (`1/K²`) view toggles, and draggable `RectROI`.
   - **Pre-Recording Dual Vital Monitor:** Real-time `cPPG (a.u.)` with tabular `HR` & `SpO2` readouts + simultaneous 4-laser `NIR-iPPG (Z-score)` (overlay or 4-row stacked) and hand-stability indicator.
   - **PDPA/IRB Subject Metadata & Recording:** Supports `Subject ID` folder anonymization, measurement site/protocol metadata (`patient_info.json`), 120-frame Dark Frame FPN calibration, Unicode-safe PNG snapshots, background 4-channel `Split_video`, and lossless per-channel `FFV1` `.mkv` + `metadata.csv` + `pulse_data.csv` recording.

2. **Tab 2 — 2D LSCI & BFI Perfusion Mapping**
   - Computes Mean Intensity, Temporal Speckle Contrast ($K$), FPN-corrected BFI ($1/K^2$), Wavelength Differencing (`787 - 520`, `1064 - 520`, `1064 - 787 nm`) with calibrated Colorbars, and 4-wavelength Horizontal Midline $K$ Profiles.
   - Exports PNG maps (matching selected BFI colormap), midline profile figure, `lsci_summary.csv`, and `.npy` arrays to a user-chosen output folder.

3. **Tab 3 — SPG / NIR-iPPG / SQI Analysis Lab**
   - Supports optional live ROI sync from Tab 1, **Baseline** bandpass or **Advanced SQI Filter Sweep** (Butterworth orders 1–6 × Savitzky-Golay windows 5–41).
   - Displays Filtered Waveform Overlay, SQI Heatmap, FFT Spectrum, Averaged Beat Morphology, and Bland-Altman HR Agreement plots, with user-selectable export destination (`summary.json`, `.npy`, and report PNG).

## Verification

```powershell
.\.venv\Scripts\python -m unittest discover -s dashboard/tests -v
```
