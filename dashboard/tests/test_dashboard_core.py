"""Unit and integration tests for MS-LSCI Dashboard core engines, 4-laser NIR-iPPG, and UI."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dashboard.config_manager import REPO_ROOT, load_app_config, save_app_config
from dashboard.core.alarms import AlarmManager, AlarmPriority
from dashboard.core.models import FramePacket, PatientInfo
from dashboard.core.processing.lsci_mapper import export_lsci_results, run_lsci_dataset_analysis
from dashboard.core.processing.pulse_analyzer import run_pulse_analysis
from dashboard.core.processing.realtime_engine import (
    RealtimeMetricsEngine,
    compute_spatial_k_map,
)
from dashboard.core.processing.recorder import SessionRecorder, save_snapshot
from dashboard.core.processing.video_splitter import split_multiplexed_video
from dashboard.core.sources.arduino_sync import parse_arduino_packets


SAMPLE_DATASET = REPO_ROOT.parent / "MS-LSCI" / "Allfile" / "video_data" / "flowat1mm_3ms"


class TestArduinoBinaryProtocol(unittest.TestCase):
    def test_parse_valid_and_resync_packets(self):
        raw = bytearray(
            [
                0x00,
                0x12,
                0xFF,  # garbage prefix
                0xAA,
                0x55,
                0x01,
                0x02,
                2,
                140,
                74,
                98,
                0xAA,
                0x55,
                0x01,
                0x03,
                3,
                135,
                75,
                99,
                0xAA,
                0x55,
                0x01,  # partial trailing bytes
            ]
        )
        pkts = parse_arduino_packets(raw, now_fn=lambda: 1.0)
        self.assertEqual(len(pkts), 2)
        self.assertEqual(pkts[0].frame_id_16, 0x0102)
        self.assertEqual(pkts[0].channel_id, 2)
        self.assertEqual(pkts[0].hr, 74)
        self.assertEqual(pkts[1].channel_id, 3)
        self.assertEqual(len(raw), 3)


class TestFourLaserRealtimeAndRecorder(unittest.TestCase):
    def test_spatial_k_and_fpn_correction(self):
        rng = np.random.default_rng(42)
        img = rng.normal(loc=100.0, scale=15.0, size=(64, 64)).clip(0, 255).astype(np.float32)
        k_raw, bfi_raw = compute_spatial_k_map(img, window_size=7)
        self.assertAlmostEqual(float(np.mean(k_raw)), 0.15, delta=0.03)
        self.assertTrue(float(np.median(bfi_raw)) > 10.0)

        dark_std = np.full((64, 64), 10.0, dtype=np.float32)
        k_fpn, _ = compute_spatial_k_map(img, window_size=7, dark_std_map=dark_std)
        self.assertLess(float(np.mean(k_fpn)), float(np.mean(k_raw)))

    def test_4_laser_nir_ippg_stability_and_patient_recording(self):
        engine = RealtimeMetricsEngine(max_history=200)
        engine.set_roi(10, 10, 32, 32)
        rng = np.random.default_rng(7)
        wavelengths = {0: 786, 1: 520, 2: 787, 3: 1064}
        patient = PatientInfo(full_name="Test Subject", age=23, weight_kg=62.5, height_cm=172.0, notes="ปกติ")

        with tempfile.TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp, codec="MJPG", fps_per_channel=30.0)
            sdir = rec.start("unit_4ch_session", patient=patient)

            # Simulate 30 cycles x 4 lasers = 120 frames of a still hand
            for fid in range(120):
                ch = fid % 4
                base = 110.0 + 10.0 * ch + 0.8 * np.sin(fid * 0.15)
                img = rng.normal(loc=base, scale=2.0, size=(64, 64)).clip(0, 255).astype(np.uint8)
                pkt = FramePacket(
                    frame_id=fid,
                    timestamp=fid / 120.0,
                    channel_id=ch,
                    wavelength_nm=wavelengths[ch],
                    image=img,
                    ir=128.0 + 15.0 * np.sin(fid * 0.08),
                    hr=72.0,
                    spo2=98.0,
                )
                metrics = engine.process(pkt)
                rec.write_frame(pkt)
            rec.stop()

            self.assertTrue((sdir / "metadata.csv").is_file())
            self.assertTrue((sdir / "pulse_data.csv").is_file())
            self.assertTrue((sdir / "patient_info.json").is_file())
            saved_p = json.loads((sdir / "patient_info.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_p["full_name"], "Test Subject")
            self.assertEqual(rec.frame_count, 120)

        # Verify all 4 laser NIR-iPPG signals are populated simultaneously
        all_ippg = engine.get_all_ippg_series(window_s=10.0, normalize=True)
        self.assertEqual(sorted(all_ippg.keys()), [0, 1, 2, 3])
        self.assertEqual(all_ippg[1][0], 520)
        self.assertEqual(all_ippg[3][0], 1064)
        self.assertTrue(metrics.is_hand_stable)

        t_c, y_c = engine.get_cppg_series(window_s=10.0)
        self.assertEqual(len(t_c), 120)
        self.assertEqual(len(y_c), 120)

    def test_split_multiplexed_video_4_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vid_path = tmp_path / "recording.avi"
            wr = cv2.VideoWriter(
                str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 120.0, (48, 48), isColor=True
            )
            for i in range(16):
                frame = np.full((48, 48, 3), (i % 4) * 50 + 30, dtype=np.uint8)
                wr.write(frame)
            wr.release()

            outputs = split_multiplexed_video(vid_path, output_dir=tmp_path / "split", compressed=True)
            self.assertEqual(sorted(outputs.keys()), [0, 1, 2, 3])
            for p in outputs.values():
                self.assertTrue(p.is_file())


class TestRealDatasetPipelines(unittest.TestCase):
    @unittest.skipUnless(SAMPLE_DATASET.is_dir(), "Sample lab dataset not present")
    def test_lsci_mapper_and_pulse_sqi_on_real_video(self):
        cfg = load_app_config()
        batch = run_lsci_dataset_analysis(
            dataset_dir=SAMPLE_DATASET,
            channels_cfg=cfg.channels,
            differencing_pairs=cfg.differencing_pairs,
            max_frames=20,
            apply_fpn=True,
        )
        self.assertEqual(len(batch.channels), 4)
        self.assertGreaterEqual(len(batch.diff_maps), 3)
        self.assertTrue(batch.channels[3].fpn_corrected)

        vpath = SAMPLE_DATASET / "recording_CH3_1064nm.mkv"
        res = run_pulse_analysis(
            video_path=vpath,
            modality="SPG",
            mode="SQI Advanced",
            dark_frame_path=SAMPLE_DATASET / "dark_frame_CH3.npy",
            max_frames=120,
        )
        self.assertEqual(res.sqi_heatmap.shape, (6, 8))
        self.assertGreater(res.best_score, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = export_lsci_results(batch, tmp, bfi_cmap="turbo")
            self.assertTrue((out_dir / "lsci_summary.csv").is_file())
            self.assertTrue((out_dir / "Horizontal_Midline_K_Profile.png").is_file())


class TestThaiPathsPdpaAndConfig(unittest.TestCase):
    def test_thai_path_snapshot_and_pdpa_folder_and_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            thai_dir = Path(tmp) / "ทดสอบ_ธนาวุฒิ"
            img = np.full((32, 32), 128, dtype=np.uint8)
            snap = save_snapshot(img, thai_dir)
            self.assertTrue(snap.is_file())
            self.assertGreater(snap.stat().st_size, 50)

            p_anon = PatientInfo(
                subject_id="S01",
                full_name="ธนาวุฒิ ผิวขำ",
                anonymize_folder=True,
            )
            rec = SessionRecorder(tmp, codec="MJPG", fps_per_channel=30.0)
            sdir = rec.start(patient=p_anon)
            rec.stop()
            self.assertTrue(sdir.name.startswith("S01_"))
            self.assertNotIn("ธนาวุฒิ", sdir.name)

            cfg = load_app_config()
            cfg.camera.trigger_mode = "Software (Free Run)"
            cfg_path = Path(tmp) / "test_config.yaml"
            save_app_config(cfg, cfg_path)
            reloaded = load_app_config(cfg_path)
            self.assertEqual(reloaded.camera.trigger_mode, "Software (Free Run)")


class TestIecAlarmsAndSaturation(unittest.TestCase):
    def test_alarm_priority_sorting_and_ack(self):
        mgr = AlarmManager()
        mgr.set_condition("REPLAY", True, AlarmPriority.LOW, "Replay active")
        mgr.set_condition("MOTION", True, AlarmPriority.MEDIUM, "Hand moving")
        mgr.set_condition("SAT", True, AlarmPriority.HIGH, "Clipped > 5%")
        self.assertEqual(mgr.highest_active().code, "SAT")
        self.assertFalse(mgr.highest_active().acknowledged)

        acked = mgr.acknowledge_all()
        self.assertEqual(acked, 3)
        self.assertTrue(mgr.highest_active().acknowledged)

        mgr.set_condition("SAT", False)
        self.assertEqual(mgr.highest_active().code, "MOTION")
        self.assertGreaterEqual(len(mgr.event_log()), 4)

    def test_sensor_saturation_detection(self):
        engine = RealtimeMetricsEngine()
        engine.set_roi(0, 0, 32, 32)
        saturated_img = np.full((64, 64), 255, dtype=np.uint8)
        pkt = FramePacket(0, 0.0, 0, 786, saturated_img)
        m = engine.process(pkt)
        self.assertGreaterEqual(m.clip_pct, 99.0)
        self.assertFalse(m.is_exposure_ok)


class TestOffscreenGuiStartup(unittest.TestCase):
    def test_main_window_dual_theme_switching(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from dashboard.ui.main_window import MainWindow
        from dashboard.ui.theme import get_theme_mode, set_theme_mode

        app = QApplication.instance() or QApplication([])
        set_theme_mode("he75_dark", app=app)

        win = MainWindow()
        self.assertEqual(win.tabs.count(), 3)
        self.assertEqual(len(win.tab_live._ippg_curves), 4)
        self.assertEqual(get_theme_mode(), "he75_dark")

        win.switch_theme("isa101_light")
        self.assertEqual(get_theme_mode(), "isa101_light")
        win.switch_theme("he75_dark")
        self.assertEqual(get_theme_mode(), "he75_dark")
        win.close()


if __name__ == "__main__":
    unittest.main()
