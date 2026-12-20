"""Unit and integration tests for MS-LSCI Dashboard core engines, 4-laser NIR-iPPG, and UI."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from dashboard.config_manager import REPO_ROOT, load_app_config, save_app_config
from dashboard.core.alarms import AlarmManager, AlarmPriority
from dashboard.core.models import FramePacket, PatientInfo, max_safe_exposure_us
from dashboard.core.processing.lsci_mapper import export_lsci_results, run_lsci_dataset_analysis
from dashboard.core.processing.pulse_analyzer import run_pulse_analysis
from dashboard.core.processing.realtime_engine import (
    RealtimeMetricsEngine,
    compute_spatial_k_map,
)
from dashboard.core.processing.recorder import (
    RAW_MANIFEST_FILENAME,
    RAW_SPOOL_FILENAME,
    SessionRecorder,
    _FRAME_HDR,
    check_disk_space,
    compute_safe_queue_maxsize,
    save_snapshot,
    transcode_raw_session,
)
from dashboard.core.processing.video_splitter import split_multiplexed_video
from dashboard.core.sources.arduino_sync import (
    ArduinoSyncClient,
    SYNC_BYTE_1,
    SYNC_BYTE_2,
    parse_arduino_packets,
)
from dashboard.core.sources.base import FrameSource, active_retired_worker_count
from dashboard.core.sources.thorlabs_camera import ThorlabsArduinoSource, detect_arduino_sync_gap


SAMPLE_DATASET = REPO_ROOT.parent / "MS-LSCI" / "Allfile" / "video_data" / "flowat1mm_3ms"


def _has_sample_dataset() -> bool:
    try:
        return SAMPLE_DATASET.is_dir()
    except OSError:
        return False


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
    @unittest.skipUnless(_has_sample_dataset(), "Sample lab dataset not present")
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

        # Verify Tab 1 visibility pause on tab switch + health status bar + Cancel buttons
        self.assertTrue(win.tab_live._is_active_tab)
        win._select_page(1)
        self.assertFalse(win.tab_live._is_active_tab)
        win._select_page(0)
        self.assertTrue(win.tab_live._is_active_tab)
        self.assertIsNotNone(win.health_lbl)
        self.assertFalse(win.tab_lsci.cancel_btn.isVisible())
        self.assertFalse(win.tab_pulse.cancel_btn.isVisible())
        win.close()

    def test_low_res_preview_preserves_full_res_roi_and_snapshot(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from dashboard.ui.widgets.roi_viewport import RoiViewport, downsample_preview_image

        _app = QApplication.instance() or QApplication([])
        full_img = np.full((680, 520), 120, dtype=np.uint8)
        prev = downsample_preview_image(full_img)
        self.assertEqual(prev.shape, (340, 260))
        self.assertLessEqual(max(prev.shape), 360)

        big_img = np.full((1080, 1440), 90, dtype=np.uint8)
        prev_big = downsample_preview_image(big_img)
        self.assertLessEqual(max(prev_big.shape), 360)

        vp = RoiViewport()
        vp.update_frame(0, 786, full_img)
        vp.refresh_display()
        # Full-resolution frame preserved for Snapshots & ROI coordinates
        self.assertEqual(vp.get_current_image().shape, (680, 520))
        vp.set_view_mode("BFI")
        vp.set_recording_mode(True)
        vp.refresh_display()
        vp.set_recording_mode(False)
        vp.close()


class TestHighSpeed240FpsArchitecture(unittest.TestCase):
    def test_mailbox_sink_raw_spool_and_ffv1_transcode(self):
        class _DummySource(FrameSource):
            def start_stream(self): pass
            def stop_stream(self): pass
            def apply_camera_settings(self, settings): pass
            def capture_dark_frames(self, num_frames=30): pass

        src = _DummySource()
        received_sink: list[int] = []
        received_sig: list[int] = []
        src.frame_ready.connect(lambda p: received_sig.append(p.frame_id))
        src.set_frame_sink(lambda p: received_sink.append(p.frame_id))

        dummy_img = np.full((64, 64), 100, dtype=np.uint8)
        src._dispatch_frame(FramePacket(1, 0.0, 0, 786, dummy_img))
        self.assertEqual(received_sink, [1])
        self.assertEqual(received_sig, [])

        # Clearing sink restores backward-compatible frame_ready Qt signal
        src.set_frame_sink(None)
        src._dispatch_frame(FramePacket(2, 0.01, 0, 786, dummy_img))
        self.assertEqual(received_sig, [2])

        # Test async raw-spool + disk space check + FFV1 transcode + auto-cleanup
        with tempfile.TemporaryDirectory() as tmp:
            ok_disk, free_mb, req_mb = check_disk_space(tmp, width=64, height=64, target_fps=240, duration_s=1)
            self.assertGreater(free_mb, 0.0)
            self.assertGreater(req_mb, 0.0)
            self.assertTrue(ok_disk)

            rec = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0, queue_maxsize=600)
            sdir = rec.start("raw_240fps_test")
            wls = {0: 786, 1: 520, 2: 787, 3: 1064}
            for i in range(40):
                ch = i % 4
                img = np.full((64, 64), 60 + ch * 30, dtype=np.uint8)
                rec.write_frame(FramePacket(i, i / 240.0, ch, wls[ch], img, ir=120.0, hr=72.0, spo2=98.0))
            rec.stop()

            self.assertEqual(rec.written_frames, 40)
            self.assertEqual(rec.dropped_frames, 0)
            self.assertEqual(rec.queue_depth, 0)
            self.assertTrue((sdir / RAW_SPOOL_FILENAME).is_file())
            self.assertTrue((sdir / RAW_MANIFEST_FILENAME).is_file())

            # Verify pulse_data.csv timestamps parse cleanly via pd.to_datetime
            df = pd.read_csv(sdir / "pulse_data.csv")
            self.assertEqual(len(df), 40)
            self.assertTrue(pd.to_datetime(df["Timestamp"], errors="coerce").notna().all())

            # Transcode raw spool to 4 lossless .mkv videos and verify raw files removed
            outputs = transcode_raw_session(sdir, delete_raw_on_success=True)
            self.assertEqual(sorted(outputs.keys()), [0, 1, 2, 3])
            for ch_id, vpath in outputs.items():
                self.assertTrue(vpath.is_file())
                cap = cv2.VideoCapture(str(vpath))
                self.assertTrue(cap.isOpened())
                self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 10)
                cap.release()
            self.assertFalse((sdir / RAW_SPOOL_FILENAME).exists())
            self.assertFalse((sdir / RAW_MANIFEST_FILENAME).exists())

    def test_240fps_exposure_limits_arduino_sync_and_threadsafe_engine(self):
        p240, s240 = max_safe_exposure_us(240)
        self.assertAlmostEqual(p240, 4167, delta=2)
        self.assertAlmostEqual(s240, 3500, delta=50)

        p120, s120 = max_safe_exposure_us(120)
        self.assertAlmostEqual(p120, 8333, delta=2)
        self.assertGreaterEqual(s120, 6800)

        # Arduino sync gap & 16-bit wrap-around check
        self.assertFalse(detect_arduino_sync_gap(0xFFFF, 0x0000, 3, 0, 4)[0])
        self.assertTrue(detect_arduino_sync_gap(10, 12, 2, 3, 4)[0])  # skipped frame
        self.assertTrue(detect_arduino_sync_gap(10, 11, 2, 0, 4)[0])  # wrong channel order
        self.assertTrue(detect_arduino_sync_gap(10, 10, 2, 3, 4)[0])  # duplicate frame_id

        # Thread-safe concurrent fast-path ingestion + UI reader
        engine = RealtimeMetricsEngine(max_history=200)
        engine.set_roi(4, 4, 32, 32)
        errors: list[Exception] = []
        img = np.full((64, 64), 120, dtype=np.uint8)

        def _writer():
            try:
                for i in range(120):
                    pkt = FramePacket(i, i / 240.0, i % 4, 786, img, ir=128.0, hr=70.0, spo2=98.0)
                    engine.process(pkt, compute_spatial=False)
            except Exception as exc:
                errors.append(exc)

        def _reader():
            try:
                for _ in range(40):
                    engine.get_cppg_series(window_s=10.0)
                    engine.get_all_ippg_series(window_s=10.0)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_writer)
        t2 = threading.Thread(target=_reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [])

    @unittest.skipUnless(_has_sample_dataset(), "Sample lab dataset not present")
    def test_lsci_and_pulse_cancellation(self):
        ev = threading.Event()
        ev.set()
        with self.assertRaises(InterruptedError):
            run_lsci_dataset_analysis(SAMPLE_DATASET, max_frames=20, cancel_event=ev)
        with self.assertRaises(InterruptedError):
            run_pulse_analysis(
                SAMPLE_DATASET / "recording_CH3_1064nm.mkv",
                modality="SPG",
                mode="Baseline",
                max_frames=60,
                cancel_event=ev,
            )

    def test_disk_space_guard_no_source_leak_and_thai_path_spaces_transcode(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMessageBox

        from dashboard.ui.tab_live import LiveTab

        _app = QApplication.instance() or QApplication([])
        cfg = load_app_config()

        with tempfile.TemporaryDirectory() as tmp:
            thai_dir = Path(tmp) / "ทดสอบ ข้อมูล_คนไข้ 01"
            thai_dir.mkdir(parents=True, exist_ok=True)
            cfg.acquisition.output_dir = str(thai_dir)

            live = LiveTab(cfg)
            live.patient = PatientInfo(subject_id="S99", full_name="ธนาวุฒิ ทดสอบ")
            # Simulate insufficient disk space: must warn and must NOT start/leak _source
            with mock.patch("dashboard.core.processing.recorder.shutil.disk_usage") as m_du:
                m_du.return_value = shutil._ntuple_diskusage(
                    1000 * 1024 * 1024, 995 * 1024 * 1024, 5 * 1024 * 1024
                )
                with mock.patch.object(QMessageBox, "warning", return_value=QMessageBox.Ok) as m_warn:
                    live._on_start_record_clicked()
                    self.assertEqual(m_warn.call_count, 1)
            self.assertFalse(live.recorder.active)
            self.assertIsNone(live._source)

            # Verify Thai path with spaces records & transcodes to valid .mkv cleanly
            rec = SessionRecorder(thai_dir, codec="FFV1", fps_per_channel=60.0)
            sdir = rec.start(patient=PatientInfo(full_name="ธนาวุฒิ ทดสอบ 01", anonymize_folder=False))
            img = np.full((64, 64), 110, dtype=np.uint8)
            for i in range(16):
                ch = i % 4
                rec.write_frame(FramePacket(i, i / 240.0, ch, [786, 520, 787, 1064][ch], img, ir=120.0))
            rec.stop()
            outs = transcode_raw_session(sdir, delete_raw_on_success=True)
            self.assertEqual(sorted(outs.keys()), [0, 1, 2, 3])
            self.assertFalse((sdir / RAW_SPOOL_FILENAME).exists())

            # Verify shutdown(closing=True) while recording active flushes cleanly without spawning transcode
            live.storage_dir = thai_dir
            live.recorder.base_dir = thai_dir
            live.recorder.start("shutdown_flush_test")
            live.recorder.write_frame(FramePacket(0, 0.0, 0, 786, img))
            live.shutdown()
            self.assertFalse(live.recorder.active)
            self.assertFalse(live.has_active_transcode())
            live.close()

    def test_engine_max_points_and_concurrent_transcode_isolation(self):
        engine = RealtimeMetricsEngine(max_history=300)
        engine.set_roi(4, 4, 24, 24)
        img = np.full((48, 48), 100, dtype=np.uint8)
        for i in range(240):
            engine.process(
                FramePacket(i, i / 240.0, i % 4, [786, 520, 787, 1064][i % 4], img, ir=120.0 + (i % 7)),
                compute_spatial=False,
            )
        t_c, y_c = engine.get_cppg_series(window_s=10.0, max_points=60)
        self.assertLessEqual(len(t_c), 120)
        self.assertEqual(len(t_c), len(y_c))

        # Concurrent raw recording of session B while session A is transcoding
        with tempfile.TemporaryDirectory() as tmp:
            rec_a = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0)
            sdir_a = rec_a.start("sess_a")
            for i in range(40):
                rec_a.write_frame(FramePacket(i, i / 240.0, i % 4, [786, 520, 787, 1064][i % 4], img))
            rec_a.stop()

            outs_a: dict = {}
            tr_thread = threading.Thread(
                target=lambda: outs_a.update(transcode_raw_session(sdir_a, delete_raw_on_success=True))
            )
            tr_thread.start()

            rec_b = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0)
            sdir_b = rec_b.start("sess_b")
            for i in range(40):
                rec_b.write_frame(FramePacket(i, i / 240.0, i % 4, [786, 520, 787, 1064][i % 4], img))
            rec_b.stop()
            tr_thread.join(timeout=20.0)

            outs_b = transcode_raw_session(sdir_b, delete_raw_on_success=True)
            self.assertEqual(sorted(outs_a.keys()), [0, 1, 2, 3])
            self.assertEqual(sorted(outs_b.keys()), [0, 1, 2, 3])
            self.assertEqual(rec_b.dropped_frames, 0)

    def test_webcam_source_4ch_dispatch_and_ui_mode(self):
        import time as _time
        from PySide6.QtWidgets import QApplication
        from dashboard.core.sources.webcam_source import WebcamSource
        from dashboard.ui.main_window import MainWindow

        class _FakeWebcamCap:
            def __init__(self, _idx: int):
                self._open = True
                self._n = 0

            def isOpened(self) -> bool:
                return self._open

            def set(self, *_args) -> bool:
                return True

            def get(self, prop: int) -> float:
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 640.0
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 480.0
                return 30.0

            def read(self):
                self._n += 1
                img = np.full((120, 160, 3), 100 + (self._n % 40), dtype=np.uint8)
                _time.sleep(0.005)
                return True, img

            def release(self) -> None:
                self._open = False

        app = QApplication.instance() or QApplication([])
        received: list[FramePacket] = []
        src = WebcamSource(device_index=0, capture_factory=_FakeWebcamCap)
        src.set_frame_sink(received.append)
        src.start_stream()

        deadline = _time.perf_counter() + 2.0
        while len(received) < 12 and _time.perf_counter() < deadline:
            app.processEvents()
            _time.sleep(0.01)
        src.stop_stream()

        self.assertGreaterEqual(len(received), 8)
        self.assertEqual({p.channel_id for p in received[:8]}, {0, 1, 2, 3})
        self.assertEqual(received[0].image.ndim, 2)
        self.assertEqual(received[0].image.shape, (120, 160))

        # Verify UI mode switching & 1366x768 fit with Webcam Test option
        win = MainWindow()
        try:
            self.assertEqual(win.tab_live.source_mode_combo.count(), 3)
            win.tab_live.source_mode_combo.setCurrentIndex(2)
            app.processEvents()
            self.assertTrue(win.tab_live.webcam_combo.isVisibleTo(win.tab_live))
            self.assertFalse(win.tab_live.dataset_combo.isVisibleTo(win.tab_live))
            win.tab_live.viewport.set_stream_state("webcam")
            self.assertEqual(win.tab_live.viewport._badge_lbl.text(), "WEBCAM TEST")
            hint = win.minimumSizeHint()
            self.assertLessEqual(hint.width(), 1366)
            self.assertLessEqual(hint.height(), 768)
        finally:
            win.close()
            app.processEvents()


class TestChaosAndSurvivalHardening(unittest.TestCase):
    """Regression tests covering Worst-Case Chaos & Survival failure modes."""

    def test_arduino_handshake_fast_cancel_and_serial_disconnect(self):
        import time as _time

        class _SlowNeverReadySerial:
            def __init__(self, _p, _b, timeout=0.08, write_timeout=0.3):
                self.timeout = timeout
                self.closed = False

            def readline(self):
                _time.sleep(self.timeout)
                return b""

            def close(self):
                self.closed = True

        stop_ev = threading.Event()
        ard = ArduinoSyncClient(port="COM99", handshake_timeout_s=5.0, serial_factory=_SlowNeverReadySerial)
        threading.Timer(0.05, stop_ev.set).start()
        t0 = _time.perf_counter()
        with self.assertRaises(InterruptedError):
            ard.connect(stop_event=stop_ev)
        elapsed = _time.perf_counter() - t0
        self.assertLess(elapsed, 0.30)

        # Garbage bytes followed by SerialException must surface last_error cleanly without spinning
        class _FailSerial:
            def __init__(self, _p, _b, timeout=0.08, write_timeout=0.3):
                self._n = 0

            def readline(self):
                return b"READY\r\n"

            def reset_input_buffer(self):
                pass

            def write(self, _d):
                pass

            def flush(self):
                pass

            def read(self, _n=64):
                self._n += 1
                if self._n == 1:
                    return bytes([SYNC_BYTE_1, SYNC_BYTE_2, 0x00, 0x01, 0, 128, 72, 98])
                if self._n == 2:
                    return bytes([0xFF, 0x11, 0x22, 0x33, 0xAA, 0x00, 0x55, 0x99])
                raise OSError("Arduino USB unplugged")

            def close(self):
                pass

        err_seen: list[str] = []
        ard2 = ArduinoSyncClient(
            port="COM99",
            handshake_timeout_s=1.0,
            on_error=err_seen.append,
            serial_factory=_FailSerial,
        )
        ard2.connect()
        ard2.start_triggering()
        deadline = _time.perf_counter() + 1.0
        while ard2.last_error is None and _time.perf_counter() < deadline:
            _time.sleep(0.01)
        self.assertIsNotNone(ard2.last_error)
        self.assertEqual(len(err_seen), 1)
        ard2.close()

    def test_thorlabs_no_frame_timeout_and_nonblocking_hung_stop(self):
        import time as _time
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        cfg = load_app_config()
        cfg.camera.trigger_mode = "Software (Free Run)"

        class _NullCam:
            model = "CS135MUN-Sim"
            bit_depth = 8

            def __init__(self, sleep_s: float = 0.01):
                self._sleep_s = sleep_s

            def __enter__(self): return self
            def __exit__(self, *a): return False
            def arm(self, _n): pass
            def disarm(self): pass
            def issue_software_trigger(self): pass

            def get_pending_frame_or_null(self):
                _time.sleep(self._sleep_s)
                return None

        class _FakeSDK:
            def __init__(self, cam): self._cam = cam
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def discover_available_cameras(self): return ["SIM-1"]
            def open_camera(self, _s): return self._cam

        # (a) No-frame timeout must emit error_occurred
        errs: list[str] = []
        src = ThorlabsArduinoSource(
            cfg.camera,
            cfg.arduino,
            cfg.channels,
            target_fps=240,
            no_frame_timeout_s=0.25,
            sdk_factory=lambda: _FakeSDK(_NullCam(0.01)),
        )
        src.error_occurred.connect(errs.append)
        src.start_stream()
        deadline = _time.perf_counter() + 1.5
        while not errs and _time.perf_counter() < deadline:
            app.processEvents()
            _time.sleep(0.01)
        src.stop_stream()
        self.assertTrue(any("ไม่ส่งเฟรม" in e for e in errs))

        # (b) Hung SDK (0.8s sleep) must NOT block stop_stream() beyond ~0.35s
        src_hung = ThorlabsArduinoSource(
            cfg.camera,
            cfg.arduino,
            cfg.channels,
            target_fps=240,
            no_frame_timeout_s=5.0,
            stop_wait_ms=150,
            sdk_factory=lambda: _FakeSDK(_NullCam(0.8)),
        )
        src_hung.start_stream()
        _time.sleep(0.05)
        t0 = _time.perf_counter()
        src_hung.stop_stream()
        stop_s = _time.perf_counter() - t0
        self.assertLess(stop_s, 0.40)
        # Wait for retired worker to exit cleanly
        deadline = _time.perf_counter() + 1.5
        while active_retired_worker_count() > 0 and _time.perf_counter() < deadline:
            app.processEvents()
            _time.sleep(0.02)
        self.assertEqual(active_retired_worker_count(), 0)

    def test_recorder_ram_ceiling_slow_disk_overflow_and_crash_recovery(self):
        import time as _time

        # (1) RAM ceiling sizing for 1440x1080 sensor
        q_1440 = compute_safe_queue_maxsize(1440, 1080, max_buffer_mb=350.0, hard_cap=600)
        self.assertLessEqual(q_1440 * 1440 * 1080, 350 * 1024 * 1024)
        self.assertEqual(compute_safe_queue_maxsize(520, 680, max_buffer_mb=350.0, hard_cap=600), 600)

        # (2) Dynamic RAM ceiling & non-blocking request_stop() under slow disk
        orig_open = Path.open
        gate = threading.Event()

        class _SlowRaw:
            def __init__(self, f): self._f = f
            def write(self, d):
                gate.wait(timeout=0.6)
                return self._f.write(d)
            def flush(self): return self._f.flush()
            def close(self): return self._f.close()

        def _patched_open(self_p, mode="r", *a, **kw):
            f = orig_open(self_p, mode, *a, **kw)
            if self_p.name == RAW_SPOOL_FILENAME and "w" in mode:
                return _SlowRaw(f)
            return f

        with tempfile.TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0, queue_maxsize=600, max_buffer_mb=16.0)
            with mock.patch.object(Path, "open", _patched_open):
                rec.start("ram_ceiling_slow", frame_shape=(1080, 1440))
            big = np.full((1080, 1440), 90, dtype=np.uint8)
            t_wf0 = _time.perf_counter()
            for i in range(40):
                rec.write_frame(FramePacket(i, i / 240.0, i % 4, 786, big))
            wf_s = _time.perf_counter() - t_wf0
            self.assertLess(wf_s, 0.2)
            self.assertLessEqual(rec.queued_mb, 17.0)
            self.assertGreater(rec.dropped_frames, 15)

            t_req = _time.perf_counter()
            rec.request_stop()
            self.assertLess(_time.perf_counter() - t_req, 0.05)
            gate.set()
            self.assertTrue(rec.wait_stopped(timeout_s=5.0))

        # (3) Crash recovery: truncated header, truncated payload, and corrupt huge header
        wls = {0: 786, 1: 520, 2: 787, 3: 1064}
        h, w = 48, 48
        rec_bytes = _FRAME_HDR.size + h * w
        for name, trunc_fn in [
            ("trunc_hdr", lambda b: b[: 20 * rec_bytes + 5]),
            ("trunc_payload", lambda b: b[: 20 * rec_bytes + _FRAME_HDR.size + 400]),
            ("corrupt_huge", lambda b: b[: 20 * rec_bytes] + _FRAME_HDR.pack(99, 0, 786, 30000, 30000, 900_000_000)),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                rec = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0)
                sdir = rec.start(name)
                img = np.full((h, w), 100, dtype=np.uint8)
                for i in range(24):
                    ch = i % 4
                    rec.write_frame(FramePacket(i, i / 240.0, ch, wls[ch], img))
                rec.stop()
                raw_p = sdir / RAW_SPOOL_FILENAME
                raw_p.write_bytes(trunc_fn(raw_p.read_bytes()))
                outs = transcode_raw_session(sdir, delete_raw_on_success=True)
                self.assertEqual(sorted(outs.keys()), [0, 1, 2, 3])
                total = 0
                for vp in outs.values():
                    cap = cv2.VideoCapture(str(vp))
                    total += int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.release()
                self.assertEqual(total, 20)


class TestHardwareFrameSyncTrack2(unittest.TestCase):
    """Track 2: Deterministic hardware frame_count <-> Arduino frame_id_16 sync & CH0 alignment."""

    def test_arduino_frame_id_16_lookup_and_wraparound(self):
        from dashboard.core.sources.arduino_sync import ArduinoPacket, ArduinoSyncClient

        client = ArduinoSyncClient()
        # Inject packets spanning 16-bit wrap-around: 65534, 0, 1, 2 (65535 missing)
        pkts = [
            ArduinoPacket(frame_id_16=65534, channel_id=1, ir=10, hr=70, spo2=98, timestamp=1.0),
            ArduinoPacket(frame_id_16=0, channel_id=3, ir=12, hr=71, spo2=98, timestamp=1.01),
            ArduinoPacket(frame_id_16=1, channel_id=0, ir=13, hr=72, spo2=99, timestamp=1.02),
            ArduinoPacket(frame_id_16=2, channel_id=1, ir=14, hr=73, spo2=99, timestamp=1.03),
        ]
        client.push_packets_for_test(pkts)

        # Missing frame 65535 must return None WITHOUT consuming 0, 1, or 2
        self.assertIsNone(client.pop_packet_by_frame_id(65535))

        p0 = client.pop_packet_by_frame_id(0)
        self.assertIsNotNone(p0)
        self.assertEqual(p0.channel_id, 3)

        # Popping 1 succeeds and evicts stale older entry 65534 across wrap-around
        p1 = client.pop_packet_by_frame_id(1)
        self.assertIsNotNone(p1)
        self.assertEqual(p1.channel_id, 0)
        self.assertIsNone(client.pop_packet_by_frame_id(65534))

        p2 = client.pop_packet_by_frame_id(2)
        self.assertIsNotNone(p2)
        self.assertEqual(p2.channel_id, 1)

    def test_thorlabs_midstream_camera_drop_and_missing_arduino_packet_zero_channel_swap(self):
        import time as _time
        from PySide6.QtCore import QCoreApplication
        from dashboard.core.models import ArduinoSettings, CameraSettings, ChannelConfig
        from dashboard.core.sources.arduino_sync import ArduinoPacket, ArduinoSyncClient
        from dashboard.core.sources.thorlabs_camera import ThorlabsArduinoSource

        app = QCoreApplication.instance() or QCoreApplication([])

        class _FakeFrame:
            def __init__(self, fc: int, ts_ns: int):
                self.frame_count = fc
                self.time_stamp_relative_ns_or_null = ts_ns
                self.image_buffer = np.full((32, 32), fc * 10, dtype=np.uint8)

        # Camera delivers frames 1, 2, 3, [4 DROPPED], 5, 6, 7
        cam_frames = [
            _FakeFrame(1, 1_000_000_000),
            _FakeFrame(2, 1_004_166_667),
            _FakeFrame(3, 1_008_333_334),
            _FakeFrame(5, 1_016_666_668),
            _FakeFrame(6, 1_020_833_335),
            _FakeFrame(7, 1_025_000_002),
        ]

        class _FakeCam:
            model = "CS135MUN"
            bit_depth = 8
            sensor_width_pixels = 1280
            sensor_height_pixels = 1024
            def __init__(self):
                self._idx = 0
                self._armed = False
                self._started = False
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def arm(self, _n): self._armed = True
            def disarm(self): self._armed = False
            def get_pending_frame_or_null(self):
                # During pre-trigger flush return None; deliver frames after Arduino starts
                if not self._started or self._idx >= len(cam_frames):
                    _time.sleep(0.005)
                    return None
                fr = cam_frames[self._idx]
                self._idx += 1
                return fr

        fake_cam = _FakeCam()

        class _FakeSDK:
            def __enter__(self): return self
            def __exit__(self, *a): pass
            def discover_available_cameras(self): return ["34221"]
            def open_camera(self, _sn): return fake_cam

        # Arduino sends packets 1, 2, 3, 4, 5, [6 MISSING], 7
        class _FakeArduino(ArduinoSyncClient):
            def connect(self, stop_event=None):
                self.connected_port = "COM_TEST"
                return "COM_TEST"
            def send_camera_status(self, ok): pass
            def start_triggering(self):
                self.flush_buffers()
                self.push_packets_for_test([
                    ArduinoPacket(1, 0, 100, 72, 98, 0.01),
                    ArduinoPacket(2, 1, 101, 72, 98, 0.02),
                    ArduinoPacket(3, 2, 102, 72, 98, 0.03),
                    ArduinoPacket(4, 3, 103, 72, 98, 0.04),
                    ArduinoPacket(5, 0, 104, 72, 98, 0.05),
                    # Frame 6 serial packet intentionally missing!
                    ArduinoPacket(7, 2, 106, 72, 98, 0.07),
                ])
                fake_cam._started = True
            def close(self): pass

        channels = [ChannelConfig(0, 786), ChannelConfig(1, 520), ChannelConfig(2, 787), ChannelConfig(3, 1064)]
        src = ThorlabsArduinoSource(
            CameraSettings(trigger_mode="Hardware (Arduino 120 Hz)"),
            ArduinoSettings(port="COM_TEST"),
            channels,
            target_fps=240,
            no_frame_timeout_s=2.0,
            sdk_factory=_FakeSDK,
            arduino_factory=lambda **kw: _FakeArduino(**kw),
        )
        received = []
        src.set_frame_sink(received.append)
        src.start_stream()

        t0 = _time.perf_counter()
        while len(received) < 6 and (_time.perf_counter() - t0) < 3.0:
            app.processEvents()
            _time.sleep(0.01)
        src.stop_stream()

        self.assertEqual(len(received), 6)
        # Zero channel swap across both camera drop (frame 4) and missing serial packet (frame 6)!
        got_pairs = [(p.frame_id, p.channel_id) for p in received]
        self.assertEqual(got_pairs, [(1, 0), (2, 1), (3, 2), (5, 0), (6, 1), (7, 2)])
        # Hardware nanosecond timestamps converted relative to first frame
        self.assertAlmostEqual(received[0].timestamp, 0.0, places=6)
        self.assertAlmostEqual(received[1].timestamp, 0.004166667, places=5)

        stats = src.get_sync_stats()
        self.assertEqual(stats["dropped_camera_frames"], 1)
        self.assertEqual(stats["sync_matched_frames"], 5)
        self.assertEqual(stats["sync_fallback_frames"], 1)

    def test_recorder_align_to_ch0_and_save_sync_stats(self):
        import json
        from dashboard.core.processing.recorder import SessionRecorder

        wls = {0: 786, 1: 520, 2: 787, 3: 1064}
        img = np.full((32, 32), 80, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp, codec="FFV1", fps_per_channel=60.0)
            sdir = rec.start("align_ch0_test", align_to_ch0=True)
            # Start mid-cycle: CH2, CH3 should be skipped; CH0..CH3 recorded
            seq = [2, 3, 0, 1, 2, 3]
            for i, ch in enumerate(seq):
                rec.write_frame(FramePacket(i + 1, i / 240.0, ch, wls[ch], img))
            rec.save_sync_stats({
                "dropped_camera_frames": 1,
                "sync_matched_frames": 5,
                "sync_fallback_frames": 1,
                "sync_mismatch_count": 0,
            })
            rec.stop()

            self.assertEqual(rec.skipped_pre_ch0_frames, 2)
            self.assertEqual(rec.written_frames, 4)
            stats_path = sdir / "sync_stats.json"
            self.assertTrue(stats_path.is_file())
            saved = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertTrue(saved["aligned_start_ch0"])
            self.assertEqual(saved["skipped_pre_ch0_frames"], 2)
            self.assertEqual(saved["dropped_camera_frames"], 1)

    def test_hardware_check_bench_report_pass_and_warn(self):
        """Verify dashboard/hardware_check.py audits FPS, sync stats, and per-channel light levels."""
        import struct
        import time
        from dashboard.core.sources.arduino_sync import ArduinoSyncClient, parse_arduino_packets
        from dashboard.hardware_check import run_hardware_check

        ard_box = [None]

        class _MockFrame:
            def __init__(self, img, fc, ts_ns):
                self.image_buffer = img
                self.frame_count = fc
                self.time_stamp_relative_ns_or_null = ts_ns

        class _MockCam:
            def __init__(self, dark_ch3=False):
                self.model = "CS135MUN"
                self.bit_depth = 10
                self.usb_port_type = 2
                self.sensor_width_pixels = 1280
                self.sensor_height_pixels = 1024
                self.exposure_time_us = 6000
                self.gain = 0
                self.image_poll_timeout_ms = 250
                self.frames_per_trigger_zero_for_unlimited = 1
                self.dark_ch3 = dark_ch3
                self._fc = 0
                self._t0 = time.perf_counter_ns()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def arm(self, _n):
                pass

            def disarm(self):
                pass

            def issue_software_trigger(self):
                pass

            def get_pending_frame_or_null(self):
                time.sleep(0.004)
                self._fc += 1
                ch = (self._fc - 1) % 4
                ard = ard_box[0]
                if ard is not None:
                    pkt_b = bytearray(struct.pack(">BBHBBBB", 0xAA, 0x55, self._fc & 0xFFFF, ch, 115, 72, 98))
                    pkts = parse_arduino_packets(pkt_b)
                    if pkts:
                        ard.push_packets_for_test(pkts)
                val = 8 if (self.dark_ch3 and ch == 3) else 400  # 10-bit: 8>>2=2 (dark), 400>>2=100 (normal)
                img = np.full((64, 64), val, dtype=np.uint16)
                return _MockFrame(img, self._fc, time.perf_counter_ns() - self._t0)

        def _make_sdk(dark_ch3=False):
            class _SDK:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def discover_available_cameras(self):
                    return ["34221"]

                def open_camera(self, _serial):
                    return _MockCam(dark_ch3=dark_ch3)

            return _SDK

        def _make_ard(**kw):
            c = ArduinoSyncClient(**kw)
            c.connect = lambda stop_event=None: (ard_box.__setitem__(0, c) or "COM_MOCK")
            c.send_camera_status = lambda ok: None
            c.start_triggering = lambda: None
            c.stop_triggering = lambda: None
            c.close = lambda: None
            return c

        rep_ok = run_hardware_check(
            port="COM_MOCK",
            exposure_us=6000,
            gain=0,
            roi_w=64,
            roi_h=64,
            duration_s=0.6,
            sdk_factory=_make_sdk(dark_ch3=False),
            arduino_factory=_make_ard,
        )
        self.assertEqual(
            rep_ok.overall_status,
            "PASS",
            f"errs={rep_ok.errors}, frames={rep_ok.total_frames}, sync={rep_ok.sync_stats}, ch={[(k, v.frames, v.mean_intensity) for k, v in rep_ok.channels.items()]}",
        )
        self.assertGreater(rep_ok.total_frames, 40)
        self.assertEqual(rep_ok.sync_stats.get("dropped_camera_frames", 0), 0)
        self.assertGreater(rep_ok.sync_stats.get("sync_matched_frames", 0), 40)
        self.assertGreater(rep_ok.pulse_samples, 0)
        for ch_id in range(4):
            self.assertGreater(rep_ok.channels[ch_id].frames, 5)
            self.assertEqual(rep_ok.channels[ch_id].status_text(), "ปกติ (พร้อมวัด)")

        rep_warn = run_hardware_check(
            port="COM_MOCK",
            exposure_us=6000,
            gain=0,
            roi_w=64,
            roi_h=64,
            duration_s=0.5,
            sdk_factory=_make_sdk(dark_ch3=True),
            arduino_factory=_make_ard,
        )
        self.assertEqual(rep_warn.overall_status, "WARN")
        self.assertIn("มืดมาก", rep_warn.channels[3].status_text())

    def test_preproduction_fixes_measured_fps_fixed_bitshift_config_and_diff_k(self):
        """Verify measured FPS in manifest/.mkv, deterministic uint16 shift, gain clamp, raw K diff, and 5s trim."""
        import json
        from dashboard.config_manager import load_app_config
        from dashboard.core.models import ChannelConfig
        from dashboard.core.processing.lsci_mapper import run_lsci_dataset_analysis
        from dashboard.core.processing.pulse_analyzer import run_pulse_analysis
        from dashboard.core.processing.recorder import SessionRecorder, transcode_raw_session

        # 1. Config gain is clamped into 0..3 and dashboard/config.yaml loads cleanly
        cfg = load_app_config()
        self.assertGreaterEqual(cfg.camera.gain, 0)
        self.assertLessEqual(cfg.camera.gain, 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # 2. Recorder: uint16 10-bit frames keep linear brightness ratio (no per-frame NORM_MINMAX)
            #    and measured_fps_per_channel (~25 fps/ch) overrides configured 30 fps/ch.
            rec = SessionRecorder(output_dir=tmp, codec="FFV1", fps_per_channel=30.0)
            sdir = rec.start(session_name="preprod_test", frame_shape=(32, 32), align_to_ch0=True)
            rng = np.random.default_rng(7)
            dt_total = 1.0 / 100.0  # 100 Hz total -> 25 fps per channel
            for i in range(80):
                ch = i % 4
                wl = [786, 520, 787, 1064][ch]
                # CH0 brighter (~600 in 10-bit -> ~150 in 8-bit), CH1 dimmer (~200 -> ~50)
                base_val = 600 if ch == 0 else (200 if ch == 1 else 400)
                noise = rng.integers(-16, 17, size=(32, 32), dtype=np.int32)
                img10 = np.clip(base_val + noise, 0, 1023).astype(np.uint16)
                rec.write_frame(
                    FramePacket(
                        frame_id=i,
                        timestamp=i * dt_total,
                        channel_id=ch,
                        wavelength_nm=wl,
                        image=img10,
                    )
                )
            rec.stop()

            manifest = json.loads((sdir / "raw_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("measured_fps_per_channel", manifest)
            self.assertAlmostEqual(float(manifest["measured_fps_per_channel"]), 25.0, delta=1.5)

            outputs = transcode_raw_session(sdir, delete_raw_on_success=True)
            self.assertEqual(len(outputs), 4)

            # Verify CH0 vs CH1 brightness ratio preserved (not stretched to 0..255 per frame)
            cap0 = cv2.VideoCapture(str(outputs[0]))
            fps0 = float(cap0.get(cv2.CAP_PROP_FPS))
            ok0, f0 = cap0.read()
            cap0.release()
            cap1 = cv2.VideoCapture(str(outputs[1]))
            ok1, f1 = cap1.read()
            cap1.release()
            self.assertTrue(ok0 and ok1)
            self.assertAlmostEqual(fps0, 25.0, delta=1.5)
            mean0 = float(np.mean(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY) if f0.ndim == 3 else f0))
            mean1 = float(np.mean(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY) if f1.ndim == 3 else f1))
            self.assertGreater(mean0, 120.0)
            self.assertLess(mean1, 75.0)

            # 3. LSCI mapper produces both normalized BFI diff_maps and team raw K diff_maps_k
            batch = run_lsci_dataset_analysis(
                dataset_dir=sdir,
                channels_cfg=[
                    ChannelConfig(0, 786),
                    ChannelConfig(1, 520),
                    ChannelConfig(2, 787),
                    ChannelConfig(3, 1064),
                ],
                max_frames=20,
                apply_fpn=False,
            )
            self.assertIn("787nm - 520nm", batch.diff_maps)
            self.assertIn("787nm - 520nm", batch.diff_maps_k)
            self.assertEqual(batch.diff_maps["787nm - 520nm"].shape, batch.diff_maps_k["787nm - 520nm"].shape)

            # 4. Pulse analyzer trims first 5s on a 15s clip (450 frames @ 30 fps)
            v_long = tmp / "long_clip.avi"
            vw = cv2.VideoWriter(str(v_long), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (32, 32), isColor=False)
            for k in range(450):
                val = int(120 + 15 * np.sin(2.0 * np.pi * 1.2 * (k / 30.0)))
                vw.write(np.full((32, 32), val, dtype=np.uint8))
            vw.release()
            res_trim = run_pulse_analysis(
                video_path=v_long,
                modality="iPPG",
                mode="Baseline",
                bp_low=0.7,
                bp_high=3.0,
                max_frames=450,
                trim_start_s=5.0,
            )
            res_full = run_pulse_analysis(
                video_path=v_long,
                modality="iPPG",
                mode="Baseline",
                bp_low=0.7,
                bp_high=3.0,
                max_frames=450,
                trim_start_s=0.0,
            )
            self.assertLess(len(res_trim.t_sig), len(res_full.t_sig) - 100)

    def test_runtime_stability_guards_gc_pacing_and_ui_tick_isolation(self):
        """Verify GC pacing guard, UI tick profiler, crash-isolated UI tick, and zero-alloc fast path."""
        import gc
        from dashboard.core.runtime_guard import (
            RecordingGcGuard,
            UiTickProfiler,
            install_runtime_guards,
            shutdown_runtime_guards,
        )

        # 1. Runtime guards install idempotently into a temp log dir and release handles cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                log_dir = install_runtime_guards(Path(tmpdir))
                self.assertTrue(log_dir.is_dir())
            finally:
                shutdown_runtime_guards()

        # 2. RecordingGcGuard pauses cyclic GC cleanly and restores it
        was_enabled = gc.isenabled()
        gc.enable()
        guard = RecordingGcGuard()
        try:
            guard.pause_for_recording()
            self.assertTrue(guard.is_paused)
            self.assertFalse(gc.isenabled())
            guard.resume_after_recording(run_collect=False)
            self.assertFalse(guard.is_paused)
            self.assertTrue(gc.isenabled())
        finally:
            if was_enabled:
                gc.enable()
            else:
                gc.disable()

        # 3. UiTickProfiler computes p50/p95/max and jank_count
        prof = UiTickProfiler(maxlen=50, jank_threshold_ms=20.0)
        for v in (1.5, 2.0, 2.5, 3.0, 25.0):
            prof.record(v)
        st = prof.stats()
        self.assertEqual(int(st["ticks"]), 5)
        self.assertEqual(int(st["jank_count"]), 1)
        self.assertAlmostEqual(st["max_ms"], 25.0, places=2)

        # 4. RealtimeMetricsEngine fast-path (non-saturated frame skips boolean mask allocation)
        eng = RealtimeMetricsEngine()
        img = np.full((64, 64), 120, dtype=np.uint8)
        m = eng.process(FramePacket(frame_id=1, timestamp=0.01, channel_id=0, wavelength_nm=786, image=img), compute_spatial=False)
        self.assertAlmostEqual(m.mean_intensity, 120.0, places=1)
        self.assertAlmostEqual(m.max_intensity, 120.0, places=1)
        self.assertEqual(m.clip_pct, 0.0)

    def test_bug_hunt_edge_cases_nan_deleted_qthread_empty_fft_and_kpi_unit(self):
        """Regression tests for full-codebase bug hunt fixes."""
        import json
        import matplotlib.pyplot as plt
        from PySide6.QtWidgets import QApplication
        from dashboard.core.models import LsciBatchResult, LsciChannelResult
        from dashboard.core.processing.lsci_mapper import export_lsci_results
        from dashboard.core.processing.pulse_analyzer import (
            PulseAnalysisResult,
            export_pulse_results,
        )
        from dashboard.core.processing.video_splitter import split_multiplexed_video
        from dashboard.core.sources.replay_source import ReplaySource
        from dashboard.ui.tab_lsci import LsciTab
        from dashboard.ui.tab_pulse import PulseTab
        from dashboard.ui.widgets.kpi_card import KpiCard

        app = QApplication.instance() or QApplication([])

        # 1. Deleted C++ QThread RuntimeError guard in LsciTab and PulseTab
        class _DeletedThread:
            def isRunning(self):
                raise RuntimeError("Internal C++ object already deleted.")

        self.assertFalse(LsciTab._is_thread_running(_DeletedThread()))
        self.assertFalse(PulseTab._is_thread_running(_DeletedThread()))

        # 2. ReplaySource CSV NaN / invalid cell sanitization
        self.assertEqual(ReplaySource._safe_float(float("nan"), 72.0), 72.0)
        self.assertEqual(ReplaySource._safe_float(float("inf"), 98.0), 98.0)
        self.assertEqual(ReplaySource._safe_float("bad", 128.0), 128.0)
        self.assertAlmostEqual(ReplaySource._safe_float("75.5", 72.0), 75.5)

        # 3. video_splitter guards against 0x0 frame dimensions cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy_vid = Path(tmpdir) / "empty.mkv"
            dummy_vid.write_bytes(b"not a real video")
            fake_cap = mock.MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_COUNT: float("nan"),
                cv2.CAP_PROP_FPS: float("nan"),
                cv2.CAP_PROP_FRAME_WIDTH: 0,
                cv2.CAP_PROP_FRAME_HEIGHT: 0,
            }.get(prop, 0)
            with mock.patch("dashboard.core.processing.video_splitter.cv2.VideoCapture", return_value=fake_cap):
                with self.assertRaises(RuntimeError):
                    split_multiplexed_video(dummy_vid, output_dir=tmpdir)
            fake_cap.release.assert_called()

        # 4. lsci_mapper export handles all-NaN diff_map and leaks 0 matplotlib figures
        with tempfile.TemporaryDirectory() as tmpdir:
            ch_res = LsciChannelResult(
                channel_id=0,
                wavelength_nm=786,
                label="CH0 (786nm)",
                frame_count=10,
                fpn_corrected=False,
                mean_map=np.full((16, 16), 100.0, dtype=np.float32),
                k_map=np.full((16, 16), 0.15, dtype=np.float32),
                bfi_map=np.full((16, 16), 44.4, dtype=np.float32),
            )
            batch = LsciBatchResult(
                dataset_dir=Path(tmpdir) / "ds_nan",
                channels={0: ch_res},
                diff_maps={"787nm - 520nm": np.full((16, 16), np.nan, dtype=np.float32)},
                diff_maps_k={},
            )
            figs_before = len(plt.get_fignums())
            out_dir = export_lsci_results(batch, tmpdir)
            self.assertTrue((out_dir / "Wavelength_Diff_787nm_minus_520nm.png").is_file())
            self.assertEqual(len(plt.get_fignums()), figs_before)

        # 5. pulse_analyzer export writes valid JSON (no NaN) & closes matplotlib figure
        with tempfile.TemporaryDirectory() as tmpdir:
            t = np.linspace(0, 1, 20)
            res_nan = PulseAnalysisResult(
                modality="SPG",
                mode="Baseline",
                video_name="short.mkv",
                wavelength_label="CH0_786nm",
                used_synthetic_cppg=True,
                fs_sig=20.0,
                fs_cppg=20.0,
                t_sig=t,
                t_cppg=t,
                sig_filtered=np.zeros_like(t),
                cppg_filtered=np.zeros_like(t),
                ref_hr_bpm=72.0,
                est_hr_bpm=float("nan"),
                hr_error_bpm=float("nan"),
                snr_db=float("inf"),
                pearson_r=float("nan"),
                best_bw=2,
                best_sg=0,
                best_score=0.0,
                passed_candidates=0,
                total_candidates=1,
                sqi_heatmap=np.full((1, 1), np.nan),
                freqs_sig=np.array([0.0, 0.1, 0.2]),  # outside 0.4..4.0 Hz!
                mag_sig=np.array([1.0, 0.5, 0.2]),
                freqs_cppg=np.array([0.0, 0.1, 0.2]),
                mag_cppg=np.array([1.0, 0.5, 0.2]),
                beat_phase=np.linspace(0, 1, 10),
                mean_beat_sig=np.zeros(10),
                std_beat_sig=np.zeros(10),
                mean_beat_cppg=np.zeros(10),
                ba_means=np.array([72.0]),
                ba_diffs=np.array([0.0]),
                ba_bias=0.0,
                ba_loa_upper=0.0,
                ba_loa_lower=0.0,
            )
            figs_before = len(plt.get_fignums())
            p_out = export_pulse_results(res_nan, tmpdir)
            parsed = json.loads((p_out / "summary.json").read_text(encoding="utf-8"))
            self.assertIsNone(parsed["est_hr_bpm"])
            self.assertIsNone(parsed["snr_db"])
            self.assertEqual(len(plt.get_fignums()), figs_before)

            # 6. PulseTab._on_finished handles empty FFT slice [0.4..4.0 Hz] without ValueError
            from dashboard.config_manager import load_app_config
            tab_p = PulseTab(load_app_config())
            try:
                tab_p._on_finished(res_nan)
            finally:
                tab_p.shutdown()
                tab_p.deleteLater()

        # 7. KpiCard initialized without unit shows unit cleanly when set_value updates it
        card = KpiCard("Heart Rate", "--", unit="")
        try:
            self.assertIs(card._unit_lbl.parent(), card)
            self.assertFalse(card._unit_lbl.isVisible())
            card.set_value("72.0", "BPM")
            self.assertEqual(card._unit_lbl.text(), "BPM")
            self.assertFalse(card._unit_lbl.isHidden())
        finally:
            card.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
