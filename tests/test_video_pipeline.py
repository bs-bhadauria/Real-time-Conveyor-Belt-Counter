"""Integration test for the full VideoProcessor pipeline."""

from pathlib import Path
import cv2
import numpy as np

from src.calibration import CalibrationProfile, CountingLineConfig
from src.configuration import AppConfig
from src.detector import Detection
from src.video_processor import VideoProcessor


class _SyntheticBoxDetector:
    """Deterministic detector for integration-testing VideoProcessor without COCO class bias."""

    device = "cpu-mock"

    def detect(self, frame_bgr: np.ndarray, roi=None) -> list[Detection]:
        # Detect bright orange/blue boxes drawn by generate_test_videos (BGR around (40,130,210))
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([5, 120, 120]), np.array([30, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= 25 and h >= 25:
                dets.append(
                    Detection(
                        bbox=(float(x), float(y), float(x + w), float(y + h)),
                        confidence=0.95,
                        class_id=0,
                        class_name="box",
                    )
                )
        return dets


def test_full_pipeline_end_to_end(tmp_path: Path):
    from scripts.generate_test_videos import generate_conveyor_clip

    vid_path = tmp_path / "sim_normal.mp4"
    generate_conveyor_clip(vid_path, mode="normal", duration_s=6.0)

    cal = CalibrationProfile(
        name="test_sim",
        frame_width=640,
        frame_height=360,
        mode="scale",
        pixels_per_meter=100.0,
        belt_direction=(1.0, 0.0),
        belt_roi_polygon=[[20, 80], [620, 80], [620, 280], [20, 280]],
        counting_line=CountingLineConfig(p1=(320.0, 70.0), p2=(320.0, 290.0), direction_vector=(1.0, 0.0)),
    )
    cfg = AppConfig()
    cfg.counter.min_track_age = 2
    proc = VideoProcessor(cfg, cal, detector=_SyntheticBoxDetector())

    out_mp4 = tmp_path / "out.mp4"
    ev_csv = tmp_path / "events.csv"
    m_csv = tmp_path / "metrics.csv"

    summary = proc.process_video(
        vid_path,
        output_video_path=out_mp4,
        events_csv_path=ev_csv,
        metrics_csv_path=m_csv,
    )

    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert ev_csv.exists()
    assert m_csv.exists()
    assert summary["frames"] == 120
    assert summary["total_count"] == 2  # Objects 0 and 1 cross x=320 within 6s
