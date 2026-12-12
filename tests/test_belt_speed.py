"""Unit tests for masked Lucas-Kanade conveyor belt speed estimation."""

import cv2
import numpy as np
import pytest

from src.belt_speed import BeltSpeedEstimator
from src.calibration import CalibrationProfile
from src.configuration import BeltSpeedConfig


def _make_textured_belt(width: int = 400, height: int = 240, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 210, size=(height, width, 3), dtype=np.uint8)
    # Add high-contrast belt texture markers
    for x in range(10, width, 35):
        cv2.circle(img, (x, height // 2), 4, (240, 240, 240), -1)
        cv2.line(img, (x, 20), (x, height - 20), (90, 90, 90), 2)
    return img


def test_belt_speed_synthetic_horizontal_motion():
    cal = CalibrationProfile(
        frame_width=400,
        frame_height=240,
        mode="scale",
        pixels_per_meter=100.0,
        belt_direction=(1.0, 0.0),
        belt_roi_polygon=[[20, 20], [380, 20], [380, 220], [20, 220]],
    )
    est = BeltSpeedEstimator(cal, BeltSpeedConfig(ema_alpha=1.0, min_features=5))
    base = _make_textured_belt()

    # Shift texture by 5 px per frame at 10 fps (dt=0.1s) -> 50 px/s = 0.50 m/s
    dt = 0.1
    for i in range(6):
        M = np.float32([[1, 0, i * 5.0], [0, 1, 0]])
        frame = cv2.warpAffine(base, M, (400, 240), borderMode=cv2.BORDER_WRAP)
        res = est.update(frame, timestamp_s=i * dt, object_bboxes=[])

    assert res.status in {"OK", "LOW_CONFIDENCE"}
    assert res.speed == pytest.approx(0.50, abs=0.05)


def test_belt_stopped_reports_zero_and_stopped_status():
    cal = CalibrationProfile(
        frame_width=400,
        frame_height=240,
        mode="scale",
        pixels_per_meter=100.0,
        belt_direction=(1.0, 0.0),
        belt_roi_polygon=[[20, 20], [380, 20], [380, 220], [20, 220]],
    )
    est = BeltSpeedEstimator(cal, BeltSpeedConfig(stop_confirm_frames=3, min_features=5))
    frame = _make_textured_belt()
    for i in range(6):
        res = est.update(frame, timestamp_s=i * 0.1, object_bboxes=[])

    assert res.status == "STOPPED"
    assert res.speed == 0.0


def test_object_masking_prevents_moving_object_corrupting_belt_speed():
    cal = CalibrationProfile(
        frame_width=400,
        frame_height=240,
        mode="scale",
        pixels_per_meter=100.0,
        belt_direction=(1.0, 0.0),
        belt_roi_polygon=[[20, 20], [380, 20], [380, 220], [20, 220]],
    )
    est = BeltSpeedEstimator(cal, BeltSpeedConfig(stop_confirm_frames=3, min_features=5))
    base = _make_textured_belt()

    # Belt is completely stopped, but a bright textured object moves rapidly across the middle
    for i in range(6):
        frame = base.copy()
        ox1 = 60 + i * 25
        ox2 = ox1 + 70
        cv2.rectangle(frame, (ox1, 70), (ox2, 170), (255, 255, 255), -1)
        cv2.putText(frame, "OBJ", (ox1 + 10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        res = est.update(frame, timestamp_s=i * 0.1, object_bboxes=[(ox1, 70, ox2, 170)])

    assert res.status == "STOPPED"
    assert res.speed == 0.0
