"""Unit tests for camera calibration, homography, and coordinate mapping."""

import numpy as np
import pytest

from src.calibration import CalibrationProfile, CountingLineConfig


def test_uncalibrated_returns_pixels_and_flag():
    cal = CalibrationProfile.default_for_frame(1280, 720)
    assert not cal.is_calibrated
    assert cal.speed_unit == "px/s"
    pt = cal.image_to_plane((100.0, 200.0))
    assert np.allclose(pt, [100.0, 200.0])


def test_scale_calibration_converts_to_meters():
    cal = CalibrationProfile(
        mode="scale",
        pixels_per_meter=200.0,
        counting_line=CountingLineConfig((300, 50), (300, 400), (1, 0)),
    )
    assert cal.is_calibrated
    assert cal.speed_unit == "m/s"
    pt = cal.image_to_plane((400.0, 100.0))
    assert np.allclose(pt, [2.0, 0.5])


def test_homography_calibration_maps_trapezoid_to_rectangle():
    # Simulated angled view of a 2.0m x 1.0m belt section
    src = [[200, 100], [600, 100], [700, 500], [100, 500]]
    dst = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]]
    cal = CalibrationProfile(
        mode="homography",
        src_points=src,
        dst_points_m=dst,
    )
    assert cal.is_calibrated
    assert cal.speed_unit == "m/s"
    mapped = cal.points_to_plane(np.array(src, dtype=np.float32))
    assert np.allclose(mapped, dst, atol=1e-4)


def test_invalid_calibration_raises():
    with pytest.raises(ValueError):
        CalibrationProfile(mode="scale", pixels_per_meter=0.0)
    with pytest.raises(ValueError):
        CalibrationProfile(mode="homography", src_points=[[0, 0]], dst_points_m=[[0, 0]])
