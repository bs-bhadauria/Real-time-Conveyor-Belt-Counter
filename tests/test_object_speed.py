"""Unit tests for per-track object speed estimation."""

from dataclasses import dataclass, field
import pytest

from src.calibration import CalibrationProfile
from src.configuration import ObjectSpeedConfig
from src.object_speed import ObjectSpeedEstimator


@dataclass
class DummyTrack:
    track_id: int
    history: list[tuple[float, tuple[float, float]]] = field(default_factory=list)


def test_calibrated_constant_speed():
    cal = CalibrationProfile(mode="scale", pixels_per_meter=100.0)
    est = ObjectSpeedEstimator(
        cal, ObjectSpeedConfig(window_seconds=0.5, min_observations=3, ema_alpha=1.0)
    )
    # Moving 50 px every 0.1s = 0.5 m every 0.1s = 5.0 m/s
    history = [(i * 0.1, (100.0 + i * 50.0, 200.0)) for i in range(6)]
    out = est.update([DummyTrack(1, history)], timestamp_s=0.5)
    assert out[1].status == "OK"
    assert out[1].unit == "m/s"
    assert out[1].speed == pytest.approx(5.0, abs=1e-3)


def test_uncalibrated_reports_px_per_sec():
    cal = CalibrationProfile.default_for_frame(640, 480)
    est = ObjectSpeedEstimator(
        cal, ObjectSpeedConfig(window_seconds=0.5, min_observations=3, ema_alpha=1.0)
    )
    history = [(i * 0.1, (50.0 + i * 20.0, 240.0)) for i in range(5)]
    out = est.update([DummyTrack(2, history)], timestamp_s=0.4)
    assert out[2].status == "UNCALIBRATED"
    assert out[2].unit == "px/s"
    assert out[2].speed == pytest.approx(200.0, abs=1e-3)


def test_insufficient_history_returns_unavailable():
    cal = CalibrationProfile(mode="scale", pixels_per_meter=100.0)
    est = ObjectSpeedEstimator(cal, ObjectSpeedConfig(min_observations=3))
    out = est.update([DummyTrack(4, [(0.0, (10.0, 10.0)), (0.1, (20.0, 10.0))])], timestamp_s=0.1)
    assert out[4].status == "UNAVAILABLE"
    assert out[4].speed is None
