"""Performance benchmarking and evaluation metrics for the conveyor monitoring pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np


@dataclass
class FrameTiming:
    detector_ms: float = 0.0
    tracker_ms: float = 0.0
    counter_ms: float = 0.0
    object_speed_ms: float = 0.0
    belt_speed_ms: float = 0.0
    total_ms: float = 0.0


class PerformanceMonitor:
    """Tracks per-stage latencies, end-to-end FPS, and optional GPU VRAM usage."""

    def __init__(self) -> None:
        self.timings: list[FrameTiming] = []
        self._start_wall: float | None = None
        self._end_wall: float | None = None

    def start_run(self) -> None:
        self.timings.clear()
        self._start_wall = time.perf_counter()
        self._end_wall = None

    def stop_run(self) -> None:
        self._end_wall = time.perf_counter()

    def record_frame(self, timing: FrameTiming) -> None:
        self.timings.append(timing)

    @property
    def current_fps(self) -> float:
        if not self.timings:
            return 0.0
        recent = self.timings[-30:]
        avg_ms = sum(t.total_ms for t in recent) / len(recent)
        return 1000.0 / avg_ms if avg_ms > 1e-6 else 0.0

    def summary(self) -> dict[str, float]:
        if not self.timings:
            return {
                "frames": 0,
                "avg_fps": 0.0,
                "avg_total_ms": 0.0,
                "avg_detector_ms": 0.0,
                "avg_tracker_ms": 0.0,
                "avg_belt_speed_ms": 0.0,
            }
        n = len(self.timings)
        avg_total = float(np.mean([t.total_ms for t in self.timings]))
        wall_s = (
            (self._end_wall - self._start_wall)
            if (self._start_wall is not None and self._end_wall is not None)
            else sum(t.total_ms for t in self.timings) / 1000.0
        )
        return {
            "frames": n,
            "avg_fps": n / wall_s if wall_s > 1e-6 else 0.0,
            "avg_total_ms": avg_total,
            "avg_detector_ms": float(np.mean([t.detector_ms for t in self.timings])),
            "avg_tracker_ms": float(np.mean([t.tracker_ms for t in self.timings])),
            "avg_object_speed_ms": float(np.mean([t.object_speed_ms for t in self.timings])),
            "avg_belt_speed_ms": float(np.mean([t.belt_speed_ms for t in self.timings])),
            "p95_total_ms": float(np.percentile([t.total_ms for t in self.timings], 95)),
        }


def compute_count_metrics(predicted_count: int, ground_truth_count: int) -> dict[str, float]:
    err = abs(predicted_count - ground_truth_count)
    acc = max(0.0, 1.0 - err / ground_truth_count) if ground_truth_count > 0 else (1.0 if err == 0 else 0.0)
    return {
        "predicted_count": float(predicted_count),
        "ground_truth_count": float(ground_truth_count),
        "count_error": float(err),
        "count_accuracy": acc,
    }


def compute_speed_mae(predicted: list[float], actual: list[float]) -> float:
    """Compute Mean Absolute Error (MAE) between matched predicted and ground-truth speeds."""
    if len(predicted) == 0 or len(predicted) != len(actual):
        raise ValueError("predicted and actual must be non-empty lists of equal length.")
    return float(np.mean(np.abs(np.asarray(predicted) - np.asarray(actual))))
