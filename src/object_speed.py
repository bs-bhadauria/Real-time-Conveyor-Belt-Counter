"""Per-track object speed estimation with timestamped windowing and EMA smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from src.calibration import CalibrationProfile
from src.configuration import ObjectSpeedConfig


@dataclass
class ObjectSpeedEstimate:
    track_id: int
    speed: float | None
    unit: str               # "m/s" or "px/s"
    status: str             # "OK", "LOW_CONFIDENCE", "UNCALIBRATED", "UNAVAILABLE"
    calibrated: bool


class ObjectSpeedEstimator:
    """Computes smoothed physical (or pixel) speed for each active track."""

    def __init__(
        self,
        calibration: CalibrationProfile,
        cfg: ObjectSpeedConfig | None = None,
    ) -> None:
        self.calibration = calibration
        self.cfg = cfg or ObjectSpeedConfig()
        self._ema_speeds: dict[int, float] = {}

    def reset(self) -> None:
        self._ema_speeds.clear()

    def update(self, tracks: list[Any], timestamp_s: float) -> dict[int, ObjectSpeedEstimate]:
        """Estimate speed for each active track using its timestamped position history."""
        results: dict[int, ObjectSpeedEstimate] = {}
        unit = self.calibration.speed_unit
        calibrated = self.calibration.is_calibrated
        max_plausible = (
            self.cfg.max_plausible_mps if calibrated else self.cfg.max_plausible_pxs
        )

        for trk in tracks:
            tid = int(trk.track_id)
            history: list[tuple[float, tuple[float, float]]] = trk.history
            if len(history) < self.cfg.min_observations:
                results[tid] = ObjectSpeedEstimate(
                    track_id=tid,
                    speed=self._ema_speeds.get(tid),
                    unit=unit,
                    status="UNAVAILABLE" if tid not in self._ema_speeds else "LOW_CONFIDENCE",
                    calibrated=calibrated,
                )
                continue

            # Select observations within the trailing time window
            t_now, pt_now = history[-1]
            window_start = t_now - self.cfg.window_seconds
            candidates = [obs for obs in history if obs[0] >= window_start]
            if len(candidates) < self.cfg.min_observations:
                candidates = history[-self.cfg.min_observations :]

            t_old, pt_old = candidates[0]
            dt = t_now - t_old
            if dt <= 1e-4:
                results[tid] = ObjectSpeedEstimate(
                    track_id=tid,
                    speed=self._ema_speeds.get(tid),
                    unit=unit,
                    status="UNAVAILABLE",
                    calibrated=calibrated,
                )
                continue

            p_old_plane = self.calibration.image_to_plane(pt_old)
            p_now_plane = self.calibration.image_to_plane(pt_now)
            dist = float(np.linalg.norm(p_now_plane - p_old_plane))
            raw_speed = dist / dt

            # Reject implausible jumps caused by ID switches or homography edge artifacts
            if raw_speed > max_plausible:
                results[tid] = ObjectSpeedEstimate(
                    track_id=tid,
                    speed=self._ema_speeds.get(tid),
                    unit=unit,
                    status="LOW_CONFIDENCE",
                    calibrated=calibrated,
                )
                continue

            prev_ema = self._ema_speeds.get(tid)
            if prev_ema is None:
                smoothed = raw_speed
            else:
                alpha = self.cfg.ema_alpha
                smoothed = alpha * raw_speed + (1.0 - alpha) * prev_ema
            self._ema_speeds[tid] = smoothed

            status = "OK" if calibrated else "UNCALIBRATED"
            results[tid] = ObjectSpeedEstimate(
                track_id=tid,
                speed=smoothed,
                unit=unit,
                status=status,
                calibrated=calibrated,
            )

        return results
