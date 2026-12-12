"""Independent conveyor belt surface speed estimation via masked Lucas-Kanade optical flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np

from src.calibration import CalibrationProfile
from src.configuration import BeltSpeedConfig


@dataclass
class BeltSpeedEstimate:
    speed: Optional[float]
    unit: str               # "m/s" or "px/s"
    status: str             # "OK", "STOPPED", "LOW_CONFIDENCE", "UNCALIBRATED", "UNAVAILABLE"
    calibrated: bool
    valid_features: int
    tracked_points: Optional[np.ndarray] = None  # Shape (N, 2) for visualization
    flow_vectors: Optional[np.ndarray] = None    # Shape (N, 2, 2) (old, new)


class BeltSpeedEstimator:
    """Estimates belt surface speed independently of detected object motion."""

    def __init__(
        self,
        calibration: CalibrationProfile,
        cfg: BeltSpeedConfig | None = None,
    ) -> None:
        self.calibration = calibration
        self.cfg = cfg or BeltSpeedConfig()

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None
        self._prev_pts: Optional[np.ndarray] = None  # Shape (N, 1, 2)
        self._ema_speed: Optional[float] = None
        self._near_zero_streak: int = 0
        self._base_belt_mask: Optional[np.ndarray] = None

        self._lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_ts = None
        self._prev_pts = None
        self._ema_speed = None
        self._near_zero_streak = 0
        self._base_belt_mask = None

    def _build_exposed_belt_mask(
        self,
        frame_shape: tuple[int, int],
        object_bboxes: list[tuple[float, float, float, float]],
    ) -> np.ndarray:
        if self._base_belt_mask is None or self._base_belt_mask.shape != frame_shape[:2]:
            self._base_belt_mask = self.calibration.build_belt_mask(frame_shape)

        mask = self._base_belt_mask.copy()
        pad = int(self.cfg.object_mask_padding)
        h, w = frame_shape[:2]
        for x1, y1, x2, y2 in object_bboxes:
            ix1 = max(0, int(x1) - pad)
            iy1 = max(0, int(y1) - pad)
            ix2 = min(w, int(x2) + pad)
            iy2 = min(h, int(y2) + pad)
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    def _detect_features(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.cfg.max_features,
            qualityLevel=self.cfg.feature_quality,
            minDistance=self.cfg.min_feature_distance,
            mask=mask,
            blockSize=7,
        )
        return pts

    @staticmethod
    def _filter_points_in_mask(pts: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return boolean mask of points (N, 2) that lie inside non-zero pixels of `mask`."""
        h, w = mask.shape[:2]
        xs = np.round(pts[:, 0]).astype(np.int32)
        ys = np.round(pts[:, 1]).astype(np.int32)
        in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        keep = np.zeros(len(pts), dtype=bool)
        valid_idx = np.where(in_bounds)[0]
        keep[valid_idx] = mask[ys[valid_idx], xs[valid_idx]] > 0
        return keep

    def update(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        object_bboxes: list[tuple[float, float, float, float]] | None = None,
    ) -> BeltSpeedEstimate:
        """Estimate belt surface speed for the current frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        bboxes = object_bboxes or []
        exposed_mask = self._build_exposed_belt_mask(gray.shape, bboxes)

        unit = self.calibration.speed_unit
        calibrated = self.calibration.is_calibrated

        if self._prev_gray is None or self._prev_ts is None:
            self._prev_gray = gray
            self._prev_ts = timestamp_s
            self._prev_pts = self._detect_features(gray, exposed_mask)
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                status="UNAVAILABLE",
                calibrated=calibrated,
                valid_features=0,
            )

        dt = timestamp_s - self._prev_ts
        if dt <= 1e-4:
            return BeltSpeedEstimate(
                speed=self._ema_speed,
                unit=unit,
                status="UNAVAILABLE",
                calibrated=calibrated,
                valid_features=0,
            )

        # Replenish features if too few remain
        if self._prev_pts is None or len(self._prev_pts) < self.cfg.low_conf_features:
            fresh = self._detect_features(self._prev_gray, exposed_mask)
            if fresh is not None:
                if self._prev_pts is not None and len(self._prev_pts) > 0:
                    self._prev_pts = np.vstack([self._prev_pts, fresh])[: self.cfg.max_features]
                else:
                    self._prev_pts = fresh

        if self._prev_pts is None or len(self._prev_pts) == 0:
            self._prev_gray = gray
            self._prev_ts = timestamp_s
            self._prev_pts = self._detect_features(gray, exposed_mask)
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                status="UNAVAILABLE",
                calibrated=calibrated,
                valid_features=0,
            )

        # Forward-backward Lucas-Kanade optical flow
        next_pts, status_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None, **self._lk_params
        )
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, self._prev_gray, next_pts, None, **self._lk_params
        )

        old_flat = self._prev_pts.reshape(-1, 2)
        new_flat = next_pts.reshape(-1, 2)
        back_flat = back_pts.reshape(-1, 2)

        fb_err = np.linalg.norm(old_flat - back_flat, axis=1)
        valid_lk = (
            (status_fwd.flatten() == 1)
            & (status_bwd.flatten() == 1)
            & (fb_err <= self.cfg.fb_error_threshold)
        )

        # Exclude any tracked points that fell onto moving objects or outside belt ROI
        in_belt_old = self._filter_points_in_mask(old_flat, exposed_mask)
        in_belt_new = self._filter_points_in_mask(new_flat, exposed_mask)
        valid = valid_lk & in_belt_old & in_belt_new

        valid_old = old_flat[valid]
        valid_new = new_flat[valid]
        n_valid = len(valid_old)

        # Update state for next frame
        self._prev_gray = gray
        self._prev_ts = timestamp_s
        if n_valid >= self.cfg.min_features:
            self._prev_pts = valid_new.reshape(-1, 1, 2)
        else:
            self._prev_pts = self._detect_features(gray, exposed_mask)

        if n_valid < self.cfg.min_features:
            return BeltSpeedEstimate(
                speed=None,
                unit=unit,
                status="UNAVAILABLE",
                calibrated=calibrated,
                valid_features=n_valid,
            )

        # Convert points to plane (metres if calibrated, else pixels) and project onto belt direction
        plane_old = self.calibration.points_to_plane(valid_old)
        plane_new = self.calibration.points_to_plane(valid_new)
        disp = plane_new - plane_old

        # If homography is used, project displacement magnitude along dominant motion
        # or along calibrated belt unit vector in image/plane space
        if self.calibration.mode == "homography":
            # Map belt direction vector through local Jacobian approximation
            belt_dir_img = self.calibration.belt_unit_vector()
            p0 = np.mean(valid_old, axis=0)
            p1 = p0 + belt_dir_img * 20.0
            w_dir = self.calibration.image_to_plane(p1) - self.calibration.image_to_plane(p0)
            w_norm = float(np.linalg.norm(w_dir))
            belt_axis = w_dir / w_norm if w_norm > 1e-6 else np.array([1.0, 0.0])
        else:
            belt_axis = self.calibration.belt_unit_vector()

        # Signed speeds along belt travel axis (use abs if direction reversed, or clamp >= 0)
        proj_disp = disp @ belt_axis
        speeds = np.abs(proj_disp) / dt

        # MAD outlier rejection
        med = float(np.median(speeds))
        mad = float(np.median(np.abs(speeds - med)))
        if mad > 1e-6:
            inliers = np.abs(speeds - med) <= 2.5 * 1.4826 * mad
            if np.sum(inliers) >= max(3, self.cfg.min_features // 2):
                raw_speed = float(np.median(speeds[inliers]))
            else:
                raw_speed = med
        else:
            raw_speed = med

        # Stop detection with noise-floor hysteresis
        stop_thresh = (
            self.cfg.stop_threshold_mps if calibrated else self.cfg.stop_threshold_pxs
        )
        if raw_speed < stop_thresh:
            self._near_zero_streak += 1
        else:
            self._near_zero_streak = 0

        if self._near_zero_streak >= self.cfg.stop_confirm_frames:
            self._ema_speed = 0.0
            return BeltSpeedEstimate(
                speed=0.0,
                unit=unit,
                status="STOPPED",
                calibrated=calibrated,
                valid_features=n_valid,
                tracked_points=valid_new,
                flow_vectors=np.stack([valid_old, valid_new], axis=1),
            )

        if self._ema_speed is None:
            self._ema_speed = raw_speed
        else:
            alpha = self.cfg.ema_alpha
            self._ema_speed = alpha * raw_speed + (1.0 - alpha) * self._ema_speed

        if n_valid < self.cfg.low_conf_features:
            status = "LOW_CONFIDENCE"
        elif not calibrated:
            status = "UNCALIBRATED"
        else:
            status = "OK"

        return BeltSpeedEstimate(
            speed=self._ema_speed,
            unit=unit,
            status=status,
            calibrated=calibrated,
            valid_features=n_valid,
            tracked_points=valid_new,
            flow_vectors=np.stack([valid_old, valid_new], axis=1),
        )
