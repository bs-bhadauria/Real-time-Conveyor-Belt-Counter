"""Camera geometry, planar homography, ROI, and counting-line calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import yaml


@dataclass
class CountingLineConfig:
    p1: tuple[float, float] = (320.0, 100.0)
    p2: tuple[float, float] = (320.0, 380.0)
    direction_vector: tuple[float, float] = (1.0, 0.0)  # Positive crossing direction

    def normal_unit(self) -> np.ndarray:
        """Return unit vector pointing in the configured positive crossing direction."""
        dx, dy = float(self.p2[0] - self.p1[0]), float(self.p2[1] - self.p1[1])
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            raise ValueError("Counting line endpoints p1 and p2 must be distinct.")
        # Two perpendicular unit normals to the line segment
        n1 = np.array([-dy / length, dx / length], dtype=np.float64)
        ref = np.array(self.direction_vector, dtype=np.float64)
        ref_norm = float(np.linalg.norm(ref))
        if ref_norm < 1e-6:
            return n1
        ref /= ref_norm
        return n1 if float(np.dot(n1, ref)) >= 0.0 else -n1


@dataclass
class CalibrationProfile:
    name: str = "default_uncalibrated"
    frame_width: int = 1280
    frame_height: int = 720
    mode: str = "uncalibrated"  # "homography", "scale", or "uncalibrated"
    pixels_per_meter: Optional[float] = None
    src_points: list[list[float]] = field(default_factory=list)
    dst_points_m: list[list[float]] = field(default_factory=list)
    belt_direction: tuple[float, float] = (1.0, 0.0)
    belt_roi_polygon: list[list[int]] = field(default_factory=list)
    detector_roi: Optional[list[int]] = None
    counting_line: CountingLineConfig = field(default_factory=CountingLineConfig)
    counting_zone_polygon: list[list[float]] = field(default_factory=list)
    use_zone_entry_counting: bool = True
    reference_point_mode: str = "center"  # "center" or "bottom_center"

    _homography: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.validate()
        if self.mode == "homography":
            self._homography = self._compute_homography()

    def validate(self) -> None:
        if self.mode not in {"homography", "scale", "uncalibrated"}:
            raise ValueError(f"Unsupported calibration mode: {self.mode}")
        if self.mode == "scale":
            if self.pixels_per_meter is None or self.pixels_per_meter <= 0:
                raise ValueError("scale mode requires pixels_per_meter > 0.")
        if self.mode == "homography":
            if len(self.src_points) < 4 or len(self.src_points) != len(self.dst_points_m):
                raise ValueError("homography mode requires >= 4 matching src_points and dst_points_m.")
        if self.reference_point_mode not in {"center", "bottom_center"}:
            raise ValueError("reference_point_mode must be 'center' or 'bottom_center'.")

    def _compute_homography(self) -> np.ndarray:
        src = np.asarray(self.src_points, dtype=np.float32)
        dst = np.asarray(self.dst_points_m, dtype=np.float32)
        if len(src) == 4:
            return cv2.getPerspectiveTransform(src, dst)
        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC)
        if H is None:
            raise ValueError("Failed to compute homography from calibration points.")
        return H

    @property
    def is_calibrated(self) -> bool:
        return self.mode in {"homography", "scale"}

    @property
    def speed_unit(self) -> str:
        return "m/s" if self.is_calibrated else "px/s"

    def belt_unit_vector(self) -> np.ndarray:
        vec = np.array(self.belt_direction, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return np.array([1.0, 0.0], dtype=np.float64)
        return vec / norm

    def image_to_plane(self, pt: tuple[float, float] | np.ndarray) -> np.ndarray:
        """Map an image point (x, y) to calibrated metres (X, Y), or pixels if uncalibrated."""
        x, y = float(pt[0]), float(pt[1])
        if self.mode == "homography":
            assert self._homography is not None
            arr = np.array([[[x, y]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(arr, self._homography)[0, 0]
            return mapped.astype(np.float64)
        if self.mode == "scale":
            assert self.pixels_per_meter is not None
            return np.array([x / self.pixels_per_meter, y / self.pixels_per_meter], dtype=np.float64)
        return np.array([x, y], dtype=np.float64)

    def points_to_plane(self, pts: np.ndarray) -> np.ndarray:
        """Vectorized mapping of shape (N, 2) image points to plane coordinates (m or px)."""
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        pts_arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if self.mode == "homography":
            assert self._homography is not None
            mapped = cv2.perspectiveTransform(pts_arr.reshape(-1, 1, 2), self._homography)
            return mapped.reshape(-1, 2).astype(np.float64)
        if self.mode == "scale":
            assert self.pixels_per_meter is not None
            return (pts_arr / float(self.pixels_per_meter)).astype(np.float64)
        return pts_arr.astype(np.float64)

    def build_belt_mask(self, frame_shape: tuple[int, int]) -> np.ndarray:
        """Return uint8 binary mask (255 inside belt ROI) for a (height, width) frame."""
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.belt_roi_polygon and len(self.belt_roi_polygon) >= 3:
            poly = np.asarray(self.belt_roi_polygon, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [poly], 255)
        else:
            # Default to central 80% of frame if no polygon is explicitly set
            x1, x2 = int(w * 0.1), int(w * 0.9)
            y1, y2 = int(h * 0.1), int(h * 0.9)
            mask[y1:y2, x1:x2] = 255
        return mask

    @classmethod
    def default_for_frame(cls, width: int, height: int, name: str = "auto_uncalibrated") -> "CalibrationProfile":
        """Create a sensible uncalibrated profile with a vertical center counting line."""
        return cls(
            name=name,
            frame_width=width,
            frame_height=height,
            mode="uncalibrated",
            belt_direction=(1.0, 0.0),
            belt_roi_polygon=[
                [int(width * 0.05), int(height * 0.15)],
                [int(width * 0.95), int(height * 0.15)],
                [int(width * 0.95), int(height * 0.85)],
                [int(width * 0.05), int(height * 0.85)],
            ],
            counting_line=CountingLineConfig(
                p1=(width * 0.5, height * 0.1),
                p2=(width * 0.5, height * 0.9),
                direction_vector=(1.0, 0.0),
            ),
        )


def load_calibration(path: str | Path) -> CalibrationProfile:
    """Load a CalibrationProfile from a YAML file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    line_raw = raw.get("counting_line", {})
    line_cfg = CountingLineConfig(
        p1=tuple(line_raw.get("p1", (320.0, 100.0))),
        p2=tuple(line_raw.get("p2", (320.0, 380.0))),
        direction_vector=tuple(line_raw.get("direction_vector", (1.0, 0.0))),
    )
    return CalibrationProfile(
        name=raw.get("name", p.stem),
        frame_width=int(raw.get("frame_width", 1280)),
        frame_height=int(raw.get("frame_height", 720)),
        mode=raw.get("mode", "uncalibrated"),
        pixels_per_meter=raw.get("pixels_per_meter"),
        src_points=raw.get("src_points", []),
        dst_points_m=raw.get("dst_points_m", []),
        belt_direction=tuple(raw.get("belt_direction", (1.0, 0.0))),
        belt_roi_polygon=raw.get("belt_roi_polygon", []),
        detector_roi=raw.get("detector_roi"),
        counting_line=line_cfg,
        counting_zone_polygon=raw.get("counting_zone_polygon", []),
        reference_point_mode=raw.get("reference_point_mode", "center"),
    )


def save_calibration(profile: CalibrationProfile, path: str | Path) -> None:
    """Save a CalibrationProfile to a YAML file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": profile.name,
        "frame_width": profile.frame_width,
        "frame_height": profile.frame_height,
        "mode": profile.mode,
        "pixels_per_meter": profile.pixels_per_meter,
        "src_points": profile.src_points,
        "dst_points_m": profile.dst_points_m,
        "belt_direction": list(profile.belt_direction),
        "belt_roi_polygon": profile.belt_roi_polygon,
        "detector_roi": profile.detector_roi,
        "counting_line": {
            "p1": list(profile.counting_line.p1),
            "p2": list(profile.counting_line.p2),
            "direction_vector": list(profile.counting_line.direction_vector),
        },
        "counting_zone_polygon": profile.counting_zone_polygon,
        "reference_point_mode": profile.reference_point_mode,
    }
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
