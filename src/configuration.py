"""Configuration dataclasses, loading, and validation for the conveyor monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import yaml


@dataclass
class DetectorConfig:
    model_path: str = "models/yolo11n.pt"
    device: str = "auto"
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    half: bool = False
    classes: Optional[list[int]] = None
    roi: Optional[list[int]] = None  # [x1, y1, x2, y2]


@dataclass
class TrackerConfig:
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.55
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True
    max_history_len: int = 60


@dataclass
class CounterConfig:
    min_track_age: int = 3
    hysteresis_px: float = 12.0
    bidirectional: bool = False


@dataclass
class ObjectSpeedConfig:
    reference_point: str = "center"  # "center" or "bottom_center"
    window_seconds: float = 0.35
    min_observations: int = 3
    ema_alpha: float = 0.35
    max_plausible_mps: float = 10.0
    max_plausible_pxs: float = 3000.0


@dataclass
class BeltSpeedConfig:
    min_features: int = 8
    low_conf_features: int = 15
    max_features: int = 120
    feature_quality: float = 0.01
    min_feature_distance: int = 10
    fb_error_threshold: float = 1.5
    object_mask_padding: int = 14
    ema_alpha: float = 0.30
    stop_threshold_mps: float = 0.015
    stop_threshold_pxs: float = 1.5
    stop_confirm_frames: int = 5


@dataclass
class OutputConfig:
    save_video: bool = True
    save_csv: bool = True
    output_dir: str = "runs"


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    object_speed: ObjectSpeedConfig = field(default_factory=ObjectSpeedConfig)
    belt_speed: BeltSpeedConfig = field(default_factory=BeltSpeedConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        if not (0.0 < self.detector.conf_threshold <= 1.0):
            raise ValueError("detector.conf_threshold must be in (0, 1].")
        if not (0.0 < self.detector.iou_threshold <= 1.0):
            raise ValueError("detector.iou_threshold must be in (0, 1].")
        if self.detector.imgsz <= 0:
            raise ValueError("detector.imgsz must be positive.")
        if self.detector.roi is not None:
            if len(self.detector.roi) != 4:
                raise ValueError("detector.roi must be [x1, y1, x2, y2].")
            x1, y1, x2, y2 = self.detector.roi
            if x2 <= x1 or y2 <= y1:
                raise ValueError("detector.roi must have x2 > x1 and y2 > y1.")
        if self.object_speed.reference_point not in {"center", "bottom_center"}:
            raise ValueError("object_speed.reference_point must be 'center' or 'bottom_center'.")
        if self.object_speed.window_seconds <= 0:
            raise ValueError("object_speed.window_seconds must be positive.")
        if self.counter.hysteresis_px < 0:
            raise ValueError("counter.hysteresis_px must be non-negative.")
        if self.belt_speed.min_features < 1:
            raise ValueError("belt_speed.min_features must be >= 1.")


def _update_dataclass(instance: Any, data: dict[str, Any]) -> Any:
    for key, value in data.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    cfg = AppConfig()
    config_path = Path(path)
    if not config_path.exists():
        cfg.validate()
        return cfg

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    section_map = {
        "detector": cfg.detector,
        "tracker": cfg.tracker,
        "counter": cfg.counter,
        "object_speed": cfg.object_speed,
        "belt_speed": cfg.belt_speed,
        "output": cfg.output,
    }
    for name, section_obj in section_map.items():
        if isinstance(raw.get(name), dict):
            _update_dataclass(section_obj, raw[name])

    cfg.validate()
    return cfg
