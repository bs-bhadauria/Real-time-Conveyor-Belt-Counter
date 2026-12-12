"""Decoupled ByteTrack multi-object tracker with per-track history management."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from src.configuration import TrackerConfig
from src.detector import Detection


class _DetectionsAdapter:
    """NumPy-backed detection container matching Ultralytics BYTETracker expectations."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = xyxy.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)
        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + 0.5 * w
            cy = self.xyxy[:, 1] + 0.5 * h
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> "_DetectionsAdapter":
        return _DetectionsAdapter(self.xyxy[mask], self.conf[mask], self.cls[mask])


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    ref_point: tuple[float, float]
    age: int = 1
    history: list[tuple[float, tuple[float, float]]] = field(default_factory=list)


class ObjectTracker:
    """Wraps Ultralytics BYTETracker with explicit reset and timestamped track history."""

    def __init__(
        self,
        cfg: TrackerConfig | None = None,
        frame_rate: float = 30.0,
        reference_point_mode: str = "center",
    ) -> None:
        self.cfg = cfg or TrackerConfig()
        self.frame_rate = max(1, int(round(frame_rate)))
        self.reference_point_mode = reference_point_mode
        self._tracker = self._create_tracker()
        self._histories: dict[int, deque[tuple[float, tuple[float, float]]]] = {}
        self._ages: dict[int, int] = {}

    def _create_tracker(self) -> BYTETracker:
        args = SimpleNamespace(
            track_high_thresh=self.cfg.track_high_thresh,
            track_low_thresh=self.cfg.track_low_thresh,
            new_track_thresh=self.cfg.new_track_thresh,
            track_buffer=self.cfg.track_buffer,
            match_thresh=self.cfg.match_thresh,
            fuse_score=self.cfg.fuse_score,
        )
        return BYTETracker(args)

    def set_frame_rate(self, frame_rate: float) -> None:
        self.frame_rate = max(1, int(round(frame_rate)))
        self.reset()

    def reset(self) -> None:
        self._tracker = self._create_tracker()
        self._histories.clear()
        self._ages.clear()

    def _compute_ref_point(self, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        if self.reference_point_mode == "bottom_center":
            return (cx, float(y2))
        return (cx, 0.5 * (y1 + y2))

    def update(self, detections: list[Detection], timestamp_s: float) -> list[Track]:
        """Associate detections across frames and return active Track objects."""
        if detections:
            xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
            conf = np.array([d.confidence for d in detections], dtype=np.float32)
            cls = np.array([d.class_id for d in detections], dtype=np.float32)
            name_by_cls = {d.class_id: d.class_name for d in detections}
        else:
            xyxy = np.empty((0, 4), dtype=np.float32)
            conf = np.empty((0,), dtype=np.float32)
            cls = np.empty((0,), dtype=np.float32)
            name_by_cls = {}

        adapter = _DetectionsAdapter(xyxy, conf, cls)
        tracked_arr = self._tracker.update(adapter)

        active_tracks: list[Track] = []
        if tracked_arr is None or len(tracked_arr) == 0:
            return active_tracks

        for row in tracked_arr:
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            tid = int(row[4])
            score = float(row[5])
            cls_id = int(row[6])
            bbox = (x1, y1, x2, y2)
            ref_pt = self._compute_ref_point(bbox)

            hist = self._histories.get(tid)
            if hist is None:
                hist = deque(maxlen=self.cfg.max_history_len)
                self._histories[tid] = hist
            hist.append((timestamp_s, ref_pt))
            self._ages[tid] = self._ages.get(tid, 0) + 1

            active_tracks.append(
                Track(
                    track_id=tid,
                    bbox=bbox,
                    confidence=score,
                    class_id=cls_id,
                    class_name=name_by_cls.get(cls_id, f"cls_{cls_id}"),
                    ref_point=ref_pt,
                    age=self._ages[tid],
                    history=list(hist),
                )
            )

        return active_tracks
