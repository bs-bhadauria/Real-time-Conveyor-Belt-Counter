"""Direction-aware virtual counting line with hysteresis and duplicate prevention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import cv2
import numpy as np

from src.calibration import CountingLineConfig
from src.configuration import CounterConfig


@dataclass
class CountEvent:
    track_id: int
    timestamp_s: float
    frame_idx: int
    direction: str  # "forward" or "reverse"
    class_id: int
    class_name: str
    position: tuple[float, float]


class LineCounter:
    """Counts unique tracked objects crossing a virtual line or entering a counting screen zone."""

    def __init__(
        self,
        line_cfg: CountingLineConfig,
        cfg: CounterConfig | None = None,
        counting_zone_polygon: Optional[list[list[float]]] = None,
    ) -> None:
        self.line_cfg = line_cfg
        self.cfg = cfg or CounterConfig()
        self._zone_poly: Optional[np.ndarray] = None
        if counting_zone_polygon and len(counting_zone_polygon) >= 3:
            self._zone_poly = np.asarray(counting_zone_polygon, dtype=np.float32).reshape(-1, 1, 2)

        self._p1 = np.array(line_cfg.p1, dtype=np.float64)
        self._p2 = np.array(line_cfg.p2, dtype=np.float64)
        self._line_vec = self._p2 - self._p1
        self._line_len_sq = float(np.dot(self._line_vec, self._line_vec))
        if self._zone_poly is None and self._line_len_sq < 1e-6:
            raise ValueError("Counting line endpoints p1 and p2 must be distinct.")
        self._normal = line_cfg.normal_unit()

        self.forward_count: int = 0
        self.reverse_count: int = 0
        self.class_counts: dict[str, int] = {}
        self.events: list[CountEvent] = []

        self._last_clear_side: dict[int, str] = {}
        self._counted_forward: set[int] = set()
        self._counted_reverse: set[int] = set()

    @property
    def counted_ids(self) -> set[int]:
        return self._counted_forward | self._counted_reverse

    @property
    def total_count(self) -> int:
        if self.cfg.bidirectional:
            return self.forward_count + self.reverse_count
        return self.forward_count

    def reset(self) -> None:
        self.forward_count = 0
        self.reverse_count = 0
        self.class_counts.clear()
        self.events.clear()
        self._last_clear_side.clear()
        self._counted_forward.clear()
        self._counted_reverse.clear()

    def signed_distance(self, pt: tuple[float, float] | np.ndarray) -> float:
        p = np.array(pt, dtype=np.float64)
        return float(np.dot(p - self._p1, self._normal))

    def _within_segment_bounds(self, pt: tuple[float, float] | np.ndarray, margin: float = 0.15) -> bool:
        p = np.array(pt, dtype=np.float64)
        u = float(np.dot(p - self._p1, self._line_vec)) / self._line_len_sq
        return -margin <= u <= 1.0 + margin

    def update(self, tracks: list[Any], timestamp_s: float, frame_idx: int) -> list[CountEvent]:
        """Process active tracks for the current frame and return newly triggered CountEvents."""
        if self._zone_poly is not None:
            return self._update_zone(tracks, timestamp_s, frame_idx)

        new_events: list[CountEvent] = []
        hyst = float(self.cfg.hysteresis_px)

        for trk in tracks:
            tid = int(trk.track_id)
            pt = trk.ref_point
            dist = self.signed_distance(pt)

            if dist < -hyst:
                side = "A"
            elif dist > hyst:
                side = "B"
            else:
                # Inside hysteresis dead zone: keep previous clear side without triggering
                continue

            prev_side = self._last_clear_side.get(tid)
            if prev_side is None:
                # First clear observation; objects spawning past the line won't falsely trigger
                self._last_clear_side[tid] = side
                continue

            if prev_side == side:
                continue

            # Side changed across the dead zone
            self._last_clear_side[tid] = side

            if getattr(trk, "age", self.cfg.min_track_age) < self.cfg.min_track_age:
                continue
            if not self._within_segment_bounds(pt):
                continue

            if prev_side == "A" and side == "B":
                if tid not in self._counted_forward:
                    self._counted_forward.add(tid)
                    self.forward_count += 1
                    cls_name = getattr(trk, "class_name", "object")
                    self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                    evt = CountEvent(
                        track_id=tid,
                        timestamp_s=timestamp_s,
                        frame_idx=frame_idx,
                        direction="forward",
                        class_id=int(getattr(trk, "class_id", 0)),
                        class_name=cls_name,
                        position=(float(pt[0]), float(pt[1])),
                    )
                    self.events.append(evt)
                    new_events.append(evt)

            elif prev_side == "B" and side == "A" and self.cfg.bidirectional:
                if tid not in self._counted_reverse:
                    self._counted_reverse.add(tid)
                    self.reverse_count += 1
                    cls_name = getattr(trk, "class_name", "object")
                    self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                    evt = CountEvent(
                        track_id=tid,
                        timestamp_s=timestamp_s,
                        frame_idx=frame_idx,
                        direction="reverse",
                        class_id=int(getattr(trk, "class_id", 0)),
                        class_name=cls_name,
                        position=(float(pt[0]), float(pt[1])),
                    )
                    self.events.append(evt)
                    new_events.append(evt)

        return new_events

    def _update_zone(self, tracks: list[Any], timestamp_s: float, frame_idx: int) -> list[CountEvent]:
        """Count tracks that enter the configured counting screen polygon from outside."""
        assert self._zone_poly is not None
        new_events: list[CountEvent] = []

        for trk in tracks:
            tid = int(trk.track_id)
            pt = trk.ref_point
            inside = cv2.pointPolygonTest(self._zone_poly, (float(pt[0]), float(pt[1])), False) >= 0.0
            state = "IN" if inside else "OUT"

            prev_state = self._last_clear_side.get(tid)
            if prev_state is None:
                self._last_clear_side[tid] = state
                continue

            if prev_state == state:
                continue

            self._last_clear_side[tid] = state
            if prev_state == "OUT" and state == "IN":
                if getattr(trk, "age", self.cfg.min_track_age) < self.cfg.min_track_age:
                    continue
                if tid not in self._counted_forward:
                    self._counted_forward.add(tid)
                    self.forward_count += 1
                    cls_name = getattr(trk, "class_name", "object")
                    self.class_counts[cls_name] = self.class_counts.get(cls_name, 0) + 1
                    evt = CountEvent(
                        track_id=tid,
                        timestamp_s=timestamp_s,
                        frame_idx=frame_idx,
                        direction="zone_entry",
                        class_id=int(getattr(trk, "class_id", 0)),
                        class_name=cls_name,
                        position=(float(pt[0]), float(pt[1])),
                    )
                    self.events.append(evt)
                    new_events.append(evt)

        return new_events
