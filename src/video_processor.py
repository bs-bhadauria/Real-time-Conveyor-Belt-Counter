"""End-to-end video processing orchestrator, timestamp handling, and CSV/video export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Iterator, Optional
import cv2
import numpy as np
import pandas as pd

from src.belt_speed import BeltSpeedEstimate, BeltSpeedEstimator
from src.calibration import CalibrationProfile
from src.configuration import AppConfig
from src.counter import CountEvent, LineCounter
from src.detector import ObjectDetector
from src.metrics import FrameTiming, PerformanceMonitor
from src.object_speed import ObjectSpeedEstimate, ObjectSpeedEstimator
from src.tracker import ObjectTracker, Track
from src.visualization import draw_overlays


@dataclass
class FrameResult:
    frame_idx: int
    timestamp_s: float
    annotated_frame: np.ndarray
    tracks: list[Track]
    object_speeds: dict[int, ObjectSpeedEstimate]
    belt_estimate: BeltSpeedEstimate
    total_count: int
    new_events: list[CountEvent]
    fps: float


def inspect_video(video_path: str | Path) -> dict[str, float | int | str]:
    """Read basic video metadata without processing frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        return {
            "path": str(video_path),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": duration_s,
        }
    finally:
        cap.release()


class VideoProcessor:
    """Orchestrates detection, tracking, counting, object speed, belt speed, and export."""

    def __init__(
        self,
        config: AppConfig,
        calibration: CalibrationProfile,
        detector: Optional[ObjectDetector] = None,
    ) -> None:
        self.config = config
        self.calibration = calibration
        self.detector = detector or ObjectDetector(config.detector)
        self.tracker = ObjectTracker(config.tracker, reference_point_mode=calibration.reference_point_mode)
        self.counter = LineCounter(
            calibration.counting_line,
            config.counter,
            counting_zone_polygon=calibration.counting_zone_polygon if calibration.use_zone_entry_counting else None,
        )
        self.object_speed = ObjectSpeedEstimator(calibration, config.object_speed)
        self.belt_speed = BeltSpeedEstimator(calibration, config.belt_speed)
        self.perf = PerformanceMonitor()

    def reset(self) -> None:
        self.tracker.reset()
        self.counter.reset()
        self.object_speed.reset()
        self.belt_speed.reset()

    def iter_process_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
        show_belt_roi: bool = True,
        show_optical_flow: bool = True,
    ) -> Iterator[FrameResult]:
        """Yield FrameResult for each frame in `video_path`."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        self.reset()
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if native_fps <= 1e-3:
            native_fps = 30.0
        self.tracker.set_frame_rate(native_fps)
        self.perf.start_run()

        frame_idx = 0
        prev_ts = -1.0
        flash_frames = 0

        try:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret:
                    break

                t_frame_start = time.perf_counter()

                # Reliable video timestamp (prefer POS_MSEC when monotonically advancing)
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                ts = pos_msec / 1000.0 if pos_msec > 0.0 else frame_idx / native_fps
                if ts <= prev_ts:
                    ts = frame_idx / native_fps
                    if ts <= prev_ts:
                        ts = prev_ts + (1.0 / native_fps)
                prev_ts = ts

                # 1. Object Detection
                t0 = time.perf_counter()
                roi = self.calibration.detector_roi or self.config.detector.roi
                detections = self.detector.detect(frame, roi=roi)
                t_det = (time.perf_counter() - t0) * 1000.0

                # 2. Multi-Object Tracking
                t0 = time.perf_counter()
                tracks = self.tracker.update(detections, ts)
                t_trk = (time.perf_counter() - t0) * 1000.0

                # 3. Line Counting
                t0 = time.perf_counter()
                new_events = self.counter.update(tracks, ts, frame_idx)
                t_cnt = (time.perf_counter() - t0) * 1000.0
                if new_events:
                    flash_frames = 6
                elif flash_frames > 0:
                    flash_frames -= 1

                # 4. Object Speed
                t0 = time.perf_counter()
                obj_speeds = self.object_speed.update(tracks, ts)
                t_ospd = (time.perf_counter() - t0) * 1000.0

                # 5. Belt Speed (masking out active object boxes)
                t0 = time.perf_counter()
                obj_bboxes = [t.bbox for t in tracks]
                belt_est = self.belt_speed.update(frame, ts, obj_bboxes)
                t_bspd = (time.perf_counter() - t0) * 1000.0

                t_total = (time.perf_counter() - t_frame_start) * 1000.0
                self.perf.record_frame(
                    FrameTiming(
                        detector_ms=t_det,
                        tracker_ms=t_trk,
                        counter_ms=t_cnt,
                        object_speed_ms=t_ospd,
                        belt_speed_ms=t_bspd,
                        total_ms=t_total,
                    )
                )

                annotated = draw_overlays(
                    frame_bgr=frame,
                    calibration=self.calibration,
                    tracks=tracks,
                    object_speeds=obj_speeds,
                    belt_estimate=belt_est,
                    total_count=self.counter.total_count,
                    fps=self.perf.current_fps,
                    show_belt_roi=show_belt_roi,
                    show_optical_flow=show_optical_flow,
                    count_flash_frames=flash_frames,
                    gate_half_width_px=self.config.counter.hysteresis_px,
                    bidirectional=self.config.counter.bidirectional,
                    counted_ids=self.counter.counted_ids,
                )

                yield FrameResult(
                    frame_idx=frame_idx,
                    timestamp_s=ts,
                    annotated_frame=annotated,
                    tracks=tracks,
                    object_speeds=obj_speeds,
                    belt_estimate=belt_est,
                    total_count=self.counter.total_count,
                    new_events=new_events,
                    fps=self.perf.current_fps,
                )
                frame_idx += 1
        finally:
            self.perf.stop_run()
            cap.release()

    def process_video(
        self,
        video_path: str | Path,
        output_video_path: Optional[str | Path] = None,
        events_csv_path: Optional[str | Path] = None,
        metrics_csv_path: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
        progress_callback: Optional[Callable[[FrameResult], None]] = None,
    ) -> dict:
        """Process a complete video, optionally writing annotated MP4 and CSV logs."""
        meta = inspect_video(video_path)
        writer: Optional[cv2.VideoWriter] = None

        if output_video_path is not None:
            out_p = Path(output_video_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(out_p),
                fourcc,
                float(meta["fps"]),
                (int(meta["width"]), int(meta["height"])),
            )

        frame_rows: list[dict] = []
        try:
            for res in self.iter_process_video(video_path, max_frames=max_frames):
                if writer is not None:
                    writer.write(res.annotated_frame)
                if progress_callback is not None:
                    progress_callback(res)

                valid_obj_spds = [
                    e.speed for e in res.object_speeds.values() if e.speed is not None
                ]
                avg_obj_spd = float(np.mean(valid_obj_spds)) if valid_obj_spds else None
                frame_rows.append(
                    {
                        "frame_idx": res.frame_idx,
                        "timestamp_s": round(res.timestamp_s, 4),
                        "total_count": res.total_count,
                        "active_tracks": len(res.tracks),
                        "avg_object_speed": round(avg_obj_spd, 4) if avg_obj_spd is not None else None,
                        "belt_speed": round(res.belt_estimate.speed, 4)
                        if res.belt_estimate.speed is not None
                        else None,
                        "belt_status": res.belt_estimate.status,
                        "speed_unit": res.belt_estimate.unit,
                        "belt_valid_features": res.belt_estimate.valid_features,
                        "fps": round(res.fps, 2),
                    }
                )
        finally:
            if writer is not None:
                writer.release()

        if events_csv_path is not None:
            ev_p = Path(events_csv_path)
            ev_p.parent.mkdir(parents=True, exist_ok=True)
            ev_rows = [
                {
                    "track_id": e.track_id,
                    "timestamp_s": round(e.timestamp_s, 4),
                    "frame_idx": e.frame_idx,
                    "direction": e.direction,
                    "class_id": e.class_id,
                    "class_name": e.class_name,
                    "x": round(e.position[0], 2),
                    "y": round(e.position[1], 2),
                }
                for e in self.counter.events
            ]
            pd.DataFrame(ev_rows).to_csv(ev_p, index=False)

        if metrics_csv_path is not None:
            m_p = Path(metrics_csv_path)
            m_p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(frame_rows).to_csv(m_p, index=False)

        summary = self.perf.summary()
        summary.update(
            {
                "video": str(video_path),
                "total_count": self.counter.total_count,
                "forward_count": self.counter.forward_count,
                "reverse_count": self.counter.reverse_count,
                "device": self.detector.device,
                "calibrated": self.calibration.is_calibrated,
                "speed_unit": self.calibration.speed_unit,
            }
        )
        return summary
