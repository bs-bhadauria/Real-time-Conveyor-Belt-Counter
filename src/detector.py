"""YOLO11n object detector wrapper with CUDA device selection and ROI offset handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from ultralytics import YOLO

from src.configuration import DetectorConfig


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in full-frame pixels
    confidence: float
    class_id: int
    class_name: str


def resolve_device(requested: str = "auto") -> str:
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


class ObjectDetector:
    """Lightweight Ultralytics YOLO detector."""

    def __init__(self, cfg: DetectorConfig | None = None) -> None:
        self.cfg = cfg or DetectorConfig()
        self.device = resolve_device(self.cfg.device)
        model_path = Path(self.cfg.model_path)
        model_ref = str(model_path) if model_path.exists() else model_path.name
        self.model = YOLO(model_ref)
        self.model.to(self.device)
        self.names: dict[int, str] = getattr(self.model, "names", {}) or {}

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi: Optional[list[int]] = None,
    ) -> list[Detection]:
        """Run object detection and return full-frame Detection objects."""
        active_roi = roi if roi is not None else self.cfg.roi
        offset_x, offset_y = 0, 0
        infer_img = frame_bgr

        if active_roi is not None:
            x1, y1, x2, y2 = [int(v) for v in active_roi]
            h, w = frame_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                infer_img = frame_bgr[y1:y2, x1:x2]
                offset_x, offset_y = x1, y1

        predict_kwargs = dict(
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            imgsz=self.cfg.imgsz,
            classes=self.cfg.classes,
            device=self.device,
            verbose=False,
        )
        if self.cfg.half and self.device.startswith("cuda"):
            predict_kwargs["half"] = True

        results = self.model.predict(infer_img, **predict_kwargs)

        detections: list[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, clss):
            fx1 = float(box[0]) + offset_x
            fy1 = float(box[1]) + offset_y
            fx2 = float(box[2]) + offset_x
            fy2 = float(box[3]) + offset_y
            cls_name = str(self.names.get(int(cls_id), f"cls_{int(cls_id)}"))
            detections.append(
                Detection(
                    bbox=(fx1, fy1, fx2, fy2),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=cls_name,
                )
            )
        return detections
