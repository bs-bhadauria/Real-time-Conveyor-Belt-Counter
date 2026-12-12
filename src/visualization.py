"""Frame overlays for detections, tracks, counting line, speeds, belt ROI, and optical flow."""

from __future__ import annotations

from typing import Any, Optional
import cv2
import numpy as np

from src.belt_speed import BeltSpeedEstimate
from src.calibration import CalibrationProfile
from src.object_speed import ObjectSpeedEstimate


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    palette = [
        (46, 204, 113),
        (52, 152, 219),
        (230, 126, 34),
        (155, 89, 182),
        (26, 188, 156),
        (241, 196, 15),
        (231, 76, 60),
    ]
    return palette[track_id % len(palette)]


def draw_overlays(
    frame_bgr: np.ndarray,
    calibration: CalibrationProfile,
    tracks: list[Any],
    object_speeds: dict[int, ObjectSpeedEstimate],
    belt_estimate: Optional[BeltSpeedEstimate],
    total_count: int,
    fps: float,
    show_belt_roi: bool = True,
    show_optical_flow: bool = True,
    count_flash_frames: int = 0,
    gate_half_width_px: float = 12.0,
    bidirectional: bool = False,
    counted_ids: Optional[set[int]] = None,
) -> np.ndarray:
    """Return an annotated copy of `frame_bgr` with all monitoring overlays."""
    canvas = frame_bgr.copy()

    # 1. Belt ROI polygon
    if show_belt_roi and calibration.belt_roi_polygon and len(calibration.belt_roi_polygon) >= 3:
        poly = np.asarray(calibration.belt_roi_polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [poly], isClosed=True, color=(200, 180, 50), thickness=1)

    # 2. Optical flow vectors on belt surface
    if show_optical_flow and belt_estimate is not None and belt_estimate.flow_vectors is not None:
        for old_pt, new_pt in belt_estimate.flow_vectors:
            p0 = (int(round(old_pt[0])), int(round(old_pt[1])))
            p1 = (int(round(new_pt[0])), int(round(new_pt[1])))
            cv2.circle(canvas, p1, 2, (0, 255, 255), -1)
            cv2.line(canvas, p0, p1, (0, 200, 255), 1)

    # 3. Virtual counting screen (polygon) OR counting line/gate
    if calibration.counting_zone_polygon and len(calibration.counting_zone_polygon) >= 3:
        screen_poly = np.asarray(calibration.counting_zone_polygon, dtype=np.int32).reshape(-1, 1, 2)
        screen_color = (80, 255, 100) if count_flash_frames > 0 else (40, 200, 60)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [screen_poly], screen_color)
        alpha = 0.38 if count_flash_frames > 0 else 0.28
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
        cv2.polylines(canvas, [screen_poly], isClosed=True, color=screen_color, thickness=2)

        # Highlight base contact edge (lowest two vertices) so wall feels grounded on the belt
        pts_sorted = sorted(calibration.counting_zone_polygon, key=lambda p: p[1], reverse=True)
        b1 = (int(round(pts_sorted[0][0])), int(round(pts_sorted[0][1])))
        b2 = (int(round(pts_sorted[1][0])), int(round(pts_sorted[1][1])))
        cv2.line(canvas, b1, b2, (220, 255, 220), 3, cv2.LINE_AA)

        # 3D depth-occlusion: objects whose base (y2) is closer to the camera than the wall's base
        # are restored on top of the green wall so the wall appears inserted *between* cartons.
        wall_base_y = max(b1[1], b2[1]) * 0.5 + min(b1[1], b2[1]) * 0.5
        fh, fw = frame_bgr.shape[:2]
        for trk in tracks:
            tx1, ty1, tx2, ty2 = [int(round(v)) for v in trk.bbox]
            if ty2 > wall_base_y:
                rx1, ry1 = max(0, tx1), max(0, ty1)
                rx2, ry2 = min(fw, tx2), min(fh, ty2)
                if rx2 > rx1 and ry2 > ry1:
                    canvas[ry1:ry2, rx1:rx2] = frame_bgr[ry1:ry2, rx1:rx2]

        top_pt = min(calibration.counting_zone_polygon, key=lambda p: p[1])
        cv2.putText(
            canvas,
            "COUNTING SCREEN",
            (int(round(top_pt[0])) + 6, max(24, int(round(top_pt[1])) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            screen_color,
            2,
            cv2.LINE_AA,
        )
    else:
        p1_f = np.array(calibration.counting_line.p1, dtype=np.float64)
        p2_f = np.array(calibration.counting_line.p2, dtype=np.float64)
        normal = calibration.counting_line.normal_unit()
        line_color = (0, 255, 100) if count_flash_frames > 0 else (0, 140, 255)

        if gate_half_width_px >= 2.0:
            gate_poly = np.array(
                [
                    p1_f - normal * gate_half_width_px,
                    p2_f - normal * gate_half_width_px,
                    p2_f + normal * gate_half_width_px,
                    p1_f + normal * gate_half_width_px,
                ],
                dtype=np.int32,
            )
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [gate_poly], line_color)
            cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
            cv2.polylines(canvas, [gate_poly], isClosed=True, color=line_color, thickness=1)

        p1 = (int(round(p1_f[0])), int(round(p1_f[1])))
        p2 = (int(round(p2_f[0])), int(round(p2_f[1])))
        cv2.line(canvas, p1, p2, line_color, 2)

        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        arrow_end = (int(round(mid[0] + normal[0] * 30)), int(round(mid[1] + normal[1] * 30)))
        cv2.arrowedLine(canvas, mid, arrow_end, line_color, 2, tipLength=0.35)
        if bidirectional:
            arrow_rev = (int(round(mid[0] - normal[0] * 30)), int(round(mid[1] - normal[1] * 30)))
            cv2.arrowedLine(canvas, mid, arrow_rev, line_color, 2, tipLength=0.35)

    # 4. Tracked objects: bounding box, trajectory tail, ID, and speed
    for trk in tracks:
        tid = int(trk.track_id)
        x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox]
        color = _color_for_id(tid)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Trajectory tail
        if len(trk.history) >= 2:
            pts = np.array([[int(round(p[0])), int(round(p[1]))] for _, p in trk.history[-15:]], dtype=np.int32)
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, color, 2)

        spd_est = object_speeds.get(tid)
        if spd_est is not None and spd_est.speed is not None:
            spd_txt = f"{spd_est.speed:.2f} {spd_est.unit}"
        elif spd_est is not None:
            spd_txt = spd_est.status
        else:
            spd_txt = "..."

        is_counted = counted_ids is not None and tid in counted_ids
        tag = " [Counted]" if is_counted else ""
        label = f"ID:{tid} {getattr(trk, 'class_name', 'obj')} | {spd_txt}{tag}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        cv2.putText(canvas, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    # 5. Top-left HUD summary box
    if belt_estimate is None:
        belt_str = "Belt: --"
    elif belt_estimate.speed is not None:
        belt_str = f"Belt: {belt_estimate.speed:.2f} {belt_estimate.unit} ({belt_estimate.status})"
    else:
        belt_str = f"Belt: {belt_estimate.status}"

    hud_lines = [
        f"Count: {total_count}",
        belt_str,
        f"Active Tracks: {len(tracks)} | FPS: {fps:.1f}",
    ]
    cv2.rectangle(canvas, (10, 10), (420, 92), (20, 20, 20), -1)
    cv2.rectangle(canvas, (10, 10), (420, 92), (80, 80, 80), 1)
    for idx, line in enumerate(hud_lines):
        cv2.putText(
            canvas,
            line,
            (20, 34 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (245, 245, 245),
            2 if idx == 0 else 1,
            cv2.LINE_AA,
        )

    return canvas
