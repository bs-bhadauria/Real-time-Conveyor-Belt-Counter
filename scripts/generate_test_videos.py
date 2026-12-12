"""Generate controlled simulated conveyor videos with known ground truth for benchmarking."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from src.calibration import CalibrationProfile, CountingLineConfig, save_calibration


def _make_belt_strip(width: int, height: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strip = rng.integers(35, 95, size=(height, width, 3), dtype=np.uint8)
    # Add realistic belt ribs/markers every 40 px
    for x in range(0, width, 40):
        cv2.line(strip, (x, 0), (x, height), (120, 120, 120), 2)
        cv2.circle(strip, (x + 20, height // 2), 3, (150, 150, 150), -1)
    return strip


def generate_conveyor_clip(
    output_path: Path,
    mode: str = "normal",
    width: int = 640,
    height: int = 360,
    fps: float = 20.0,
    duration_s: float = 6.0,
) -> dict:
    """Create a synthetic conveyor clip with known belt speed and object count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(fps * duration_s)
    belt_y1, belt_y2 = 70, 290
    belt_h = belt_y2 - belt_y1
    strip = _make_belt_strip(width, belt_h)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # 100 px = 1.0 m -> 60 px/s = 0.60 m/s
    belt_offset = 0.0
    # 4 objects spaced evenly entering from left
    obj_positions = [-60.0, -220.0, -380.0, -540.0]
    obj_w, obj_h = 56, 56

    for f in range(n_frames):
        t = f / fps
        if mode == "normal":
            px_per_sec = 100.0  # 1.00 m/s
        elif mode == "stop_restart":
            if t < 1.8:
                px_per_sec = 100.0
            elif t < 3.6:
                px_per_sec = 0.0
            else:
                px_per_sec = 100.0
        elif mode == "lighting":
            px_per_sec = 100.0
        else:
            px_per_sec = 100.0

        dx = px_per_sec / fps
        belt_offset = (belt_offset + dx) % width

        frame = np.full((height, width, 3), 28, dtype=np.uint8)
        shift_int = int(round(belt_offset))
        rolled_belt = np.roll(strip, shift_int, axis=1)
        frame[belt_y1:belt_y2, :] = rolled_belt

        # Belt rails
        cv2.line(frame, (0, belt_y1), (width, belt_y1), (180, 180, 190), 3)
        cv2.line(frame, (0, belt_y2), (width, belt_y2), (180, 180, 190), 3)

        # Update & draw objects
        for i in range(len(obj_positions)):
            obj_positions[i] += dx
            ox = int(round(obj_positions[i]))
            oy = 150 + (i % 2) * 15
            if ox + obj_w > 0 and ox < width:
                cv2.rectangle(frame, (ox, oy), (ox + obj_w, oy + obj_h), (40, 130, 210), -1)
                cv2.rectangle(frame, (ox, oy), (ox + obj_w, oy + obj_h), (230, 230, 230), 2)

        if mode == "lighting":
            # Smooth brightness oscillation + shadow band
            factor = 0.65 + 0.35 * np.sin(2.0 * np.pi * t / 3.0)
            frame = np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        writer.write(frame)

    writer.release()

    cal = CalibrationProfile(
        name=output_path.stem,
        frame_width=width,
        frame_height=height,
        mode="scale",
        pixels_per_meter=100.0,
        belt_direction=(1.0, 0.0),
        belt_roi_polygon=[[20, belt_y1 + 10], [width - 20, belt_y1 + 10], [width - 20, belt_y2 - 10], [20, belt_y2 - 10]],
        counting_line=CountingLineConfig(p1=(320.0, belt_y1), p2=(320.0, belt_y2), direction_vector=(1.0, 0.0)),
    )
    save_calibration(cal, Path("configs/calibration") / f"{output_path.stem}.yaml")
    return {"video": str(output_path), "mode": mode, "frames": n_frames, "fps": fps}


if __name__ == "__main__":
    for m in ("normal", "stop_restart", "lighting"):
        info = generate_conveyor_clip(Path(f"videos/samples/sim_{m}.mp4"), mode=m)
        print("Generated:", info)
