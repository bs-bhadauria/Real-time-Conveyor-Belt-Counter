# Guardex AI — Real-Time Conveyor Belt Monitoring System

A modular, edge-friendly computer vision pipeline that monitors a conveyor belt from video or camera feeds and outputs three live measurements:
1. **Total unique objects passed** across a configurable 3D counting screen or virtual line.
2. **Individual speed of each tracked object** (`m/s` when calibrated, or `px/s` when uncalibrated).
3. **Independent conveyor belt surface speed** via object-masked Lucas-Kanade sparse optical flow.

---

## Live Demo

![Guardex AI — Live Conveyor Belt Monitoring Demo](assets/demo.gif)

*Live Streamlit dashboard showing interactive 3D counting screen placement (drag, resize, 360° rotate with depth occlusion), real-time parcel counting, per-object velocity, independent optical-flow belt speed, and live analytics.*

---

## Architecture & Module Responsibilities

```text
Input Video / Stream
        │
        ▼
[src/video_processor.py] ──► Frame + Video Timestamp (CAP_PROP_POS_MSEC)
        │
        ├──► [src/detector.py]      (Ultralytics YOLO11n on CUDA/CPU + ROI offset)
        │           ▼
        │    [src/tracker.py]       (Decoupled ByteTrack + per-track history)
        │           ├──► [src/counter.py]       (Signed-distance line, hysteresis, dedup)
        │           └──► [src/object_speed.py]  (Windowed plane displacement + EMA)
        │
        └──► [src/belt_speed.py]    (Object-masked Shi-Tomasi + Fwd-Bwd PyrLK + MAD)
        │
        ▼
[src/calibration.py] (Homography / Scale / Uncalibrated) + [src/visualization.py]
        │
        ├──► CLI (`main.py`) ──► Annotated MP4, Events CSV, Metrics CSV
        └──► Dashboard (`dashboard/app.py`) ──► Live Streamlit UI
```

- `src/configuration.py`: YAML config dataclasses & validation (`configs/default.yaml`).
- `src/calibration.py`: Planar homography (`cv2.getPerspectiveTransform`), scalar `pixels_per_meter`, or honest `uncalibrated` mode, plus belt ROI polygon and counting-line geometry.
- `src/detector.py`: `YOLO11n` inference wrapper with CUDA auto-selection and full-frame ROI coordinate mapping.
- `src/tracker.py`: Decoupled `BYTETracker` wrapper with explicit `.reset()` per video and timestamped track history.
- `src/counter.py`: Direction-aware virtual line crossing with hysteresis dead zone (`hysteresis_px`), minimum track age, and duplicate-ID prevention.
- `src/object_speed.py`: Time-windowed velocity estimation in calibrated plane coordinates with EMA smoothing and outlier rejection.
- `src/belt_speed.py`: Independent belt surface speed using dilated object-box masking, forward-backward Lucas-Kanade optical flow consistency, belt-axis projection, MAD outlier rejection, and noise-floor `STOPPED` detection.
- `src/metrics.py`: Per-stage latency, FPS, count error, and speed MAE helpers.
- `src/video_processor.py`: End-to-end orchestrator, CSV/MP4 export, and streaming generator for the dashboard.
- `dashboard/app.py`: Streamlit monitoring dashboard.

---

## Setup (Ubuntu / WSL Python 3.12 + CUDA)

```bash
source /home/bsbhadauria/venv/bin/activate
pip install -r requirements.txt
```

Verify CUDA availability:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Running the Pipeline

### 1. Command-Line Interface (`main.py`)
```bash
python main.py --video videos/samples/sim_normal.mp4 --calibration configs/calibration/sim_normal.yaml
```
Optional flags:
- `--max-frames 300`: Limit processed frames for quick benchmarking.
- `--no-save-video`: Benchmark pure pipeline FPS without MP4 encoding overhead.

### 2. Streamlit Dashboard (`dashboard/app.py`)
```bash
streamlit run dashboard/app.py
```

### 3. Unit & Integration Tests
```bash
PYTHONPATH=. pytest -v
```

---

## Calibration & Controlled Ground-Truth Recording Guide

To report physical speeds in **m/s** instead of **px/s**:
1. Place two visible markers (e.g., painter's tape) at a known physical distance `L` (e.g., `0.50 m`) along the moving surface.
2. For an **overhead camera**, set `mode: "scale"` and `pixels_per_meter: <measured_pixels / L>` in `configs/calibration/<video_name>.yaml`.
3. For an **angled camera**, measure 4 corners of a known rectangle on the belt plane (`src_points` in pixels, `dst_points_m` in metres) and set `mode: "homography"` with `reference_point_mode: "bottom_center"`.
4. To record a 15–20 second controlled test video with your phone:
   - Fix the phone on a stand/tripod above or angled at a moving surface (e.g., treadmill, sliding mat, or pulled cardboard sheet with a ruler/tape).
   - Move 4–6 COCO-detectable items (e.g., water bottles, cups, apples, books) across the surface, including a **slowdown → stop → restart** segment.
   - Save the MP4 in `videos/input/` and create its matching calibration YAML in `configs/calibration/`.

---

## Documentation & Benchmarks

- Full technical walkthrough, feature checklist, and verified benchmark tables: [docs/SYSTEM_SUMMARY.md](docs/SYSTEM_SUMMARY.md)
- Latest benchmark output JSON: `runs/evaluation/benchmark_results.json`

### Verified Summary (RTX 2050 Laptop GPU, `cuda:0`)
- **Automated Tests (`pytest -v`):** `15 / 15` passed (`2.71s`)
- **Real `YOLO11n` CUDA Throughput:** `58.7 FPS` on `640x360` (`79.3 MB` VRAM) and `43.1 FPS` on `1920x1080` (`69.6 MB` VRAM)
- **Simulated Ground-Truth Accuracy:** `0` count error across `sim_normal`, `sim_lighting`, and `sim_stop_restart`; belt speed MAE `<= 0.0005 m/s`; `100.0%` `STOPPED` detection during belt halt.

---

## Known Limitations
- **Pretrained COCO classes:** `YOLO11n` pretrained on COCO detects common objects (bottles, cups, fruits, boxes/suitcases, etc.) out of the box; specialized industrial parts (e.g., small metal nuts/bolts) require custom fine-tuning.
- **Textureless belts:** Optical flow requires visible belt surface texture or markings; on completely uniform, featureless belts, `belt_speed.py` honestly reports `UNAVAILABLE` rather than fabricating a speed.
- **Fixed camera assumption:** The current optical-flow estimator assumes a stationary camera.
