# Guardex AI — Implemented System Summary & Technical Documentation

This document summarizes the working architecture, implemented features, design decisions, and verified evaluation results for the **Real-Time Conveyor Belt Monitoring System** (`Task 1`).

---

## 1. End-to-End Working Overview

The system processes conveyor video frames (from MP4/AVI files, with a clean interface for live camera/RTSP streams) and produces three live measurements:
1. **Total Unique Objects Passed** across a configurable virtual counting line.
2. **Individual Speed of Each Tracked Object** (`m/s` when calibrated, `px/s` when uncalibrated).
3. **Independent Conveyor Belt Surface Speed** (`m/s` or `px/s`, plus explicit status states).

### Processing Pipeline per Frame
1. **Frame & Timestamp Acquisition (`src/video_processor.py`):**
   - Reads frames via OpenCV and extracts exact video timestamps (`CAP_PROP_POS_MSEC / 1000.0`, with monotonic `frame_idx / native_fps` fallback). Speeds are always derived from video time rather than wall-clock processing FPS.
2. **Object Detection (`src/detector.py`):**
   - Runs **Ultralytics `YOLO11n`** on CUDA (`cuda:0` on RTX 2050, automatic CPU fallback).
   - Supports optional detection ROI cropping while immediately mapping bounding boxes back to full-frame pixel coordinates.
3. **Multi-Object Tracking (`src/tracker.py`):**
   - Wraps Ultralytics **`BYTETracker`** in a decoupled adapter (`_DetectionsAdapter`) independent of `YOLO.track()`, allowing explicit `.reset()` between videos/sessions and clean unit testing.
   - Maintains a bounded per-track history deque of `(timestamp_s, ref_point)` and track age.
4. **Direction-Aware Object Counting (`src/counter.py`):**
   - Projects each track's reference point onto the configured virtual line segment $P_1 \to P_2$ and computes signed perpendicular distance $d(t) = (p(t) - P_1) \cdot \hat{n}$.
   - Uses a configurable **hysteresis dead zone** (`±hysteresis_px`) so bounding-box jitter near the line cannot cause double counts.
   - Enforces minimum track age (`min_track_age`), segment bounds checking, and `counted_ids` sets so objects spawning past the line or lingering on it are never falsely or repeatedly counted.
5. **Per-Object Speed Estimation (`src/object_speed.py`):**
   - Supports configurable reference points (`center` for overhead views, `bottom_center` for angled views to reduce parallax).
   - Maps image coordinates to physical plane coordinates (`m`) via `src/calibration.py` before computing displacement over a trailing time window (`window_seconds`).
   - Applies Exponential Moving Average (EMA) smoothing and rejects single-step implausible speed jumps (`max_plausible_mps` / `max_plausible_pxs`).
6. **Independent Belt Surface Speed (`src/belt_speed.py`):**
   - Samples Shi-Tomasi corners (`cv2.goodFeaturesToTrack`) inside the configured belt ROI polygon while **dynamically masking out all active object bounding boxes** (dilated by `object_mask_padding`) so passing or slipping objects never corrupt belt velocity.
   - Tracks features with **forward-backward Lucas-Kanade optical flow** (`cv2.calcOpticalFlowPyrLK`), discarding points whose round-trip error exceeds `fb_error_threshold` (`1.5 px`) or that drift onto object masks.
   - Projects valid displacements onto the calibrated belt travel axis and applies **Median Absolute Deviation (MAD)** outlier rejection + EMA smoothing.
   - Confirms belt halts using a noise-floor threshold across `stop_confirm_frames` consecutive frames, explicitly reporting `STOPPED` (`0.00`), `UNAVAILABLE` (insufficient features), `LOW_CONFIDENCE`, `UNCALIBRATED`, or `OK`.
7. **Calibration & Geometry (`src/calibration.py`):**
   - Supports three modes per video: `"homography"` (4+ point perspective transform `cv2.getPerspectiveTransform` / `cv2.findHomography`), `"scale"` (`pixels_per_meter` for overhead views), and `"uncalibrated"` (reports `px/s` and never fabricates `m/s`).
8. **Visualization, CLI, & Dashboard (`src/visualization.py`, `main.py`, `dashboard/app.py`):**
   - Renders bounding boxes, track IDs, trajectory tails, per-object speeds, counting line with crossing flash, belt ROI, optical flow vectors, and HUD metrics.
   - Exports annotated MP4 videos, `events.csv`, and `metrics.csv`.
   - Provides a Streamlit dashboard (`dashboard/app.py`) with video selection/upload, calibration profile selection, live KPIs, per-track speed table, time-series charts, and one-click CSV/MP4 downloads.

---

## 2. Implemented Features Checklist

- [x] **Unique Object Counting:** Direction-aware virtual line, hysteresis dead zone, duplicate prevention, reverse-crossing control, class-wise counts, and timestamped event logging.
- [x] **Per-Object Velocity:** Time-windowed displacement in calibrated plane units (`m/s` or `px/s`), EMA smoothing, outlier rejection, and per-track status.
- [x] **Independent Belt Speed:** Object-masked sparse optical flow with forward-backward consistency, MAD filtering, and honest `STOPPED` / `UNAVAILABLE` / `LOW_CONFIDENCE` / `UNCALIBRATED` states.
- [x] **Camera Calibration:** Per-video YAML profiles supporting planar homography, scalar scale, belt ROI polygons, detector ROI, and counting-line geometry.
- [x] **Performance & Benchmarking:** Per-stage latency breakdown (`detector_ms`, `tracker_ms`, `object_speed_ms`, `belt_speed_ms`), end-to-end FPS, and peak GPU VRAM tracking (`src/metrics.py`, `scripts/run_benchmarks.py`).
- [x] **CLI & Streamlit UI:** Independent headless CLI (`main.py`) and interactive Streamlit dashboard (`dashboard/app.py`).
- [x] **Automated Test Suite:** 15 unit & integration tests (`tests/`) covering calibration, counting, object speed, belt speed + object masking, and end-to-end video processing.

---

## 3. Verified Evaluation & Benchmark Results

All results below were measured in `/home/bsbhadauria/venv` (`Python 3.12.3`, `torch 2.11.0+cu130`) on an **NVIDIA GeForce RTX 2050 Laptop GPU (4096 MiB VRAM)**.

### 3.1 Automated Test Suite
- `PYTHONPATH=. pytest -v`: **15 / 15 passed** in `2.71s`.

### 3.2 Simulated Ground-Truth Scenarios (Clearly Labeled Synthetic Footage)
Generated via `scripts/generate_test_videos.py` (`100 px/m` calibrated scale, `1.00 m/s` ground-truth speed) and evaluated with `scripts/run_benchmarks.py`:

| Scenario | Frames | GT Count | Pred Count | Count Error | Belt Speed MAE | Object Speed MAE | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sim_normal` | 120 | 2 | 2 | 0 | `0.0000 m/s` | `0.0694 m/s` | Constant `1.00 m/s` belt & items |
| `sim_lighting` | 120 | 2 | 2 | 0 | `0.0005 m/s` | `0.0832 m/s` | Sinusoidal brightness oscillation |
| `sim_stop_restart` | 120 | 1 | 1 | 0 | — | — | **100.0%** `STOPPED` detection during halt (`2.2s–3.5s`) |

### 3.3 Real `YOLO11n` CUDA Performance (Headless, 300 Frames Each)

| Video | Resolution | Device | Avg FPS | Detector | Tracker | Belt Flow | Total / Frame | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bottle_detection.mp4` | `640x360` | `cuda:0` | **58.7 FPS** | `14.23 ms` | `0.53 ms` | `1.26 ms` | `16.06 ms` | `79.3 MB` |
| `edgeimpulse_conveyor.mp4` | `1920x1080` | `cuda:0` | **43.1 FPS** | `12.24 ms` | `0.50 ms` | `6.52 ms` | `19.30 ms` | `69.6 MB` |

---

## 4. Known Limitations & Next Steps

1. **Pretrained COCO Domain Gap:** `YOLO11n` COCO weights detect common items (bottles, cups, fruits, boxes/suitcases) reliably, whereas specialized industrial parts (e.g., small metal nuts/bolts in `edgeimpulse_conveyor.mp4`) require custom fine-tuning.
2. **Textureless Belt Surfaces:** Sparse optical flow requires visible belt texture or markings; on uniform featureless belts, the estimator intentionally reports `UNAVAILABLE` instead of fabricating `0.0` or an invented speed.
3. **Controlled Real-World Validation:** Use the recording guide in `README.md` to capture a 15–20s calibrated phone video with physical tape markers (`0.50 m`) and household items (including a stop/restart segment) for final submission demo & physical `m/s` validation.
