# Guardex AI --- Real-Time Conveyor Belt Monitoring System

## Project Brief, Technical Strategy, and Implementation Requirements

**Purpose:** This document is the source of truth for planning and
implementing the Guardex AI Computer Vision & AI internship assignment.
Use it as the project brief in Google Antigravity.

**Important instruction for Antigravity:** First study this document and
the available project/workspace context. Produce a comprehensive,
technically sound implementation plan with architecture, milestones,
file structure, dependencies, testing strategy, risks, and acceptance
criteria. Do not begin a large implementation until the plan has been
presented and reviewed. After the plan is approved, implement the system
incrementally, test each module, and document actual results. Do not
claim a feature or metric works unless it has been run and verified.

------------------------------------------------------------------------

# 1. Assignment Context

The assignment is from **Guardex AI --- Computer Vision & AI role**.

A CCTV camera monitors a factory conveyor belt. The system must provide
three live measurements:

1.  **How many objects have passed** a defined point on the conveyor.
2.  **The speed of each object** moving on the conveyor.
3.  **The speed of the conveyor belt itself.**

The assignment specifically asks us to consider real-world operating
conditions, including:

-   Objects touching or partially occluding one another.
-   Uneven spacing between objects.
-   The belt slowing down.
-   The belt stopping and restarting.
-   Changing lighting conditions.

The expected submission includes:

-   Source code.
-   A video showing the system running.
-   A short plan of action.
-   A few lines explaining the work in our own words.

The company emphasizes sensible model selection and real-time
performance suitable for edge devices. The solution should therefore
avoid unnecessarily heavy models and should demonstrate measured
performance rather than relying on assumptions.

------------------------------------------------------------------------

# 2. Project Goal

Build an end-to-end, video-based conveyor monitoring system that
processes recorded conveyor videos initially and can be structured to
support a live camera/CCTV stream later.

The system should:

-   Detect individual objects on the conveyor.
-   Track each object across consecutive frames with a persistent
    identity.
-   Count each object once when it crosses a configurable virtual
    counting line.
-   Estimate the speed of each tracked object.
-   Independently estimate the speed of the conveyor belt surface.
-   Display all three required measurements in a usable real-time
    dashboard.
-   Handle common variations and failure cases as robustly as reasonably
    possible.
-   Run locally on the available laptop hardware.
-   Be tested on multiple conveyor videos and different operating
    conditions.

This is not intended to be only an object-detection demonstration. It
should be a modular industrial computer-vision monitoring prototype.

------------------------------------------------------------------------

# 3. Available Hardware and Development Environment

The development laptop has:

-   **GPU:** NVIDIA RTX 2050 laptop GPU.
-   **RAM:** 16 GB.
-   **Previous experience:** ResNet50 architecture has already been
    trained and used for inference on this laptop successfully.

This suggests that a lightweight detector and conventional OpenCV
processing are a reasonable starting point. However, do not assume
performance or available VRAM without checking the actual machine.

Before implementation:

1.  Inspect the NVIDIA GPU, driver, CUDA compatibility, and available
    VRAM.
2.  Install a compatible CUDA-enabled PyTorch build.
3.  Verify that PyTorch can see and use the GPU.
4.  Benchmark actual inference speed and memory usage.
5.  Keep the pipeline efficient enough for the available hardware.

Use a dedicated Python environment for this project so that existing
project environments are not disturbed.

A Python 3.11 environment is a reasonable starting point, subject to
package compatibility.

------------------------------------------------------------------------

# 4. Agreed Initial Scope and Working Assumptions

The initial choices are:

-   **Camera footage:** Support both fixed/overhead and angled camera
    footage. Begin with a fixed-camera assumption for the first working
    pipeline, but design calibration and configuration so that angled
    footage can be handled when sufficient reference information is
    available.
-   **Object types:** The exact object categories are not yet decided.
    Inspect the available videos first. Start with generic object
    detection or a single custom `object` class if appropriate. Add
    multiple classes only if the videos and assignment requirements
    justify them.
-   **Video sources:** Use both publicly available conveyor
    videos/datasets and our own recordings where possible.
-   **Initial input:** Uploaded/local video files (MP4/AVI and other
    OpenCV-supported formats).
-   **Future input:** Webcam or CCTV/RTSP stream, if time and setup
    permit.
-   **Initial execution:** Local inference on the laptop GPU.
-   **Deployment direction:** Keep the architecture edge-friendly, but
    do not prematurely optimize for a specific edge device that has not
    been supplied.

These are initial assumptions, not facts about every video. Inspect each
video before selecting calibration, ROI, object classes, or
model-training requirements.

------------------------------------------------------------------------

# 5. Required Outputs and Their Definitions

## 5.1 Total object count

Display the number of unique objects that have passed a configurable
virtual counting line in the configured direction.

The counter must not increase on every frame in which an object is
detected. Each tracked object should be counted at most once for the
selected counting event and direction.

Useful additional information:

-   Current total count.
-   Optional count by class, if multiple classes are used.
-   Optional count in the reverse direction.
-   Count events with timestamps and track IDs.

## 5.2 Individual object speed

Estimate the movement speed of each tracked object.

The system should display, where practical:

-   Track ID.
-   Object class.
-   Current or smoothed speed.
-   Measurement confidence/status.

The object speed must be derived from the object's movement over time.
It must not be assumed to be equal to belt speed.

Objects may slip, pause, move differently, or become temporarily
occluded.

## 5.3 Conveyor belt speed

Estimate the movement speed of the belt surface independently of object
motion.

The belt speed must not be calculated merely by averaging detected
object speeds. Objects may slip or remain stationary while the belt
moves.

If the belt's visual motion cannot be measured reliably, report an
unavailable/low-confidence state rather than inventing a speed or
silently reporting zero.

------------------------------------------------------------------------

# 6. Proposed High-Level Architecture

The proposed pipeline is:

``` text
Input video / webcam / CCTV stream
                |
                v
       OpenCV video reader
                |
                v
   Frame preprocessing and ROI
                |
                v
       YOLO object detector
                |
                v
       ByteTrack multi-object tracker
                |
        +-------+--------+
        |                |
        v                v
 Object analytics    Belt analytics
        |                |
        v                v
 Counting line       Optical flow
 Track history       Surface motion
 Object velocity     Belt velocity
        |                |
        +-------+--------+
                |
                v
 Calibration, smoothing, validation,
 confidence and event processing
                |
                v
       Monitoring dashboard
                |
                v
 Processed video, metrics and CSV output
```

The design should be modular. Detection, tracking, counting, object
speed, belt speed, calibration, video I/O, visualization, and dashboard
code should have separate responsibilities.

------------------------------------------------------------------------

# 7. Object Detection Model Selection

## Recommended starting model: YOLO11n

Start with **Ultralytics YOLO11n (Nano)** and pretrained weights.

Reasons:

-   Lightweight compared with larger detector variants.
-   Designed for efficient object detection.
-   Produces bounding boxes, classes, and confidence scores.
-   Supports custom dataset fine-tuning.
-   Integrates with Ultralytics tracking APIs.
-   Suitable for benchmarking on the RTX 2050 laptop GPU.

Start with pretrained COCO weights to establish a baseline. Do not
assume COCO classes will detect every industrial product reliably.

After inspecting the videos:

1.  Identify the object types and visual variation.
2.  Run pretrained weights on representative frames.
3.  Evaluate missed detections, merged objects, false detections, and
    confidence.
4.  If required, annotate representative images and train/fine-tune a
    custom model.
5.  Compare detection accuracy and speed before selecting final weights.

If all items are treated identically, a single class named `object` may
be sufficient. If product categories matter, define separate classes
based on the actual footage.

YOLO26n may be benchmarked as an alternative if package support,
compatibility, and available time make that practical. Do not switch
models merely because a newer version exists. Select based on measured
accuracy, latency, memory, and reliability on our videos.

## Why not use ResNet50 as the detector?

A standard ResNet50 classifier predicts image-level classes. This task
needs the locations of multiple objects in a frame, represented by
separate bounding boxes. A detection architecture such as YOLO is
therefore a more direct fit.

ResNet50 experience is useful background, but it does not replace the
need for an object detector.

------------------------------------------------------------------------

# 8. Multi-Object Tracking

## Recommended starting tracker: ByteTrack

Object detection alone cannot count unique objects. The same object
appears in many consecutive frames and would otherwise be counted
repeatedly.

Use **ByteTrack** to associate detections across frames and maintain
track IDs.

Expected behavior:

-   An object detected in successive frames should retain its ID where
    association is reliable.
-   Each active track should retain a history of positions and
    timestamps.
-   Track state should tolerate short detection gaps where possible.
-   Tracker state must be reset when a new video is loaded.
-   IDs should not be assumed to remain globally unique across different
    videos.

Ultralytics provides a tracking API and ByteTrack configuration. A
starting example is:

``` python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.track(
    frame,
    persist=True,
    tracker="bytetrack.yaml",
    conf=0.25,
    verbose=False
)
```

The exact confidence, matching, buffer, and tracker parameters must be
validated on the actual footage.

### Tracking edge cases

Test and document:

-   Objects touching or overlapping.
-   Partial and temporary full occlusion.
-   Objects entering and leaving the frame.
-   Similar-looking objects close together.
-   Temporary missed detections.
-   Track ID switches.
-   Objects moving in opposite directions.

If ByteTrack cannot reliably separate touching objects because the
detector produces one merged box, investigate improved training data,
detector settings, ROI/camera setup, or instance segmentation. Do not
assume a tracker can separate objects that the detector has merged into
one detection.

An instance-segmentation model such as YOLO11n-seg may be considered
only if the videos show that bounding boxes are insufficient and the
added cost is justified.

------------------------------------------------------------------------

# 9. Object Counting Logic

Use a configurable virtual counting line across the conveyor.

For each tracked object:

1.  Obtain a representative point, initially the bounding-box center or
    another suitable reference point.
2.  Store its previous position and current position.
3.  Determine which side of the counting line the point occupies.
4.  Detect a genuine crossing event.
5.  Check the direction of crossing.
6.  Check whether this track ID has already been counted for that event.
7.  Increment the count only once.
8.  Record the event, timestamp, direction, and track ID.

A simple conceptual example:

``` python
counted_ids = set()
total_count = 0

if object_crossed_counting_line:
    if track_id not in counted_ids:
        total_count += 1
        counted_ids.add(track_id)
```

This is pseudocode; implement actual geometric line-crossing logic.

### Required safeguards

-   Direction-aware counting.
-   Duplicate-count prevention.
-   A small hysteresis/dead zone around the line to prevent jitter.
-   Track history sufficient to establish a crossing.
-   A minimum movement/crossing condition.
-   Correct handling of objects that enter the frame already beyond the
    line.
-   Configurable line position and orientation.
-   A clear reset behavior when a new video or new counting session
    starts.

Test closely spaced and touching objects specifically. Counting quality
depends on both detector separation and track continuity.

------------------------------------------------------------------------

# 10. Object Speed Estimation

Object speed is calculated from the movement of an individual track over
time.

## 10.1 Obtain a representative point

For a detection bounding box:

``` text
(x1, y1, x2, y2)
```

The center is:

``` python
x_center = (x1 + x2) / 2
y_center = (y1 + y2) / 2
```

The center is a starting point. Depending on camera angle, object shape,
and conveyor geometry, another stable reference point may be more
appropriate.

## 10.2 Track displacement over time

For a track with two measured positions:

``` text
pixel_displacement = distance(current_position, previous_position)
pixel_speed = pixel_displacement / elapsed_time
```

Use actual timestamps or reliable frame timestamps. Do not assume that
processing time equals video time. Do not use the number of processed
frames as a substitute for elapsed video time when frames are skipped or
processed at variable rates.

A simple example:

-   Object moves 15 pixels in 0.1 seconds.
-   Pixel speed = 150 pixels/second.

This is not yet a physical speed.

## 10.3 Physical calibration

To report metres per second, image displacement must be converted into
real-world distance.

A single pixels-per-metre scale may be sufficient for a
near-perpendicular camera view with negligible perspective variation.
For angled views, use a perspective transformation/homography when the
conveyor surface can reasonably be treated as a plane.

Calibration requires known physical reference dimensions or measured
points on the conveyor.

A homography maps image points to a calibrated conveyor-plane coordinate
system. The destination coordinates must use known physical units, such
as metres.

OpenCV can calculate a perspective transform:

``` python
import cv2
import numpy as np

src_points = np.float32([
    [100, 100],
    [700, 100],
    [750, 500],
    [50, 500]
])

# Example destination dimensions only.
# Replace these with coordinates derived from actual measured dimensions.
dst_points = np.float32([
    [0, 0],
    [1.0, 0],
    [1.0, 0.5],
    [0, 0.5]
])

H = cv2.getPerspectiveTransform(src_points, dst_points)
```

The sample points and dimensions above are illustrative, not calibration
values for the actual setup.

For every video, store or configure the appropriate calibration. Do not
reuse one camera's calibration blindly on another video.

If no physical reference is available, report pixel speed (px/s) or mark
physical speed as uncalibrated. Do not present an unverified px-to-metre
conversion as a real-world measurement.

## 10.4 Smooth and validate velocity

Bounding-box coordinates fluctuate. Two-frame velocity estimates can be
noisy.

Use:

-   A per-track position and timestamp history.
-   A time-based displacement window over several valid observations.
-   Moving-average or exponential smoothing where appropriate.
-   Outlier rejection for implausible jumps.
-   A minimum valid track-history requirement.
-   Confidence/status indicators for unreliable estimates.

A rolling window of approximately 5--10 observations is a starting
point, not a fixed requirement. Select the window based on video FPS,
movement, and latency.

Display speed per active track and optionally show average speed across
valid active tracks. Clearly distinguish current speed from historical
average speed.

------------------------------------------------------------------------

# 11. Conveyor Belt Speed Estimation

The belt speed is a separate measurement from object speed.

## Recommended starting method: Lucas-Kanade sparse optical flow

Optical flow estimates apparent movement of visual features between
consecutive frames.

For belt speed:

1.  Define a region of interest (ROI) containing the visible belt
    surface.
2.  Exclude objects, stationary background, belt edges, and irrelevant
    regions where possible.
3.  Detect suitable feature points on the belt surface.
4.  Track those points between consecutive frames using Lucas-Kanade
    optical flow.
5.  Reject invalid or inconsistent tracks.
6.  Estimate dominant movement along the conveyor's direction.
7.  Convert the movement into physical units using camera calibration.
8.  Smooth the result and report confidence/availability.

Useful OpenCV functions:

``` python
cv2.goodFeaturesToTrack()
cv2.calcOpticalFlowPyrLK()
```

Conceptual code:

``` python
next_points, status, error = cv2.calcOpticalFlowPyrLK(
    previous_gray,
    current_gray,
    previous_points,
    None
)

valid_old = previous_points[status.flatten() == 1]
valid_new = next_points[status.flatten() == 1]

displacement = valid_new - valid_old
```

This is only the feature-tracking step. Implement ROI filtering,
direction projection, outlier rejection, timestamp handling, physical
calibration, and confidence calculation around it.

## Why start with Lucas-Kanade?

-   It tracks selected feature points rather than computing dense motion
    everywhere.
-   It is available in OpenCV.
-   It is a reasonable lightweight starting point for a fixed-camera
    conveyor.
-   It can estimate surface motion independently of detected objects.

Farnebäck dense optical flow can be benchmarked as an alternative if
sparse features are insufficient and the additional computational cost
is acceptable.

## Important limitations and safeguards

Optical flow needs visible, trackable surface features.

Potential failure cases:

-   A completely uniform belt surface.
-   Low light or motion blur.
-   Reflections and changing shadows.
-   Objects covering most of the belt ROI.
-   Repeating textures that cause incorrect feature matches.
-   Camera movement.
-   Very low movement that is close to measurement noise.

If the belt has no reliable texture, consider a visible belt marking or
another moving visual reference. If the camera moves, compensate for
camera motion or restrict the initial supported setup to a fixed camera.

If insufficient valid features exist, display `Speed unavailable` or
`Low confidence`. Do not silently report zero. Use a small calibrated
noise threshold to distinguish actual near-zero motion from measurement
jitter.

When the belt stops, valid belt-surface motion should approach zero.
Confirm this through controlled tests.

------------------------------------------------------------------------

# 12. Calibration and Camera Geometry

Calibration is central to reliable physical speed measurements.

The system should support:

-   Fixed overhead/perpendicular camera footage.
-   Angled camera footage where a planar conveyor calibration is
    possible.
-   A configurable conveyor ROI.
-   A configurable counting line.
-   Known physical reference dimensions.
-   A perspective transformation when required.

Create a calibration workflow or configuration file that records:

-   Source image points.
-   Corresponding physical-plane points.
-   Physical units.
-   Conveyor movement direction.
-   Belt ROI.
-   Counting-line coordinates.
-   Video resolution or camera identity associated with the calibration.

Validate calibration visually by overlaying the ROI, reference points,
and counting line.

A different camera angle, resolution, crop, or camera position may
require recalibration.

Do not claim absolute m/s for a video until its physical scale has been
established.

------------------------------------------------------------------------

# 13. Real-Time Processing and Performance

The system should aim for efficient local processing on the RTX 2050
laptop.

Consider:

-   GPU inference for YOLO where available.
-   A lightweight model such as YOLO11n.
-   Appropriate inference image size.
-   Restricting detection to a useful ROI when safe.
-   Avoiding unnecessary frame copies and conversions.
-   Efficient optical-flow ROI processing.
-   Separating video timestamps from wall-clock processing time.
-   Measuring end-to-end FPS and latency.
-   Avoiding excessive dashboard refresh or rendering overhead.

Do not promise a particular FPS before benchmarking.

Measure at least:

-   Detector inference time.
-   Tracking and analytics time.
-   Optical-flow time.
-   Total processing time per frame.
-   End-to-end processing FPS.
-   GPU VRAM and system RAM usage.

If processing is slower than the video's native frame rate, document the
behavior and consider frame skipping or asynchronous processing.
Preserve correct timestamps so that speed calculations remain valid.

------------------------------------------------------------------------

# 14. Software Stack

Recommended initial stack:

  -----------------------------------------------------------------------
  Area                                Technology
  ----------------------------------- -----------------------------------
  Programming language                Python

  Deep learning framework             PyTorch

  Object detection                    Ultralytics YOLO11n

  Multi-object tracking               ByteTrack

  Video processing                    OpenCV

  Numerical operations                NumPy

  Data handling                       Pandas

  Dashboard                           Streamlit

  Plotting                            Matplotlib or Streamlit charts

  Evaluation                          Custom metrics; scikit-learn where
                                      useful

  Optional inference optimization     ONNX Runtime or TensorRT, if
                                      compatible
  -----------------------------------------------------------------------

Begin with PyTorch and Ultralytics. Only introduce ONNX Runtime or
TensorRT after the complete pipeline works and there is a measured
reason to optimize.

## Initial environment setup

Example starting commands:

``` bash
conda create -n guardex_cv python=3.11 -y
conda activate guardex_cv

pip install ultralytics opencv-python numpy pandas streamlit
pip install matplotlib scikit-learn
```

Install the CUDA-enabled PyTorch build that is compatible with the
installed NVIDIA driver and the current PyTorch installation
instructions. Verify CUDA availability:

``` python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

Then verify model inference on the GPU. Do not assume that installing
the packages automatically guarantees CUDA inference.

------------------------------------------------------------------------

# 15. Proposed Project Structure

Use a modular structure similar to the following. Antigravity may
improve it if there is a clear engineering reason, but preserve
separation of responsibilities.

``` text
Guardex-Conveyor-Monitor/
│
├── models/
│   ├── yolo11n.pt
│   └── best.pt
│
├── src/
│   ├── detector.py
│   ├── tracker.py
│   ├── counter.py
│   ├── object_speed.py
│   ├── belt_speed.py
│   ├── calibration.py
│   ├── video_processor.py
│   ├── visualization.py
│   ├── configuration.py
│   └── metrics.py
│
├── dashboard/
│   └── app.py
│
├── videos/
│   ├── input/
│   └── samples/
│
├── configs/
│   ├── default.yaml
│   └── calibration/
│
├── runs/
│   ├── processed_videos/
│   ├── csv/
│   └── evaluation/
│
├── tests/
│   ├── test_counter.py
│   ├── test_calibration.py
│   ├── test_object_speed.py
│   └── test_video_pipeline.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Module responsibilities

-   `detector.py`: Load detector, run inference, return detections.
-   `tracker.py`: Run ByteTrack and manage track IDs/history.
-   `counter.py`: Virtual line, crossing direction, unique count events.
-   `object_speed.py`: Per-track displacement, physical speed,
    smoothing.
-   `belt_speed.py`: Belt ROI, feature detection, optical flow, belt
    velocity.
-   `calibration.py`: Image-to-world mapping and calibration
    configuration.
-   `video_processor.py`: Read frames, timestamps, orchestrate pipeline.
-   `visualization.py`: Draw boxes, IDs, counting line, speed labels,
    and status.
-   `configuration.py`: Load and validate project/video configuration.
-   `metrics.py`: Evaluation metrics and performance measurements.
-   `dashboard/app.py`: Upload/select video, start processing, display
    results, export outputs.
-   `main.py`: Command-line entry point for processing without the
    dashboard.

Avoid circular imports and keep modules independently testable.

------------------------------------------------------------------------

# 16. Video Dataset and Test Scenarios

Test on both publicly available footage and our own recordings where
possible.

Inspect each video before using it. Record:

-   Source and usage/license information.
-   Resolution.
-   Native FPS.
-   Duration.
-   Camera angle.
-   Visible conveyor area.
-   Object categories.
-   Lighting and motion conditions.
-   Whether physical calibration data is available.

Do not assume a video has known physical speed or scale unless its
source or our measurements establish that.

## Required scenario coverage

### Video 1 --- Normal operation

-   Objects moving at a relatively constant speed.
-   Regular spacing.
-   Clear lighting.
-   Establish baseline detection, tracking, counting, and speed
    behavior.

### Video 2 --- Crowded objects

-   Objects touching or close together.
-   Partial occlusion.
-   Uneven spacing.
-   Evaluate merged detections, ID switches, and count accuracy.

### Video 3 --- Variable movement

-   Conveyor acceleration and deceleration, if available.
-   Different object speeds or slipping.
-   Evaluate speed responsiveness and smoothing.

### Video 4 --- Lighting variations

-   Low light.
-   Shadows.
-   Reflections.
-   Evaluate detector and optical-flow robustness.

### Video 5 --- Stopped conveyor

-   Belt stops.
-   Objects remain stationary or move independently.
-   Belt restarts.
-   Evaluate near-zero speed, unavailable states, and restart behavior.

If publicly available videos do not provide reliable ground truth, use
them for qualitative robustness testing only. Create controlled
recordings with measured distances and speeds for quantitative speed
validation.

## Ground-truth recording

Where possible, record a short test video with:

-   A known physical reference distance on the conveyor.
-   A measured or independently verified belt speed.
-   A manually verified number of objects crossing the counting line.
-   Timestamps or a reliable measurement method.

This will allow honest evaluation of count and speed accuracy.

------------------------------------------------------------------------

# 17. Evaluation Metrics

Do not evaluate the system only by looking at the processed video.
Record quantitative results.

  -----------------------------------------------------------------------
  Component                           Evaluation
  ----------------------------------- -----------------------------------
  Object detection                    Precision, recall, mAP50 where
                                      labels are available

  Tracking                            ID switches, IDF1 or another
                                      suitable tracking metric

  Counting                            Absolute count error and count
                                      accuracy

  Object speed                        Mean absolute error (MAE) in m/s
                                      where ground truth exists

  Belt speed                          Mean absolute error (MAE) in m/s
                                      where ground truth exists

  Performance                         FPS, latency, GPU VRAM, system RAM
  -----------------------------------------------------------------------

Example counting error:

``` text
count_error = abs(predicted_count - ground_truth_count)
```

Example speed MAE:

\[ MAE\_{speed} = `\frac{1}{N}`{=tex}`\sum`{=tex}*{i=1}\^{N}
\|V*{predicted,i} - V\_{actual,i}\| \]

Only calculate physical-speed metrics for samples with valid physical
calibration and reliable ground truth.

For videos without ground truth, report qualitative observations
separately. Do not mix qualitative results with measured accuracy.

Maintain a test-results table for each video and each scenario.

------------------------------------------------------------------------

# 18. Dashboard Requirements

Build a clean, useful Streamlit dashboard after the core pipeline is
working.

## Top-level metrics

-   Total objects passed.
-   Average speed of currently valid tracked objects.
-   Current conveyor belt speed.
-   Processing FPS.
-   Status/confidence indicators.

## Live/processed video view

Overlay:

-   Object bounding boxes.
-   Track IDs.
-   Object class and confidence where useful.
-   Individual object speed.
-   Virtual counting line.
-   Count events.
-   Belt ROI or optical-flow visualization when useful.

## Analytics

-   Individual object speed table.
-   Belt speed history graph.
-   Object count over time.
-   Detection confidence or tracking status.
-   Processing performance.

## Controls

-   Upload/select a video.
-   Start processing.
-   Pause/resume where practical.
-   Reset counter/session.
-   Configure/select calibration.
-   Download processed video.
-   Export CSV results.

The dashboard must distinguish:

-   Zero speed.
-   Speed unavailable.
-   Low-confidence speed.
-   Uncalibrated pixel speed.

Do not display placeholder or fabricated values as real measurements.

The dashboard is a presentation layer; the core processing pipeline must
also work independently from the dashboard.

------------------------------------------------------------------------

# 19. Implementation Phases and Milestones

Implement incrementally. Each phase must have a runnable result and
tests before moving on.

## Phase 1 --- Environment and video preparation

Tasks:

-   Create isolated Python environment.
-   Install compatible packages.
-   Verify CUDA and GPU inference.
-   Inspect the laptop's GPU and VRAM.
-   Collect and inspect initial conveyor videos.
-   Record video properties.
-   Define the first test video and initial ROI.

Milestone: A video can be read and displayed locally, and YOLO11n
inference runs on the intended device.

## Phase 2 --- Detection and tracking

Tasks:

-   Run pretrained YOLO11n.
-   Inspect detection quality on representative frames.
-   Decide whether custom training is necessary.
-   Annotate and fine-tune only if needed.
-   Integrate ByteTrack.
-   Display bounding boxes and persistent track IDs.
-   Test track continuity and ID switches.

Milestone: Objects are detected and tracked across a complete video.

## Phase 3 --- Object counting

Tasks:

-   Implement configurable virtual line.
-   Implement crossing detection and direction.
-   Prevent duplicate counting.
-   Add hysteresis/dead zone.
-   Handle track loss and re-entry cases.
-   Test touching and closely spaced objects.

Milestone: Each valid crossing is counted once in the intended
direction.

## Phase 4 --- Calibration and speed estimation

Tasks:

-   Implement image-to-world calibration.
-   Support perspective correction where required.
-   Implement per-track object velocity.
-   Use timestamps and a multi-observation smoothing window.
-   Implement Lucas-Kanade optical flow for belt motion.
-   Filter invalid optical-flow tracks.
-   Estimate belt speed independently.
-   Implement stop detection and confidence/status states.

Milestone: Calibrated object and belt speed estimates are available on a
controlled video with known reference measurements.

## Phase 5 --- Integration and robustness testing

Tasks:

-   Integrate detector, tracker, counter, object speed, and belt speed.
-   Test all required video scenarios.
-   Evaluate count and speed accuracy.
-   Measure FPS and latency.
-   Inspect GPU/CPU/RAM usage.
-   Fix edge cases and document limitations.

Milestone: The complete pipeline runs on multiple videos and produces
reproducible results.

## Phase 6 --- Dashboard and submission preparation

Tasks:

-   Build Streamlit dashboard.
-   Add video upload and processing controls.
-   Display all three required outputs.
-   Add analytics and export options.
-   Generate processed demonstration videos.
-   Prepare README and dependency list.
-   Record final demonstration.
-   Write the short plan of action and explanation in our own words.

Milestone: A complete, demonstrable, documented assignment submission.

------------------------------------------------------------------------

# 20. Important Engineering Risks and Mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Detector merges touching objects    Improve training examples, inspect
                                      resolution/ROI, consider
                                      segmentation if justified

  Track ID switches                   Tune ByteTrack, improve detections,
                                      evaluate other trackers only if
                                      necessary

  Duplicate or missed counts          Geometric crossing logic, track
                                      history, hysteresis, direction
                                      checks

  Perspective distorts speed          Per-video calibration and
                                      homography

  No physical reference available     Report px/s or uncalibrated status;
                                      do not claim m/s

  Belt has no visible texture         Use a visible moving
                                      marking/reference or report
                                      unavailable

  Objects cover belt ROI              Use multiple suitable belt ROIs or
                                      wait for valid surface features

  Lighting changes                    Test representative conditions;
                                      adjust training/augmentation and
                                      preprocessing

  Camera moves                        Initially require fixed camera or
                                      implement camera-motion
                                      compensation

  Optical-flow noise near zero        Threshold calibrated noise and
                                      expose confidence

  Processing is slower than video FPS Benchmark, resize/ROI, optimize, or
                                      carefully skip frames using real
                                      timestamps

  Dashboard causes slowdown           Keep processing separate from UI
                                      refresh and benchmark both
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 21. Definition of Done / Acceptance Criteria

The project is ready for submission only when the following have been
verified:

-   [ ] The application loads and processes a conveyor video.
-   [ ] YOLO inference runs on the selected device and device usage is
    verified.
-   [ ] Objects receive track IDs across frames where tracking is
    reliable.
-   [ ] A configurable virtual counting line is visible.
-   [ ] Objects crossing in the configured direction are counted once.
-   [ ] Object speed is calculated separately for each valid track.
-   [ ] Belt speed is estimated independently from belt-surface motion.
-   [ ] Physical speed is shown only when calibration supports it.
-   [ ] Unavailable or low-confidence measurements are identified
    honestly.
-   [ ] Stopped and restarting conveyor behavior is tested.
-   [ ] Crowded/touching objects and lighting variation are tested where
    footage is available.
-   [ ] At least multiple distinct conveyor videos have been tested.
-   [ ] FPS, latency, memory usage, and available accuracy metrics are
    recorded.
-   [ ] The dashboard displays the three required outputs.
-   [ ] A processed demo video is saved.
-   [ ] Source code, requirements, setup instructions, and limitations
    are documented.
-   [ ] No fabricated performance or accuracy claims appear in the
    README or submission.

------------------------------------------------------------------------

# 22. Submission Package

Prepare the following deliverables:

1.  **Source code:** Complete modular project.
2.  **Model weights:** The selected model weights, or clear instructions
    for obtaining them. Include custom weights if trained and permitted
    to share.
3.  **Demonstration video:** Show actual conveyor footage with
    detections, tracking IDs, counting line, object speeds, and belt
    speed.
4.  **Short plan of action:** Explain the architecture and
    implementation approach.
5.  **Written explanation:** A concise explanation in our own words of
    how the system works and why the selected methods were used.
6.  **Evaluation results:** Include tested videos/scenarios, count
    results, speed error where ground truth exists, FPS, and
    limitations.
7.  **README:** Environment setup, run commands, calibration
    instructions, model details, video instructions, and known
    limitations.

The demo should ideally include a normal operating example and a belt
slowdown/stop example. Clearly label any simulated or illustrative
footage.

------------------------------------------------------------------------

# 23. Instructions for Google Antigravity

Use this document as the project requirements and technical direction.

## First: Planning stage

Before coding, inspect the workspace and this brief. Produce a
comprehensive implementation plan containing:

-   System architecture and data flow.
-   Exact module responsibilities.
-   Proposed project structure.
-   Dependency and hardware compatibility checks.
-   Video inspection and dataset strategy.
-   Detector selection and custom-training decision criteria.
-   Tracking and counting algorithms.
-   Calibration workflow.
-   Object speed and belt speed algorithms.
-   Dashboard design.
-   Test plan and measurable acceptance criteria.
-   Risks, assumptions, and unresolved questions.
-   Milestones and implementation order.

Identify any technical issue or contradiction in the proposed approach
before implementation. Explain the issue and propose a practical
alternative rather than silently making assumptions.

## Then: Implementation stage

After the plan is reviewed:

-   Implement one phase at a time.
-   Keep the application runnable at each milestone.
-   Write unit tests for geometric counting, calibration, and speed
    calculations.
-   Use actual video inputs for integration tests.
-   Verify GPU use and benchmark performance.
-   Save reproducible configurations and evaluation results.
-   Keep the README synchronized with actual behavior.
-   Do not fabricate measurements or claim untested functionality.
-   Prefer a working, accurate core pipeline over unnecessary UI polish.

## Engineering priorities

Use this priority order:

1.  Correctness of unique object counting.
2.  Reliable object tracking.
3.  Correctly calibrated object speed.
4.  Independent and credible belt speed estimation.
5.  Robustness across different conveyor videos.
6.  Measured real-time performance.
7.  Dashboard and presentation quality.

The final result should be a credible, tested computer-vision
system---not merely a visually impressive demo.

------------------------------------------------------------------------

# 24. Final Agreed Technical Direction

  -----------------------------------------------------------------------
  Component                           Starting choice
  ----------------------------------- -----------------------------------
  Object detector                     YOLO11n

  Initial model weights               Pretrained weights

  Custom training                     Only if video inspection shows it
                                      is needed

  Multi-object tracker                ByteTrack

  Counting                            Direction-aware virtual-line
                                      crossing

  Object speed                        Track displacement + timestamps +
                                      calibration

  Belt speed                          Lucas-Kanade sparse optical flow

  Perspective correction              OpenCV homography where needed

  Video processing                    OpenCV

  Deep learning                       PyTorch + Ultralytics

  Dashboard                           Streamlit

  Initial hardware                    NVIDIA RTX 2050 laptop GPU, 16 GB
                                      RAM

  Video testing                       Public footage + own recordings

  Camera scope                        Fixed and angled footage, with
                                      appropriate per-video calibration

  Object categories                   Decide after inspecting videos

  Deployment direction                Local first; edge-friendly design
  -----------------------------------------------------------------------

**Core principle:** Detection, tracking, counting, object-speed
estimation, and belt-speed estimation are distinct tasks. Keep them
separate, validate them independently, and integrate them into one
reliable monitoring pipeline.
