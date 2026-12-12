"""Streamlit monitoring dashboard for Guardex Real-Time Conveyor Belt Monitor."""

from __future__ import annotations

from pathlib import Path
import base64
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.calibration import CalibrationProfile, CountingLineConfig, load_calibration
from src.configuration import load_config
from src.detector import ObjectDetector
from src.video_processor import VideoProcessor, inspect_video

_SCREEN_PLACER_DIR = Path(__file__).parent / "components" / "screen_placer"
_screen_placer = components.declare_component("screen_placer", path=str(_SCREEN_PLACER_DIR))


st.set_page_config(
    page_title="Guardex AI — Conveyor Monitor",
    page_icon="🏭",
    layout="wide",
)


@st.cache_resource
def get_detector(config_path: str) -> ObjectDetector:
    cfg = load_config(config_path)
    return ObjectDetector(cfg.detector)


def list_local_videos() -> list[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    found: list[Path] = []
    for folder in (Path("videos/samples"), Path("videos/input")):
        if folder.exists():
            found.extend([p for p in sorted(folder.iterdir()) if p.suffix.lower() in exts])
    return found


def list_calibrations() -> list[Path]:
    cal_dir = Path("configs/calibration")
    if not cal_dir.exists():
        return []
    return sorted([p for p in cal_dir.iterdir() if p.suffix.lower() in {".yaml", ".yml"}])


def main() -> None:
    st.title("Guardex AI — Real-Time Conveyor Belt Monitor")
    st.caption("Live object counting, per-object velocity, and independent belt-surface speed estimation.")

    cfg = load_config("configs/default.yaml")

    with st.sidebar:
        st.header("Input & Calibration")
        source_mode = st.radio("Video source", ["Workspace video", "Upload video"], horizontal=True)

        selected_video: Path | None = None
        if source_mode == "Workspace video":
            videos = list_local_videos()
            if videos:
                selected_video = st.selectbox("Select video", videos, format_func=lambda p: str(p))
            else:
                st.info("No videos found in `videos/samples/` or `videos/input/`.")
        else:
            uploaded = st.file_uploader("Upload conveyor video", type=["mp4", "avi", "mov", "mkv"])
            if uploaded is not None:
                tmp_dir = Path(tempfile.gettempdir()) / "guardex_uploads"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = tmp_dir / uploaded.name
                tmp_path.write_bytes(uploaded.read())
                selected_video = tmp_path

        cal_files = list_calibrations()
        cal_options = ["Auto (Uncalibrated px/s)"] + [str(p) for p in cal_files]
        cal_choice = st.selectbox("Calibration profile", cal_options)

        with st.expander("1. Green Counting Screen", expanded=True):
            counter_mode = st.radio(
                "Counting mode",
                ["Interactive Drag & Rotate Screen", "Flat Virtual Line"],
                horizontal=True,
            )
            if counter_mode == "Interactive Drag & Rotate Screen":
                st.caption("Drag inside the green screen on Frame 0 to move, drag corners to resize/tilt, or drag the yellow knob to rotate 360°.")
            else:
                gate_dir = st.selectbox(
                    "Counting direction",
                    ["Both (Any)", "Left -> Right", "Right -> Left", "Top -> Bottom", "Bottom -> Top"],
                )
                gate_pos_pct = st.slider("Line position (%)", 10, 90, 50)
                gate_width_px = st.slider("Line gate width (px)", 10, 120, 36, step=2)

        with st.expander("2. Belt Surface Zone (Belt Speed ROI)", expanded=False):
            belt_x = st.slider("Belt X range (%)", 0, 100, (10, 90))
            belt_y = st.slider("Belt Y range (%)", 0, 100, (55, 88))
            restrict_det_roi = st.checkbox("Restrict YOLO detector to Belt Zone", value=False)

        st.header("Display & Processing")
        show_roi = st.checkbox("Show belt ROI", value=True)
        show_flow = st.checkbox("Show optical flow vectors", value=True)
        ui_refresh_every = st.slider("UI refresh interval (frames)", min_value=1, max_value=15, value=3)
        save_outputs = st.checkbox("Save annotated MP4 & CSVs", value=True)

        run_btn = st.button("Start Processing", type="primary", use_container_width=True, disabled=selected_video is None)

    if selected_video is None:
        st.info("Select or upload a conveyor video from the sidebar to begin.")
        return

    meta = inspect_video(selected_video)
    st.markdown(
        f"**Video:** `{selected_video.name}` | **Resolution:** {meta['width']}x{meta['height']} | "
        f"**Native FPS:** {meta['fps']:.2f} | **Duration:** {meta['duration_s']:.1f}s"
    )

    w, h = int(meta["width"]), int(meta["height"])
    default_norm_corners = [
        [0.42, 0.38],
        [0.54, 0.32],
        [0.54, 0.78],
        [0.42, 0.84],
    ]
    state_key = f"screen_corners_{selected_video.name}"
    if state_key not in st.session_state:
        st.session_state[state_key] = default_norm_corners

    if cal_choice == "Auto (Uncalibrated px/s)":
        x1_px, x2_px = int(w * belt_x[0] / 100.0), int(w * belt_x[1] / 100.0)
        y1_px, y2_px = int(h * belt_y[0] / 100.0), int(h * belt_y[1] / 100.0)

        zone_poly: list[list[float]] = []
        if counter_mode == "Interactive Drag & Rotate Screen":
            norm_corners = st.session_state[state_key]
            zone_poly = [[float(px * w), float(py * h)] for px, py in norm_corners]
            mid_x = sum(p[0] for p in zone_poly) / 4.0
            min_y = min(p[1] for p in zone_poly)
            max_y = max(p[1] for p in zone_poly)
            line_cfg = CountingLineConfig(p1=(mid_x, min_y), p2=(mid_x, max_y), direction_vector=(1.0, 0.0))
            belt_dir = (1.0, 0.0)
            cfg.counter.hysteresis_px = 0.0
            cfg.counter.bidirectional = True
        else:
            is_horizontal_flow = gate_dir in {"Both (Any)", "Left -> Right", "Right -> Left"}
            if is_horizontal_flow:
                gx = w * (gate_pos_pct / 100.0)
                line_cfg = CountingLineConfig(
                    p1=(gx, float(y1_px)),
                    p2=(gx, float(y2_px)),
                    direction_vector=(-1.0, 0.0) if gate_dir == "Right -> Left" else (1.0, 0.0),
                )
                belt_dir = (-1.0, 0.0) if gate_dir == "Right -> Left" else (1.0, 0.0)
            else:
                gy = h * (gate_pos_pct / 100.0)
                line_cfg = CountingLineConfig(
                    p1=(float(x1_px), gy),
                    p2=(float(x2_px), gy),
                    direction_vector=(0.0, -1.0) if gate_dir == "Bottom -> Top" else (0.0, 1.0),
                )
                belt_dir = (0.0, -1.0) if gate_dir == "Bottom -> Top" else (0.0, 1.0)
            cfg.counter.hysteresis_px = gate_width_px / 2.0
            cfg.counter.bidirectional = gate_dir == "Both (Any)"

        calibration = CalibrationProfile(
            name=selected_video.stem,
            frame_width=w,
            frame_height=h,
            mode="uncalibrated",
            belt_direction=belt_dir,
            belt_roi_polygon=[[x1_px, y1_px], [x2_px, y1_px], [x2_px, y2_px], [x1_px, y2_px]],
            detector_roi=[x1_px, y1_px, x2_px, y2_px] if restrict_det_roi else None,
            counting_line=line_cfg,
            counting_zone_polygon=zone_poly,
            use_zone_entry_counting=(counter_mode == "Interactive Drag & Rotate Screen"),
        )
    else:
        calibration = load_calibration(cal_choice)

    if not calibration.is_calibrated:
        st.warning("Uncalibrated mode: speeds are reported in `px/s`. Select a calibration profile for `m/s`.")

    # Top-level KPI placeholders
    k1, k2, k3, k4 = st.columns(4)
    m_count = k1.empty()
    m_obj_spd = k2.empty()
    m_belt_spd = k3.empty()
    m_fps = k4.empty()

    col_video, col_table = st.columns([2, 1])
    frame_slot = col_video.empty()
    table_slot = col_table.empty()
    chart_slot = st.empty()

    if not run_btn:
        m_count.metric("Objects Passed", "0")
        m_obj_spd.metric("Avg Object Speed", "--")
        m_belt_spd.metric("Belt Speed", "--")
        m_fps.metric("Processing FPS", "--")
        cap = cv2.VideoCapture(str(selected_video))
        ret, preview_bgr = cap.read()
        cap.release()
        if ret:
            if cal_choice == "Auto (Uncalibrated px/s)" and counter_mode == "Interactive Drag & Rotate Screen":
                # Resize preview for fast browser transfer while keeping aspect ratio
                prev_h, prev_w = preview_bgr.shape[:2]
                scale = min(1.0, 960.0 / prev_w)
                if scale < 1.0:
                    preview_bgr = cv2.resize(preview_bgr, (int(prev_w * scale), int(prev_h * scale)))
                ok, jpg_buf = cv2.imencode(".jpg", preview_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    b64_uri = "data:image/jpeg;base64," + base64.b64encode(jpg_buf.tobytes()).decode("ascii")
                    with col_video:
                        new_corners = _screen_placer(
                            image_b64=b64_uri,
                            corners=st.session_state[state_key],
                            default_corners=default_norm_corners,
                            key=f"placer_{selected_video.name}",
                        )
                    if new_corners and isinstance(new_corners, list) and len(new_corners) == 4:
                        st.session_state[state_key] = new_corners
            else:
                from src.visualization import draw_overlays
                preview_drawn = draw_overlays(
                    frame_bgr=preview_bgr,
                    calibration=calibration,
                    tracks=[],
                    object_speeds={},
                    belt_estimate=None,
                    total_count=0,
                    fps=0.0,
                    show_belt_roi=show_roi,
                    show_optical_flow=False,
                    gate_half_width_px=cfg.counter.hysteresis_px,
                    bidirectional=cfg.counter.bidirectional,
                )
                frame_slot.image(
                    cv2.cvtColor(preview_drawn, cv2.COLOR_BGR2RGB),
                    caption="Frame 0 Preview — adjust in the sidebar, then click Start Processing.",
                    use_container_width=True,
                )
        return

    detector = get_detector("configs/default.yaml")
    processor = VideoProcessor(cfg, calibration, detector=detector)

    out_video_path: Path | None = None
    writer: cv2.VideoWriter | None = None
    if save_outputs:
        out_video_path = Path(cfg.output.output_dir) / "processed_videos" / f"{selected_video.stem}_dashboard.mp4"
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(meta["fps"]),
            (int(meta["width"]), int(meta["height"])),
        )

    history_rows: list[dict] = []
    try:
        for res in processor.iter_process_video(
            selected_video,
            show_belt_roi=show_roi,
            show_optical_flow=show_flow,
        ):
            if writer is not None:
                writer.write(res.annotated_frame)

            valid_spds = [e.speed for e in res.object_speeds.values() if e.speed is not None]
            avg_obj = float(np.mean(valid_spds)) if valid_spds else None

            history_rows.append(
                {
                    "timestamp_s": round(res.timestamp_s, 3),
                    "total_count": res.total_count,
                    "belt_speed": res.belt_estimate.speed,
                    "avg_object_speed": avg_obj,
                }
            )

            if res.frame_idx % ui_refresh_every == 0 or res.new_events:
                m_count.metric("Objects Passed", str(res.total_count))
                if avg_obj is not None:
                    m_obj_spd.metric("Avg Object Speed", f"{avg_obj:.2f} {calibration.speed_unit}")
                else:
                    m_obj_spd.metric("Avg Object Speed", "--")

                if res.belt_estimate.speed is not None:
                    m_belt_spd.metric(
                        f"Belt Speed ({res.belt_estimate.status})",
                        f"{res.belt_estimate.speed:.2f} {res.belt_estimate.unit}",
                    )
                else:
                    m_belt_spd.metric("Belt Speed", res.belt_estimate.status)

                m_fps.metric("Processing FPS", f"{res.fps:.1f}")

                rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                frame_slot.image(rgb, channels="RGB", use_container_width=True)

                track_rows = []
                for trk in res.tracks:
                    est = res.object_speeds.get(trk.track_id)
                    track_rows.append(
                        {
                            "ID": trk.track_id,
                            "Class": trk.class_name,
                            "Speed": f"{est.speed:.2f} {est.unit}" if est and est.speed is not None else "--",
                            "Status": est.status if est else "--",
                        }
                    )
                table_slot.dataframe(pd.DataFrame(track_rows), use_container_width=True, hide_index=True)

        if history_rows:
            df_hist = pd.DataFrame(history_rows).set_index("timestamp_s")
            chart_slot.line_chart(df_hist[["belt_speed", "avg_object_speed", "total_count"]])

        st.success(f"Completed! Total objects passed: {processor.counter.total_count} | Device: {detector.device}")

        if save_outputs:
            ev_rows = [
                {
                    "track_id": e.track_id,
                    "timestamp_s": round(e.timestamp_s, 4),
                    "frame_idx": e.frame_idx,
                    "direction": e.direction,
                    "class_name": e.class_name,
                }
                for e in processor.counter.events
            ]
            c1, c2, c3 = st.columns(3)
            c1.download_button(
                "Download Events CSV",
                data=pd.DataFrame(ev_rows).to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_video.stem}_events.csv",
                mime="text/csv",
            )
            c2.download_button(
                "Download Frame Metrics CSV",
                data=pd.DataFrame(history_rows).to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_video.stem}_metrics.csv",
                mime="text/csv",
            )
            if out_video_path and out_video_path.exists():
                c3.download_button(
                    "Download Annotated Video",
                    data=out_video_path.read_bytes(),
                    file_name=out_video_path.name,
                    mime="video/mp4",
                )
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
