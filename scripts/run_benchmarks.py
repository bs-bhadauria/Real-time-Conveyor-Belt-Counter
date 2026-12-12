"""Run quantitative benchmarks across simulated ground-truth and real videos."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from src.calibration import load_calibration
from src.configuration import load_config
from src.detector import ObjectDetector
from src.metrics import compute_count_metrics, compute_speed_mae
from src.video_processor import VideoProcessor
from tests.test_video_pipeline import _SyntheticBoxDetector


def benchmark_simulated_scenarios() -> list[dict]:
    cfg = load_config("configs/default.yaml")
    cfg.counter.min_track_age = 2
    rows: list[dict] = []

    scenarios = [
        ("sim_normal", 2, 1.00),
        ("sim_lighting", 2, 1.00),
    ]
    for name, gt_count, gt_speed_mps in scenarios:
        vid = Path(f"videos/samples/{name}.mp4")
        cal = load_calibration(f"configs/calibration/{name}.yaml")
        proc = VideoProcessor(cfg, cal, detector=_SyntheticBoxDetector())

        out_vid = Path(f"runs/processed_videos/{name}_annotated.mp4")
        ev_csv = Path(f"runs/csv/{name}_events.csv")
        m_csv = Path(f"runs/csv/{name}_metrics.csv")

        summary = proc.process_video(vid, out_vid, ev_csv, m_csv)
        df_m = pd.read_csv(m_csv)

        # Evaluate belt speed MAE after initial warmup (frame >= 8)
        valid_belt = df_m[(df_m["frame_idx"] >= 8) & (df_m["belt_speed"].notna())]["belt_speed"].tolist()
        belt_mae = compute_speed_mae(valid_belt, [gt_speed_mps] * len(valid_belt)) if valid_belt else None

        valid_obj = df_m[(df_m["frame_idx"] >= 10) & (df_m["avg_object_speed"].notna())]["avg_object_speed"].tolist()
        obj_mae = compute_speed_mae(valid_obj, [gt_speed_mps] * len(valid_obj)) if valid_obj else None

        cnt_m = compute_count_metrics(summary["total_count"], gt_count)
        rows.append(
            {
                "scenario": f"{name} (simulated)",
                "frames": summary["frames"],
                "avg_fps": round(summary["avg_fps"], 1),
                "gt_count": gt_count,
                "pred_count": summary["total_count"],
                "count_error": int(cnt_m["count_error"]),
                "belt_speed_mae_mps": round(belt_mae, 4) if belt_mae is not None else None,
                "obj_speed_mae_mps": round(obj_mae, 4) if obj_mae is not None else None,
            }
        )

    # Stop & restart scenario
    name = "sim_stop_restart"
    vid = Path(f"videos/samples/{name}.mp4")
    cal = load_calibration(f"configs/calibration/{name}.yaml")
    proc = VideoProcessor(cfg, cal, detector=_SyntheticBoxDetector())
    summary = proc.process_video(
        vid,
        Path(f"runs/processed_videos/{name}_annotated.mp4"),
        Path(f"runs/csv/{name}_events.csv"),
        Path(f"runs/csv/{name}_metrics.csv"),
    )
    df_sr = pd.read_csv(f"runs/csv/{name}_metrics.csv")
    stopped_frames = df_sr[(df_sr["timestamp_s"] >= 2.2) & (df_sr["timestamp_s"] <= 3.5)]
    stopped_pct = float((stopped_frames["belt_status"] == "STOPPED").mean() * 100.0) if len(stopped_frames) else 0.0
    rows.append(
        {
            "scenario": f"{name} (simulated)",
            "frames": summary["frames"],
            "avg_fps": round(summary["avg_fps"], 1),
            "gt_count": 1,
            "pred_count": summary["total_count"],
            "count_error": abs(summary["total_count"] - 1),
            "belt_speed_mae_mps": None,
            "obj_speed_mae_mps": None,
            "stopped_detection_pct": round(stopped_pct, 1),
        }
    )
    return rows


def benchmark_real_yolo11n() -> list[dict]:
    cfg = load_config("configs/default.yaml")
    det = ObjectDetector(cfg.detector)
    rows: list[dict] = []

    for vid_path in sorted(Path("videos/input").glob("*.mp4")):
        from src.calibration import CalibrationProfile
        from src.video_processor import inspect_video

        meta = inspect_video(vid_path)
        cal = CalibrationProfile.default_for_frame(int(meta["width"]), int(meta["height"]), name=vid_path.stem)
        proc = VideoProcessor(cfg, cal, detector=det)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        summary = proc.process_video(
            vid_path,
            output_video_path=None,  # Pure pipeline FPS benchmark
            events_csv_path=Path(f"runs/csv/{vid_path.stem}_bench_events.csv"),
            metrics_csv_path=Path(f"runs/csv/{vid_path.stem}_bench_metrics.csv"),
            max_frames=300,
        )
        vram_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
        rows.append(
            {
                "video": vid_path.name,
                "resolution": f"{meta['width']}x{meta['height']}",
                "device": summary["device"],
                "frames_tested": summary["frames"],
                "avg_fps": round(summary["avg_fps"], 1),
                "detector_ms": round(summary["avg_detector_ms"], 2),
                "tracker_ms": round(summary["avg_tracker_ms"], 2),
                "belt_flow_ms": round(summary["avg_belt_speed_ms"], 2),
                "total_ms": round(summary["avg_total_ms"], 2),
                "peak_vram_mb": vram_mb,
            }
        )
    return rows


if __name__ == "__main__":
    sim_rows = benchmark_simulated_scenarios()
    real_rows = benchmark_real_yolo11n()
    out_dir = Path("runs/evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"simulated_accuracy": sim_rows, "real_yolo11n_performance": real_rows}
    (out_dir / "benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
