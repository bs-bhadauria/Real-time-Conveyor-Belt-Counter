"""Command-line entry point for Guardex Conveyor Belt Monitoring System."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.calibration import CalibrationProfile, load_calibration
from src.configuration import load_config
from src.video_processor import VideoProcessor, inspect_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guardex AI Real-Time Conveyor Monitor")
    parser.add_argument("--video", required=True, help="Path to input conveyor video.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--calibration", default=None, help="Optional calibration YAML path.")
    parser.add_argument("--output-dir", default=None, help="Directory for processed outputs.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames for quick test.")
    parser.add_argument("--no-save-video", action="store_true", help="Skip writing annotated MP4.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    meta = inspect_video(args.video)

    if args.calibration:
        cal = load_calibration(args.calibration)
    else:
        cal = CalibrationProfile.default_for_frame(
            int(meta["width"]), int(meta["height"]), name=Path(args.video).stem
        )

    out_root = Path(args.output_dir or cfg.output.output_dir)
    stem = Path(args.video).stem
    out_video = None if args.no_save_video else out_root / "processed_videos" / f"{stem}_annotated.mp4"
    events_csv = out_root / "csv" / f"{stem}_events.csv"
    metrics_csv = out_root / "csv" / f"{stem}_metrics.csv"

    processor = VideoProcessor(cfg, cal)
    summary = processor.process_video(
        video_path=args.video,
        output_video_path=out_video,
        events_csv_path=events_csv,
        metrics_csv_path=metrics_csv,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
