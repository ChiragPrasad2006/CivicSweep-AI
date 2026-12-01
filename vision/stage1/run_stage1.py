"""CLI entry point for Stage 1 illegal dumping detection.

Can be executed as:
    python -m vision.stage1.run_stage1 --source <video_path_or_cam_idx> [options]
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Union

from vision.stage1.config import Stage1Config
from vision.stage1.pipeline import Stage1Pipeline
from vision.stage1.roi import NoDumpingROI


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CivicSweep Stage 1: Illegal Dumping Detection Pipeline"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Video file path, RTSP stream URL, or webcam index (e.g. '0')",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default="CAM_01",
        help="Identifier string for camera/sensor (default: CAM_01)",
    )
    parser.add_argument(
        "--roi-config",
        type=str,
        default=None,
        help="Optional path to JSON file defining the ROI polygon vertices",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional path to save annotated output video (.mp4)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/stage1_events",
        help="Directory to store exported dumping events, keyframes, and clips",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Inference device: GPU index (e.g. '0') or 'cpu' (default: '0')",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process before exiting",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable interactive OpenCV display window",
    )
    return parser.parse_args(args)


def main(args: list[str] | None = None) -> None:
    parsed = parse_args(args)

    # Convert digit string source (e.g. '0') to int for webcam
    source: Union[str, int] = parsed.source
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    # Convert digit string device to int
    device: Union[str, int] = parsed.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    # Load custom ROI if provided, else pipeline uses default polygon from config
    roi: NoDumpingROI | None = None
    if parsed.roi_config is not None:
        roi = NoDumpingROI.from_json(parsed.roi_config)

    # Build Stage 1 configuration
    config = Stage1Config(
        device=device,
        output_events_dir=parsed.output_dir,
        camera_id=parsed.camera_id,
    )

    # Initialize pipeline with YOLO models loaded
    pipeline = Stage1Pipeline(config=config, roi=roi, load_models=True)

    display = not parsed.no_display
    summary = pipeline.run_video(
        source=source,
        save_video=parsed.save_video,
        display=display,
        max_frames=parsed.max_frames,
        camera_id=parsed.camera_id,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
