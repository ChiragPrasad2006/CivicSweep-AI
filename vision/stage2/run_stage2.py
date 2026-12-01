"""CLI entry point for Stage 2 offender-only ANPR and privacy masking.

Can be executed as::

    python -m vision.stage2.run_stage2 --event-dir outputs/stage1_events/evt_4_person_1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vision.stage2.config import Stage2Config
from vision.stage2.pipeline import Stage2Pipeline


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse the Stage 2 command line arguments."""
    parser = argparse.ArgumentParser(
        description="CivicSweep Stage 2: Offender-only ANPR, privacy masking and evidence bundle"
    )
    parser.add_argument(
        "--event-dir",
        required=True,
        help="Stage 1 event directory (contains event.json, keyframes/, offender_vehicle_crops/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/stage2_incidents",
        help="Directory where per-event Stage 2 artifacts are written",
    )
    parser.add_argument(
        "--plate-model",
        type=str,
        default=None,
        help=(
            "Override the plate detector weights "
            "(default: models/trained/plates_yolo26n.pt; swap to "
            "models/baselines/ishaqinu_yolo26n_license_plate_detection/alpr_26n.pt)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="YOLO inference device: GPU index (e.g. '0') or 'cpu' (default: '0')",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of sharpest offender vehicle crops to process (default: 3)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the incident report JSON to stdout",
    )
    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """Run Stage 2 on a single Stage 1 event directory."""
    parsed = parse_args(args)

    device: int | str = parsed.device
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    config = Stage2Config(
        device=device,
        output_incidents_dir=parsed.output_dir,
        top_k_crops=parsed.top_k,
    )
    if parsed.plate_model:
        config.plate_model_path = parsed.plate_model

    event_dir = Path(parsed.event_dir)
    if not (event_dir / "event.json").is_file():
        print(f"ERROR: no event.json found in {event_dir}", file=sys.stderr)
        return 2

    pipeline = Stage2Pipeline(config=config)
    report = pipeline.process_event(event_dir=event_dir)

    if not parsed.quiet:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
