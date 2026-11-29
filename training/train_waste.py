#!/usr/bin/env python3
"""
CivicSweep-AI: Waste Detection Model Training Script

Trains YOLO model on waste detection dataset with hardware-safe settings
for NVIDIA RTX 5060 Ti (8GB VRAM) and automatic OOM fallback.
"""

import argparse
import shutil
import sys
from pathlib import Path
import torch  # type: ignore
from ultralytics import YOLO  # type: ignore

# 1. Resolve repository root
REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    default_data = REPO_ROOT / "datasets" / "waste_detection" / "data_balanced.yaml"
    
    parser = argparse.ArgumentParser(description="Train YOLO model for CivicSweep-AI waste detection")
    parser.add_argument(
        "--weights",
        type=str,
        default="D:/CivicSweep-AI-runs/yolo26s.pt",
        help="Initial weights path (defaults to D:/CivicSweep-AI-runs/yolo26s.pt, fallback to yolo26s.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help=f"Path to dataset YAML file (default: {default_data})",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="D:/CivicSweep-AI-runs/waste_yolo26s",
        help="Destination project directory for training runs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train",
        help="Experiment run name",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Training batch size (default: 16)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for training (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device id or cpu (default: '0')",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="DataLoader workers (default: 4; use 0 on Windows if workers crash)",
    )
    return parser.parse_args()


def resolve_weights(weights_arg: str) -> str:
    """Verify weights exist on disk; fallback to 'yolo26s.pt' for auto-download if not found."""
    weights_path = Path(weights_arg)
    if weights_path.exists():
        print(f"[INFO] Found specified weights at: {weights_path}")
        return str(weights_path)
    
    print(f"[INFO] Weights not found at '{weights_arg}'. Falling back to 'yolo26s.pt' (Ultralytics auto-download).")
    return "yolo26s.pt"


def main() -> None:
    args = parse_args()

    model_source = resolve_weights(args.weights)
    print(f"[INFO] Initializing YOLO model from: {model_source}")
    model = YOLO(model_source)

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        patience=15,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        amp=True,
        workers=args.workers,
        cache=False,
        cos_lr=True,
        # Augmentations tuned for roadside CCTV
        mosaic=1.0,
        close_mosaic=10,
        scale=0.5,
        fliplr=0.5,
        hsv_v=0.4,
        copy_paste=0.1,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    print(f"[INFO] Starting training with batch={train_kwargs['batch']}, imgsz={train_kwargs['imgsz']} on device={args.device}")
    
    # OOM fallback
    try:
        results = model.train(**train_kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and train_kwargs.get("batch") != -1:
            print("\n[WARNING] CUDA Out of Memory encountered! Emptying CUDA cache and retrying with batch=-1 (auto-batch)...\n")
            del model
            torch.cuda.empty_cache()
            model = YOLO(model_source)
            train_kwargs["batch"] = -1
            results = model.train(**train_kwargs)
        else:
            raise e

    # Locate best.pt after training finishes
    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    
    # Secondary fallback to results.save_dir if project/name directory differs
    if not best_pt.exists() and hasattr(results, "save_dir") and results.save_dir:
        candidate = Path(results.save_dir) / "weights" / "best.pt"
        if candidate.exists():
            best_pt = candidate

    print(f"\n[INFO] Training finished.")
    print(f"[INFO] Best weights path: {best_pt}")

    if best_pt.exists():
        dest_dir = REPO_ROOT / "models" / "trained"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / "waste_yolo26s.pt"
        shutil.copy2(best_pt, dest_path)
        print(f"[INFO] Copied best weights to destination: {dest_path}")
    else:
        print(f"[WARNING] best.pt not found at expected location: {best_pt}")


if __name__ == "__main__":
    main()
