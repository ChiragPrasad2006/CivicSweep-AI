#!/usr/bin/env python3
"""
CivicSweep-AI: License Plate Detection Benchmark and Training Script

Evaluates baseline ALPR model (ishaqinu YOLO26n), fine-tunes on Indian Plates dataset
with hardware-safe settings for NVIDIA RTX 5060 Ti (8GB VRAM) and automatic OOM fallback,
compares baseline vs. fine-tuned on the test split, selects the winner, and saves results.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import torch  # type: ignore
from ultralytics import YOLO  # type: ignore

# 1. Resolve repository root dynamically
REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    default_baseline_weights = (
        REPO_ROOT
        / "models"
        / "baselines"
        / "ishaqinu_yolo26n_license_plate_detection"
        / "alpr_26n.pt"
    )
    default_data = REPO_ROOT / "datasets" / "indian_plates" / "data.yaml"
    default_project = "D:/CivicSweep-AI-runs/plates_yolo26n"

    parser = argparse.ArgumentParser(
        description="Benchmark baseline and fine-tune YOLO model for license plate detection"
    )
    parser.add_argument(
        "--baseline-weights",
        type=str,
        default=str(default_baseline_weights),
        help=f"Path to baseline weights (default: {default_baseline_weights})",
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
        default=default_project,
        help=f"Destination project directory for validation and training runs (default: {default_project})",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train",
        help="Experiment run name (default: 'train')",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs (default: 25)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for inference and training (default: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device id or cpu (default: '0')",
    )
    return parser.parse_args()


def extract_metrics(results: Any) -> Dict[str, float]:
    """Extract standard detection metrics from Ultralytics val results."""
    return {
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }


def print_metrics(step_title: str, metrics: Dict[str, float]) -> None:
    """Print extracted metrics cleanly to stdout."""
    print(f"\n--- {step_title} Metrics ---")
    print(f"  mAP50:     {metrics['map50']:.4f}")
    print(f"  mAP50-95:  {metrics['map50_95']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print("-" * 35)


def print_comparison_table(
    baseline_metrics: Dict[str, float],
    finetuned_metrics: Dict[str, float],
    winner: str,
    dest_path: Path,
) -> None:
    """Print formatted comparison table between baseline and fine-tuned models."""
    header = f"{'Metric':<15} | {'Baseline (test)':<17} | {'Fine-tuned (test)':<17} | {'Diff (FT - BL)':<15}"
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("STEP 3: TEST SPLIT COMPARISON")
    print("=" * len(header))
    print(header)
    print(sep)

    metric_names = [
        ("mAP50", "map50"),
        ("mAP50-95", "map50_95"),
        ("Precision", "precision"),
        ("Recall", "recall"),
    ]

    for label, key in metric_names:
        bl_val = baseline_metrics[key]
        ft_val = finetuned_metrics[key]
        diff = ft_val - bl_val
        diff_str = f"{diff:+.4f}"
        print(f"{label:<15} | {bl_val:<17.4f} | {ft_val:<17.4f} | {diff_str:<15}")

    print(sep)
    print(f"Winner: {winner.upper()} (Model saved to: {dest_path})")
    print("=" * len(header) + "\n")


def main() -> None:
    args = parse_args()

    baseline_weights_path = Path(args.baseline_weights)
    data_path = Path(args.data)
    project_dir = Path(args.project)

    print(f"[INFO] Repo root:        {REPO_ROOT}")
    print(f"[INFO] Baseline weights: {baseline_weights_path}")
    print(f"[INFO] Dataset YAML:     {data_path}")
    print(f"[INFO] Project run dir:  {project_dir}")
    print(f"[INFO] Device:           {args.device}")

    if not baseline_weights_path.exists():
        raise FileNotFoundError(f"Baseline weights not found at: {baseline_weights_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found at: {data_path}")

    project_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # STEP 1: Zero-shot benchmark on val split
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 1: Zero-Shot Benchmark on Val Split")
    print("=" * 60)

    print(f"[INFO] Loading baseline model: {baseline_weights_path}")
    model_baseline_val = YOLO(str(baseline_weights_path))
    val_results = model_baseline_val.val(
        data=str(data_path),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=args.project,
        name="baseline_val",
        exist_ok=True,
    )

    baseline_val_metrics = extract_metrics(val_results)
    print_metrics("Step 1 (Zero-shot Baseline on Val)", baseline_val_metrics)

    # Clean up memory before training
    del model_baseline_val
    del val_results
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 2: Fine-tune from alpr_26n.pt
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Fine-Tuning from Baseline Weights")
    print("=" * 60)

    print(f"[INFO] Initializing fresh model for fine-tuning: {baseline_weights_path}")
    train_model = YOLO(str(baseline_weights_path))

    train_kwargs = dict(
        data=str(data_path),
        epochs=args.epochs,
        patience=10,
        imgsz=args.imgsz,
        batch=args.batch,
        amp=True,
        workers=0,
        cache=False,
        optimizer="AdamW",
        lr0=0.001,
        mosaic=0.5,
        scale=0.7,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        save_period=5,
    )

    print(
        f"[INFO] Starting training with batch={train_kwargs['batch']}, "
        f"imgsz={train_kwargs['imgsz']}, epochs={train_kwargs['epochs']} on device={args.device}"
    )

    try:
        train_results = train_model.train(**train_kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and train_kwargs.get("batch") != -1:
            print("\n[WARNING] CUDA Out of Memory encountered! Emptying CUDA cache and retrying with batch=-1 (auto-batch)...\n")
            del train_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            train_model = YOLO(str(baseline_weights_path))
            train_kwargs["batch"] = -1
            train_results = train_model.train(**train_kwargs)
        else:
            raise e

    # Locate fine-tuned best.pt
    best_pt = project_dir / args.name / "weights" / "best.pt"
    if not best_pt.exists() and hasattr(train_results, "save_dir") and train_results.save_dir:
        candidate = Path(train_results.save_dir) / "weights" / "best.pt"
        if candidate.exists():
            best_pt = candidate

    print(f"\n[INFO] Fine-tuning completed.")
    print(f"[INFO] Best fine-tuned weights: {best_pt}")

    if not best_pt.exists():
        raise FileNotFoundError(f"Could not locate best.pt weights after training at: {best_pt}")

    # Clean up memory
    del train_model
    del train_results
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # STEP 3: Compare baseline vs fine-tuned on test split
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: Evaluate on Test Split & Compare")
    print("=" * 60)

    # 3a. Baseline on test
    print(f"[INFO] Evaluating baseline model on test split...")
    baseline_model_test = YOLO(str(baseline_weights_path))
    baseline_test_results = baseline_model_test.val(
        data=str(data_path),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=args.project,
        name="baseline_test",
        exist_ok=True,
    )
    baseline_test_metrics = extract_metrics(baseline_test_results)
    del baseline_model_test
    del baseline_test_results
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3b. Fine-tuned on test
    print(f"[INFO] Evaluating fine-tuned model ({best_pt}) on test split...")
    finetuned_model_test = YOLO(str(best_pt))
    finetuned_test_results = finetuned_model_test.val(
        data=str(data_path),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=args.project,
        name="finetuned_test",
        exist_ok=True,
    )
    finetuned_test_metrics = extract_metrics(finetuned_test_results)
    del finetuned_model_test
    del finetuned_test_results
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Selection logic:
    # Select whichever achieves higher mAP50 (tie-break by higher Recall)
    bl_map50 = baseline_test_metrics["map50"]
    ft_map50 = finetuned_test_metrics["map50"]
    bl_recall = baseline_test_metrics["recall"]
    ft_recall = finetuned_test_metrics["recall"]

    if ft_map50 > bl_map50:
        winner = "finetuned"
    elif ft_map50 < bl_map50:
        winner = "baseline"
    else:
        # Tie-break by higher Recall
        if ft_recall >= bl_recall:
            winner = "finetuned"
        else:
            winner = "baseline"

    winning_weights = best_pt if winner == "finetuned" else baseline_weights_path

    # Copy winning weights to <repo>/models/trained/plates_yolo26n.pt
    dest_dir = REPO_ROOT / "models" / "trained"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_weights = dest_dir / "plates_yolo26n.pt"
    shutil.copy2(winning_weights, dest_weights)
    print(f"[INFO] Winner selected: '{winner}' (mAP50={finetuned_test_metrics['map50'] if winner == 'finetuned' else bl_map50:.4f})")
    print(f"[INFO] Copied {winning_weights} -> {dest_weights}")

    # Print comparison table
    print_comparison_table(
        baseline_metrics=baseline_test_metrics,
        finetuned_metrics=finetuned_test_metrics,
        winner=winner,
        dest_path=dest_weights,
    )

    # Save JSON summary to <project>/plates_comparison.json
    summary_data = {
        "baseline_val": baseline_val_metrics,
        "baseline_test": baseline_test_metrics,
        "finetuned_test": finetuned_test_metrics,
        "winner": winner,
        "winning_weights_copied_to": str(dest_weights),
    }

    summary_file = project_dir / "plates_comparison.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print(f"[INFO] Comparison summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
