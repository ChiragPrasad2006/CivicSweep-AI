#!/usr/bin/env python3
"""
CivicSweep-AI: Model Evaluation & Benchmarking Script (Phase 1)

Evaluates trained YOLO models (waste detector and Indian license plate detector)
on held-out test splits, benchmarks single-frame inference latency on GPU 0
(NVIDIA RTX 5060 Ti), renders 4x4 prediction grids on test samples, and compiles
a comprehensive Markdown performance report (PHASE1_REPORT.md).

Execution environment (Windows):
    D:/MLops/.venv/Scripts/python.exe training/evaluate_models.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np  # type: ignore
import torch  # type: ignore
from ultralytics import YOLO  # type: ignore

# 1. Resolve dynamic repository root
REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    """Parse command line arguments with defaults adhering to Phase 1 specs."""
    parser = argparse.ArgumentParser(
        description="Evaluate CivicSweep-AI Phase 1 models on test splits and benchmark GPU latency."
    )
    # Waste detector arguments
    parser.add_argument(
        "--waste-weights",
        type=str,
        default=str(REPO_ROOT / "models" / "trained" / "waste_yolo26s.pt"),
        help="Path to waste detection model weights (default: <repo>/models/trained/waste_yolo26s.pt)",
    )
    parser.add_argument(
        "--waste-data",
        type=str,
        default=str(REPO_ROOT / "datasets" / "waste_detection" / "data.yaml"),
        help="Path to waste detection dataset YAML (default: <repo>/datasets/waste_detection/data.yaml)",
    )
    parser.add_argument(
        "--waste-test-images",
        type=str,
        default=str(REPO_ROOT / "datasets" / "waste_detection" / "images" / "test"),
        help="Path to waste test images directory (default: <repo>/datasets/waste_detection/images/test)",
    )

    # Plate detector arguments
    parser.add_argument(
        "--plates-weights",
        type=str,
        default=str(REPO_ROOT / "models" / "trained" / "plates_yolo26n.pt"),
        help="Path to plate detection model weights (default: <repo>/models/trained/plates_yolo26n.pt)",
    )
    parser.add_argument(
        "--plates-data",
        type=str,
        default=str(REPO_ROOT / "datasets" / "indian_plates" / "data.yaml"),
        help="Path to Indian plates dataset YAML (default: <repo>/datasets/indian_plates/data.yaml)",
    )
    parser.add_argument(
        "--plates-test-images",
        type=str,
        default=str(REPO_ROOT / "datasets" / "indian_plates" / "images" / "test"),
        help="Path to plate test images directory (default: <repo>/datasets/indian_plates/images/test)",
    )

    # Evaluation & Output options
    parser.add_argument(
        "--project",
        type=str,
        default="D:/CivicSweep-AI-runs/eval",
        help="Directory for validation run outputs on D: drive (default: D:/CivicSweep-AI-runs/eval)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "models" / "trained"),
        help="Directory to store final report and prediction grids (default: <repo>/models/trained)",
    )
    parser.add_argument(
        "--comparison-json",
        type=str,
        default="D:/CivicSweep-AI-runs/plates_yolo26n/plates_comparison.json",
        help="Path to baseline-vs-finetuned plate comparison JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device ID or 'cpu' (default: '0')",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Validation batch size (default: 16)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for evaluation and inference (default: 640)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for prediction grids (default: 0.25)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic test image sampling (default: 42)",
    )
    parser.add_argument(
        "--latency-warmup",
        type=int,
        default=10,
        help="Number of warmup iterations for latency measurement (default: 10)",
    )
    parser.add_argument(
        "--latency-iters",
        type=int,
        default=100,
        help="Number of timed passes for latency measurement (default: 100)",
    )
    return parser.parse_args()


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely cast scalar, Tensor, or numpy float to standard Python float."""
    try:
        if val is None:
            return default
        if hasattr(val, "item"):
            return float(val.item())
        return float(val)
    except Exception:
        return default


def extract_metrics(val_results: Any) -> Dict[str, Any]:
    """
    Extract overall and per-class Precision, Recall, mAP@50, and mAP@50-95
    from Ultralytics DetMetrics object.
    """
    box = getattr(val_results, "box", None)
    names = getattr(val_results, "names", {}) or {}
    results_dict = getattr(val_results, "results_dict", {}) or {}

    overall_p = 0.0
    overall_r = 0.0
    overall_map50 = 0.0
    overall_map50_95 = 0.0

    if box is not None:
        overall_p = safe_float(getattr(box, "mp", 0.0))
        overall_r = safe_float(getattr(box, "mr", 0.0))
        overall_map50 = safe_float(getattr(box, "map50", 0.0))
        overall_map50_95 = safe_float(getattr(box, "map", 0.0))
    elif results_dict:
        overall_p = safe_float(results_dict.get("metrics/precision(B)", 0.0))
        overall_r = safe_float(results_dict.get("metrics/recall(B)", 0.0))
        overall_map50 = safe_float(results_dict.get("metrics/mAP50(B)", 0.0))
        overall_map50_95 = safe_float(results_dict.get("metrics/mAP50-95(B)", 0.0))

    per_class = []
    num_classes = len(names)
    if num_classes == 0 and box is not None and hasattr(box, "p") and box.p is not None:
        num_classes = len(box.p)

    for i in range(num_classes):
        cls_name = names.get(i, f"class_{i}")
        p, r, ap50, ap = 0.0, 0.0, 0.0, 0.0

        if box is not None and hasattr(box, "class_result") and callable(box.class_result):
            try:
                res: Any = box.class_result(i)
                p, r, ap50, ap = res[0], res[1], res[2], res[3]
            except Exception:
                pass

        if box is not None:
            if p == 0.0 and hasattr(box, "p") and box.p is not None and i < len(box.p):
                p = box.p[i]
            if r == 0.0 and hasattr(box, "r") and box.r is not None and i < len(box.r):
                r = box.r[i]
            if ap50 == 0.0 and hasattr(box, "ap50") and box.ap50 is not None and i < len(box.ap50):
                ap50 = box.ap50[i]
            if ap == 0.0 and hasattr(box, "ap") and box.ap is not None and i < len(box.ap):
                ap = box.ap[i]

        per_class.append({
            "class_id": i,
            "class_name": cls_name,
            "precision": safe_float(p),
            "recall": safe_float(r),
            "map50": safe_float(ap50),
            "map50_95": safe_float(ap),
        })

    return {
        "overall": {
            "precision": overall_p,
            "recall": overall_r,
            "map50": overall_map50,
            "map50_95": overall_map50_95,
        },
        "per_class": per_class,
    }


def measure_latency(
    model: YOLO,
    device: str = "0",
    warmup_iters: int = 10,
    test_iters: int = 100,
    imgsz: int = 640,
    sample_img_path: Optional[Path] = None,
) -> Dict[str, float]:
    """
    Benchmark single-frame forward-pass latency (ms/frame) and FPS on GPU 0.
    Synchronizes CUDA before and after each iteration to measure pure GPU execution time.
    """
    if sample_img_path and sample_img_path.exists():
        input_data = str(sample_img_path)
    else:
        input_data = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    use_cuda = torch.cuda.is_available() and device not in ("cpu", "-1")

    # Warmup passes
    for _ in range(warmup_iters):
        _ = model.predict(input_data, imgsz=imgsz, device=device, verbose=False)

    if use_cuda:
        torch.cuda.synchronize()

    latencies_ms: List[float] = []
    for _ in range(test_iters):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.predict(input_data, imgsz=imgsz, device=device, verbose=False)
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_ms = float(np.mean(latencies_ms))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    return {
        "latency_ms": mean_ms,
        "fps": fps,
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
    }


def sample_test_images(img_dir: Path, n: int = 16, seed: int = 42) -> List[Path]:
    """Deterministically sample n images from directory using seed."""
    if not img_dir.exists():
        print(f"[WARN] Test image directory not found: {img_dir}")
        return []
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in valid_exts])
    if not images:
        print(f"[WARN] No valid test images found in: {img_dir}")
        return []
    if len(images) <= n:
        return images
    rng = random.Random(seed)
    return rng.sample(images, n)


def render_prediction_grid(
    model: YOLO,
    images: List[Path],
    output_path: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "0",
    cell_w: int = 640,
    cell_h: int = 640,
) -> Path:
    """
    Render 4x4 prediction grid from 16 test images and save as high-quality JPEG.
    Uses model.predict()[0].plot() to extract plotted BGR numpy arrays.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_canvas = np.zeros((4 * cell_h, 4 * cell_w, 3), dtype=np.uint8)

    for idx in range(16):
        r = idx // 4
        c = idx % 4
        y1, y2 = r * cell_h, (r + 1) * cell_h
        x1, x2 = c * cell_w, (c + 1) * cell_w

        if idx < len(images):
            img_p = images[idx]
            try:
                pred = model.predict(
                    str(img_p),
                    imgsz=imgsz,
                    conf=conf,
                    device=device,
                    verbose=False,
                )[0]
                plotted_bgr = pred.plot()
                cell = cv2.resize(plotted_bgr, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
            except Exception as e:
                print(f"[WARN] Prediction failed on {img_p.name}: {e}")
                cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
                cv2.putText(cell, f"Error: {img_p.name}", (20, cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            grid_canvas[y1:y2, x1:x2] = cell
        else:
            # Empty slot placeholder
            cell = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
            cv2.putText(cell, "N/A", (cell_w // 2 - 30, cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2)
            grid_canvas[y1:y2, x1:x2] = cell

    cv2.imwrite(str(output_path), grid_canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"[INFO] Saved 4x4 prediction grid to: {output_path}")
    return output_path


def load_plate_comparison(
    comparison_file: Path,
    baseline_meta_file: Path,
    finetuned_metrics: Dict[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Load baseline vs fine-tuned plate detection comparison.
    Tries comparison_file first; falls back to baseline evaluation_metrics.json.
    """
    # Attempt 1: Read dedicated comparison file from training run
    if comparison_file.exists():
        try:
            with open(comparison_file, "r", encoding="utf-8") as f:
                comp_data = json.load(f)
            # If structured as comparison rows
            if isinstance(comp_data, list):
                return str(comparison_file), comp_data
            if isinstance(comp_data, dict):
                # Could have 'comparison' or direct keys
                if "comparison" in comp_data and isinstance(comp_data["comparison"], list):
                    return str(comparison_file), comp_data["comparison"]
                # Extract baseline and finetuned if nested
                b_obj = comp_data.get("baseline", {})
                f_obj = comp_data.get("finetuned", {})
                if b_obj and f_obj:
                    rows = []
                    for metric_name in ["precision", "recall", "map50", "map50_95"]:
                        bv = safe_float(b_obj.get(metric_name, 0.0))
                        fv = safe_float(f_obj.get(metric_name, 0.0))
                        label = {"precision": "Precision", "recall": "Recall", "map50": "mAP@50", "map50_95": "mAP@50-95"}.get(metric_name, metric_name)
                        rows.append({
                            "metric": label,
                            "baseline": bv,
                            "finetuned": fv,
                            "delta": fv - bv,
                        })
                    return str(comparison_file), rows
        except Exception as e:
            print(f"[WARN] Could not parse comparison file {comparison_file}: {e}")

    # Attempt 2: Fall back to models/baselines/.../evaluation_metrics.json
    if baseline_meta_file.exists():
        try:
            with open(baseline_meta_file, "r", encoding="utf-8") as f:
                b_data = json.load(f)
            b_metrics = b_data.get("metrics", {})
            b_p = safe_float(b_metrics.get("metrics/precision(B)", 0.0))
            b_r = safe_float(b_metrics.get("metrics/recall(B)", 0.0))
            b_map50 = safe_float(b_metrics.get("metrics/mAP50(B)", 0.0))
            b_map = safe_float(b_metrics.get("metrics/mAP50-95(B)", 0.0))

            f_overall = finetuned_metrics.get("overall", {})
            f_p = safe_float(f_overall.get("precision", 0.0))
            f_r = safe_float(f_overall.get("recall", 0.0))
            f_map50 = safe_float(f_overall.get("map50", 0.0))
            f_map = safe_float(f_overall.get("map50_95", 0.0))

            rows = [
                {"metric": "Precision", "baseline": b_p, "finetuned": f_p, "delta": f_p - b_p},
                {"metric": "Recall", "baseline": b_r, "finetuned": f_r, "delta": f_r - b_r},
                {"metric": "mAP@50", "baseline": b_map50, "finetuned": f_map50, "delta": f_map50 - b_map50},
                {"metric": "mAP@50-95", "baseline": b_map, "finetuned": f_map, "delta": f_map - b_map},
            ]
            return str(baseline_meta_file), rows
        except Exception as e:
            print(f"[WARN] Could not parse baseline metadata {baseline_meta_file}: {e}")

    # Default fallback: compute against zero baseline
    f_overall = finetuned_metrics.get("overall", {})
    rows = [
        {"metric": "Precision", "baseline": 0.0, "finetuned": safe_float(f_overall.get("precision", 0.0)), "delta": safe_float(f_overall.get("precision", 0.0))},
        {"metric": "Recall", "baseline": 0.0, "finetuned": safe_float(f_overall.get("recall", 0.0)), "delta": safe_float(f_overall.get("recall", 0.0))},
        {"metric": "mAP@50", "baseline": 0.0, "finetuned": safe_float(f_overall.get("map50", 0.0)), "delta": safe_float(f_overall.get("map50", 0.0))},
        {"metric": "mAP@50-95", "baseline": 0.0, "finetuned": safe_float(f_overall.get("map50_95", 0.0)), "delta": safe_float(f_overall.get("map50_95", 0.0))},
    ]
    return "none", rows


def generate_markdown_report(
    waste_metrics: Dict[str, Any],
    waste_latency: Dict[str, float],
    plates_metrics: Dict[str, Any],
    plates_latency: Dict[str, float],
    plate_comp_rows: List[Dict[str, Any]],
    plate_comp_source: str,
    waste_grid_path: Path,
    plates_grid_path: Path,
    report_path: Path,
) -> None:
    """Write concise, beautifully formatted PHASE1_REPORT.md."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    waste_overall = waste_metrics.get("overall", {})
    plates_overall = plates_metrics.get("overall", {})

    # Build waste per-class markdown rows
    waste_per_class_lines = []
    for c in waste_metrics.get("per_class", []):
        waste_per_class_lines.append(
            f"| {c['class_id']} | **{c['class_name']}** | {c['precision']:.4f} | {c['recall']:.4f} | {c['map50']:.4f} | {c['map50_95']:.4f} |"
        )
    waste_per_class_table = "\n".join(waste_per_class_lines) if waste_per_class_lines else "| - | *No per-class records* | - | - | - | - |"

    # Build plates per-class markdown rows
    plates_per_class_lines = []
    for c in plates_metrics.get("per_class", []):
        plates_per_class_lines.append(
            f"| {c['class_id']} | **{c['class_name']}** | {c['precision']:.4f} | {c['recall']:.4f} | {c['map50']:.4f} | {c['map50_95']:.4f} |"
        )
    plates_per_class_table = "\n".join(plates_per_class_lines) if plates_per_class_lines else "| - | *No per-class records* | - | - | - | - |"

    # Build plate baseline comparison table
    comp_lines = []
    for r in plate_comp_rows:
        metric = r.get("metric", "Metric")
        bv = safe_float(r.get("baseline", 0.0))
        fv = safe_float(r.get("finetuned", 0.0))
        delta = safe_float(r.get("delta", fv - bv))
        delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        comp_lines.append(f"| **{metric}** | {bv:.4f} | {fv:.4f} | {delta_str} |")
    comp_table = "\n".join(comp_lines)

    content = f"""# CivicSweep-AI Phase 1 Model Evaluation & Benchmarking Report

**Generated:** {timestamp}  
**Evaluation Split:** `test`  
**Inference Hardware:** NVIDIA GeForce RTX 5060 Ti (8GB VRAM) / Device 0  
**Image Resolution:** 640x640 px (amp=True, conf=0.25)  

---

## 1. Overview

This report documents the held-out test split evaluation and runtime latency benchmarks for CivicSweep-AI Phase 1:
1. **Waste Detector (`waste_yolo26s.pt`)**: Detects garbage bags, waste piles, and loose litter for civic cleanliness audit.
2. **Indian Plate Detector (`plates_yolo26n.pt`)**: Detects vehicle license plates in Indian street scenarios for offender tracking.

---

## 2. Waste Detector Evaluation (`waste_yolo26s.pt`)

### Overall Test Metrics
| Model Checkpoint | Test Split | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `waste_yolo26s.pt` | `test` | {waste_overall.get('precision', 0.0):.4f} | {waste_overall.get('recall', 0.0):.4f} | {waste_overall.get('map50', 0.0):.4f} | {waste_overall.get('map50_95', 0.0):.4f} |

### Per-Class Test Performance
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
{waste_per_class_table}

### Single-Frame Latency (RTX 5060 Ti)
- **Mean Forward Latency:** `{waste_latency.get('latency_ms', 0.0):.2f} ms / frame`
- **Throughput:** `{waste_latency.get('fps', 0.0):.1f} FPS`
- **Min / Max Latency:** `{waste_latency.get('min_ms', 0.0):.2f} ms` / `{waste_latency.get('max_ms', 0.0):.2f} ms`
- **Standard Deviation:** `{waste_latency.get('std_ms', 0.0):.2f} ms`

### Qualitative Prediction Sample (4x4 Grid)
- **File Path:** `{waste_grid_path.as_posix()}`
- **Relative Path:** `models/trained/waste_test_preds.jpg`

---

## 3. Indian License Plate Detector Evaluation (`plates_yolo26n.pt`)

### Overall Test Metrics
| Model Checkpoint | Test Split | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plates_yolo26n.pt` | `test` | {plates_overall.get('precision', 0.0):.4f} | {plates_overall.get('recall', 0.0):.4f} | {plates_overall.get('map50', 0.0):.4f} | {plates_overall.get('map50_95', 0.0):.4f} |

### Per-Class Test Performance
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
{plates_per_class_table}

### Single-Frame Latency (RTX 5060 Ti)
- **Mean Forward Latency:** `{plates_latency.get('latency_ms', 0.0):.2f} ms / frame`
- **Throughput:** `{plates_latency.get('fps', 0.0):.1f} FPS`
- **Min / Max Latency:** `{plates_latency.get('min_ms', 0.0):.2f} ms` / `{plates_latency.get('max_ms', 0.0):.2f} ms`
- **Standard Deviation:** `{plates_latency.get('std_ms', 0.0):.2f} ms`

### Qualitative Prediction Sample (4x4 Grid)
- **File Path:** `{plates_grid_path.as_posix()}`
- **Relative Path:** `models/trained/plates_test_preds.jpg`

---

## 4. Baseline vs. Fine-Tuned Plate Detector Comparison

Comparison between the off-the-shelf ALPR baseline (`alpr_26n.pt`) and the domain-fine-tuned Indian vehicle plate detector (`plates_yolo26n.pt`):

| Evaluation Metric | Baseline (`alpr_26n.pt`) | Fine-Tuned (`plates_yolo26n.pt`) | Delta (Improvement) |
| :--- | :---: | :---: | :---: |
{comp_table}

*Comparison Data Source:* `{plate_comp_source}`

---

## 5. Hardware Latency & Deployment SLA Summary

| Task | Architecture | Checkpoint | Device | Mean Latency | Throughput | Target SLA | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Waste Detection | YOLO26-Small | `waste_yolo26s.pt` | RTX 5060 Ti | {waste_latency.get('latency_ms', 0.0):.2f} ms | {waste_latency.get('fps', 0.0):.1f} FPS | > 30 FPS | {'MET' if waste_latency.get('fps', 0.0) >= 30 else 'INVESTIGATE'} |
| Plate Detection | YOLO26-Nano | `plates_yolo26n.pt` | RTX 5060 Ti | {plates_latency.get('latency_ms', 0.0):.2f} ms | {plates_latency.get('fps', 0.0):.1f} FPS | > 60 FPS | {'MET' if plates_latency.get('fps', 0.0) >= 60 else 'INVESTIGATE'} |

---

## 6. Generated Visual Artifacts

- **Waste Prediction Grid (4x4):** `[waste_test_preds.jpg](waste_test_preds.jpg)`
- **Plates Prediction Grid (4x4):** `[plates_test_preds.jpg](plates_test_preds.jpg)`
- **Report Path:** `{report_path.as_posix()}`
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[INFO] Successfully generated Phase 1 Report at: {report_path}")


def evaluate_model(
    weights_path: Path,
    data_yaml: Path,
    project_dir: Path,
    exp_name: str,
    device: str = "0",
    batch: int = 16,
    imgsz: int = 640,
) -> Tuple[YOLO, Dict[str, Any]]:
    """Load YOLO model and execute validation on the test split."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file does not exist: {weights_path}")
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data_yaml}")

    print(f"[INFO] Loading model from: {weights_path}")
    model = YOLO(str(weights_path))

    print(f"[INFO] Running test evaluation on {data_yaml.name} (device={device}, batch={batch}, imgsz={imgsz})...")
    val_results = model.val(
        data=str(data_yaml),
        split="test",
        project=str(project_dir),
        name=exp_name,
        batch=batch,
        imgsz=imgsz,
        device=device,
        save_json=True,
        verbose=True,
    )

    metrics = extract_metrics(val_results)
    return model, metrics


def main() -> None:
    args = parse_args()

    # Convert paths
    waste_weights = Path(args.waste_weights)
    waste_data = Path(args.waste_data)
    waste_test_imgs = Path(args.waste_test_images)

    plates_weights = Path(args.plates_weights)
    plates_data = Path(args.plates_data)
    plates_test_imgs = Path(args.plates_test_images)

    project_dir = Path(args.project)
    output_dir = Path(args.output_dir)
    comparison_json = Path(args.comparison_json)
    baseline_meta = REPO_ROOT / "models" / "baselines" / "ishaqinu_yolo26n_license_plate_detection" / "evaluation_metrics.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" CivicSweep-AI: Phase 1 Model Evaluation & Benchmarking")
    print("=" * 70)
    print(f"Repository Root: {REPO_ROOT}")
    print(f"Device:          {args.device}")
    print(f"Eval Project:    {project_dir}")
    print(f"Output Dir:      {output_dir}")
    print("-" * 70)

    # Verify model weights before starting
    missing = []
    if not waste_weights.exists():
        missing.append(f"Waste model weights: {waste_weights}")
    if not plates_weights.exists():
        missing.append(f"Plates model weights: {plates_weights}")
    if missing:
        print("[ERROR] Required model weights not found:")
        for m in missing:
            print(f"  - {m}")
        print("Please ensure models are trained and checkpoints placed before running evaluation.")
        sys.exit(1)

    # 1. Evaluate Waste Detector
    print("\n[STEP 1/4] Evaluating Waste Detector on test split...")
    waste_model, waste_metrics = evaluate_model(
        weights_path=waste_weights,
        data_yaml=waste_data,
        project_dir=project_dir,
        exp_name="waste_test_eval",
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
    )

    # Benchmark Waste Detector Latency
    print("[INFO] Measuring single-frame inference latency for Waste Detector on GPU 0...")
    waste_sample = next(iter(sample_test_images(waste_test_imgs, n=1, seed=args.seed)), None)
    waste_latency = measure_latency(
        model=waste_model,
        device=args.device,
        warmup_iters=args.latency_warmup,
        test_iters=args.latency_iters,
        imgsz=args.imgsz,
        sample_img_path=waste_sample,
    )
    print(f"[INFO] Waste Detector Latency: {waste_latency['latency_ms']:.2f} ms ({waste_latency['fps']:.1f} FPS)")

    # Render Waste 4x4 Prediction Grid
    print("[INFO] Rendering 4x4 test prediction grid for Waste Detector...")
    waste_sample_images = sample_test_images(waste_test_imgs, n=16, seed=args.seed)
    waste_grid_path = output_dir / "waste_test_preds.jpg"
    render_prediction_grid(
        model=waste_model,
        images=waste_sample_images,
        output_path=waste_grid_path,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        cell_w=args.imgsz,
        cell_h=args.imgsz,
    )

    # 2. Evaluate Indian Plate Detector
    print("\n[STEP 2/4] Evaluating Plate Detector on test split...")
    plates_model, plates_metrics = evaluate_model(
        weights_path=plates_weights,
        data_yaml=plates_data,
        project_dir=project_dir,
        exp_name="plates_test_eval",
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
    )

    # Benchmark Plate Detector Latency
    print("[INFO] Measuring single-frame inference latency for Plate Detector on GPU 0...")
    plate_sample = next(iter(sample_test_images(plates_test_imgs, n=1, seed=args.seed)), None)
    plates_latency = measure_latency(
        model=plates_model,
        device=args.device,
        warmup_iters=args.latency_warmup,
        test_iters=args.latency_iters,
        imgsz=args.imgsz,
        sample_img_path=plate_sample,
    )
    print(f"[INFO] Plate Detector Latency: {plates_latency['latency_ms']:.2f} ms ({plates_latency['fps']:.1f} FPS)")

    # Render Plates 4x4 Prediction Grid
    print("[INFO] Rendering 4x4 test prediction grid for Plate Detector...")
    plates_sample_images = sample_test_images(plates_test_imgs, n=16, seed=args.seed)
    plates_grid_path = output_dir / "plates_test_preds.jpg"
    render_prediction_grid(
        model=plates_model,
        images=plates_sample_images,
        output_path=plates_grid_path,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        cell_w=args.imgsz,
        cell_h=args.imgsz,
    )

    # 3. Load baseline vs fine-tuned plate comparison
    print("\n[STEP 3/4] Compiling baseline vs fine-tuned plate comparison...")
    comp_source, comp_rows = load_plate_comparison(
        comparison_file=comparison_json,
        baseline_meta_file=baseline_meta,
        finetuned_metrics=plates_metrics,
    )
    print(f"[INFO] Comparison loaded from source: {comp_source}")

    # 4. Generate Comprehensive Markdown Report
    print("\n[STEP 4/4] Writing Phase 1 Markdown summary report...")
    report_path = output_dir / "PHASE1_REPORT.md"
    generate_markdown_report(
        waste_metrics=waste_metrics,
        waste_latency=waste_latency,
        plates_metrics=plates_metrics,
        plates_latency=plates_latency,
        plate_comp_rows=comp_rows,
        plate_comp_source=comp_source,
        waste_grid_path=waste_grid_path,
        plates_grid_path=plates_grid_path,
        report_path=report_path,
    )

    print("=" * 70)
    print(" Evaluation pipeline completed successfully!")
    print(f" Report: {report_path}")
    print(f" Waste Predictions Grid:  {waste_grid_path}")
    print(f" Plates Predictions Grid: {plates_grid_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
