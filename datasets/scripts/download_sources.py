#!/usr/bin/env python3
"""Idempotent source downloader for the CivicSweep-AI datasets.

Downloads open-source raw datasets into a RAW_DIR (default datasets/raw, override
with CIVICSWEEP_RAW_DIR) and copies the baseline checkpoint into models/baselines/.

Kaggle datasets named in the brief are attempted only when ~/.kaggle/kaggle.json
exists; otherwise the script logs a graceful fallback to equivalent public
Hugging Face / GitHub sources and continues.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_RAW = WORKSPACE / "datasets" / "raw"
RAW = Path(os.environ.get("CIVICSWEEP_RAW_DIR", str(DEFAULT_RAW))).resolve()
BASELINES = WORKSPACE / "models" / "baselines" / "ishaqinu_yolo26n_license_plate_detection"

TACO_REPO = "RandyHuynh5815/TACO-Reformatted-Full"
CLICK_REPO = "manjt/click_trash_dataset"
DOMESTIC_REPO = "Dataclusterlabspvtltd/Domestic-Trash-Garbage-Dataset"
VEHICLE_REPO = "Dataclusterlabspvtltd/Indian-Vehicle-Dataset"
PLATE_VOC_REPO = "Dataclusterlabspvtltd/indian-number-plates-dataset"
ANPR_REPO = "vinod2006/Anpr_V1"
CKPT_REPO = "ishaqinu/yolo26n-license-plate-detection"


def log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def hf_url(repo: str, path: str, repo_type: str = "datasets") -> str:
    return f"https://huggingface.co/{repo_type}/{repo}/resolve/main/{path}"


def hf_tree(repo: str, repo_type: str = "datasets") -> list[dict]:
    url = f"https://huggingface.co/api/{repo_type}/{repo}/tree/main?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def download(url: str, dest: Path, min_bytes: int = 1024) -> bool:
    """Stream-download a URL unless a non-trivial file already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log(f"skip (exists) {dest.name} [{dest.stat().st_size / 1e6:.1f} MB]")
        return True
    log(f"GET {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CivicSweep-AI/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download too small: {url}")
    tmp.replace(dest)
    log(f"done {dest.name} [{dest.stat().st_size / 1e6:.1f} MB]")
    return True


def hf_snapshot(repo: str, dest: Path, repo_type: str = "dataset") -> Path:
    """Use huggingface_hub snapshot_download with local_dir for multi-file repos."""
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for multi-file sources") from exc
    marker = dest / ".civicsweep_complete"
    if marker.exists():
        log(f"skip (complete) {dest.name}")
        return dest
    log(f"snapshot {repo} -> {dest}")
    snapshot_download(repo_id=repo, repo_type=repo_type, local_dir=str(dest),
                      ignore_patterns=[".gitattributes", "*.DS_Store"])
    marker.write_text(repo, encoding="utf-8")
    return dest


def kaggle_fallback() -> None:
    """Attempt the brief's Kaggle sources only if credentials exist."""
    key = Path.home() / ".kaggle" / "kaggle.json"
    if not key.exists():
        log("Kaggle API key missing -> using public HF mirrors for TACO and Indian plate YOLO data")
        return
    log("Kaggle key present; optional Kaggle mirror download is left to the curator script "
        "(public HF sources already cover both datasets)")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    BASELINES.mkdir(parents=True, exist_ok=True)
    log(f"RAW_DIR={RAW}")
    kaggle_fallback()

    # TACO (primary waste base): parquet shards with embedded images + boxes
    for entry in hf_tree(TACO_REPO):
        p = entry.get("path", "")
        if p.startswith("data/") and p.endswith(".parquet"):
            download(hf_url(TACO_REPO, p), RAW / "taco" / Path(p).name, min_bytes=10_000)

    # CLICK Trash: 1,126 outdoor litter photos, YOLO + COCO, multi-class label space
    download(hf_url(CLICK_REPO, "data.zip"), RAW / "click_trash" / "data.zip",
             min_bytes=100_000_000)

    # Official TACO category names (to decode integer category ids in the parquet)
    download("https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json",
             RAW / "taco" / "taco_annotations.json", min_bytes=100_000)

    # Domestic trash piles (Pascal VOC) and Indian road vehicle scenes (hard negatives)
    hf_snapshot(DOMESTIC_REPO, RAW / "domestic_trash")
    hf_snapshot(VEHICLE_REPO, RAW / "indian_vehicles")
    hf_snapshot(PLATE_VOC_REPO, RAW / "indian_number_plates")

    # Indian ANPR YOLO dataset (primary plate base)
    download(hf_url(ANPR_REPO, "dataset.zip"), RAW / "anpr" / "dataset.zip",
             min_bytes=100_000_000)

    # Baseline pretrained checkpoint (snapshot handles HF's signed CDN redirects)
    hf_snapshot(CKPT_REPO, BASELINES, repo_type="model")

    log("all sources ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
