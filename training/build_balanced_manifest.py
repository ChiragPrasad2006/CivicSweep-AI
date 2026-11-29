#!/usr/bin/env python3
"""
Build class-balanced manifest for waste detection training.

Oversamples underrepresented classes (garbage_bag and waste_pile) by repeating
images containing them 4x, while keeping loose_litter-only images and empty
background images at 1x. Shuffles deterministically and writes train_balanced.txt
and data_balanced.yaml.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import platform
import random
import sys

VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG", ".WEBP")

CLASS_NAMES = {
    0: "garbage_bag",
    1: "waste_pile",
    2: "loose_litter",
}


def to_windows_posix(path: Path) -> str:
    """Format path as a Windows-compatible forward-slash posix path."""
    posix_str = path.resolve().as_posix()
    # Normalize WSL /mnt/<drive>/path to <Drive>:/path
    if posix_str.startswith("/mnt/") and len(posix_str) > 6 and posix_str[6] == "/":
        drive = posix_str[5].upper()
        return f"{drive}:{posix_str[6:]}"
    return posix_str


def resolve_repo_root(cli_repo_root: str | None) -> Path:
    """Resolve repository root dynamically or from CLI arg."""
    if cli_repo_root:
        p_str = cli_repo_root.replace("\\", "/")
        if len(p_str) > 2 and p_str[1] == ":" and p_str[2] == "/":
            if platform.system() != "Windows":
                drive = p_str[0].lower()
                p_str = f"/mnt/{drive}{p_str[2:]}"
        return Path(p_str).resolve()
    return Path(__file__).resolve().parent.parent


def find_matching_image(images_dir: Path, stem: str) -> Path:
    """Locate matching image for a given label stem across supported extensions."""
    for ext in VALID_IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Matching image for label '{stem}' not found in '{images_dir}' "
        f"(checked extensions: {', '.join(VALID_IMAGE_EXTENSIONS)})"
    )


def read_data_yaml(yaml_path: Path) -> dict:
    """Read existing data.yaml (supports PyYAML if present, with simple fallback)."""
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Source data.yaml not found at: {yaml_path}")

    try:
        import yaml
        with open(yaml_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        config = {}
        with open(yaml_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str or line_str.startswith("#"):
                    continue
                if ":" in line_str:
                    k, v = line_str.split(":", 1)
                    config[k.strip()] = v.strip()
        return config


def write_data_balanced_yaml(output_path: Path, dataset_path_posix: str) -> None:
    """Write data_balanced.yaml with required configuration."""
    content = (
        "# CivicSweep AI - waste detector (class-balanced manifest)\n"
        f"path: {dataset_path_posix}\n"
        "train: train_balanced.txt\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names: ['garbage_bag', 'waste_pile', 'loose_litter']\n"
    )
    with open(output_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)


def build_manifest(repo_root: Path) -> None:
    dataset_dir = repo_root / "datasets" / "waste_detection"
    labels_dir = dataset_dir / "labels" / "train"
    images_dir = dataset_dir / "images" / "train"
    source_yaml_path = dataset_dir / "data.yaml"
    output_manifest_path = dataset_dir / "train_balanced.txt"
    output_yaml_path = dataset_dir / "data_balanced.yaml"

    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    # Read existing data.yaml
    _ = read_data_yaml(source_yaml_path)

    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise FileNotFoundError(f"No label files found in {labels_dir}")

    total_unique = len(label_files)
    manifest_entries: list[str] = []

    before_counts = Counter()
    after_counts = Counter()
    bg_before = 0
    bg_after = 0

    for label_file in label_files:
        image_path = find_matching_image(images_dir, label_file.stem)
        posix_img_path = to_windows_posix(image_path)

        classes_in_file: list[int] = []
        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    classes_in_file.append(int(parts[0]))

        file_counts = Counter(classes_in_file)
        for cls_id, cnt in file_counts.items():
            before_counts[cls_id] += cnt

        # Oversampling rule:
        # Repeat 4x if containing class 0 (garbage_bag) or class 1 (waste_pile).
        # Loose_litter-only (class 2) and empty background images remain 1x.
        has_rare_class = (0 in file_counts) or (1 in file_counts)
        multiplier = 4 if has_rare_class else 1

        is_background = len(classes_in_file) == 0
        if is_background:
            bg_before += 1
            bg_after += multiplier

        for cls_id, cnt in file_counts.items():
            after_counts[cls_id] += cnt * multiplier

        manifest_entries.extend([posix_img_path] * multiplier)

    # Deterministic shuffle
    random.Random(42).shuffle(manifest_entries)

    # Write train_balanced.txt
    with open(output_manifest_path, "w", encoding="utf-8", newline="\n") as f:
        for entry in manifest_entries:
            f.write(f"{entry}\n")

    # Write data_balanced.yaml
    dataset_posix_path = to_windows_posix(dataset_dir)
    write_data_balanced_yaml(output_yaml_path, dataset_posix_path)

    # Print summary
    print("=" * 66)
    print("           Waste Detection Balanced Manifest Summary")
    print("=" * 66)
    print(f"Dataset root:                       {dataset_posix_path}")
    print(f"Total unique train images:          {total_unique}")
    print(f"Total manifest entries (balanced):  {len(manifest_entries)}")
    print("-" * 66)
    print(f"{'Class ID & Name':<28} {'Before':>10} {'After':>10} {'Factor':>12}")
    print("-" * 66)
    for cls_id in (0, 1, 2):
        name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        b = before_counts[cls_id]
        a = after_counts[cls_id]
        factor = (a / b) if b > 0 else 0.0
        label_str = f"{cls_id}: {name}"
        print(f"{label_str:<28} {b:>10} {a:>10} {factor:>11.2f}x")
    bg_factor = (bg_after / bg_before) if bg_before > 0 else 0.0
    print(f"{'Background images (empty)':<28} {bg_before:>10} {bg_after:>10} {bg_factor:>11.2f}x")
    print("=" * 66)
    print(f"Manifest written: {output_manifest_path}")
    print(f"Config written:   {output_yaml_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build class-balanced manifest for waste detection training."
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default=None,
        help="Repository root directory (defaults dynamically to parent of training/)",
    )
    args = parser.parse_args()

    repo_root = resolve_repo_root(args.repo_root)
    build_manifest(repo_root)


if __name__ == "__main__":
    main()
