# CivicSweep-AI curated datasets

Run the pipeline from the repository root (works with any Python 3.10+ env that has
`numpy`, `pandas`, `pyarrow`, `Pillow`, `huggingface_hub`; no Kaggle key required):

```bash
export CIVICSWEEP_RAW_DIR=/path/with/free/space   # optional; defaults to datasets/raw
python datasets/scripts/download_sources.py
python datasets/scripts/curate_waste_dataset.py
python datasets/scripts/curate_plate_dataset.py
python datasets/scripts/verify_datasets.py
```

`_rebalance_waste.py` is a one-off helper that raised the hard-negative share of an
already-built waste dataset to ~12% without re-staging the multi-GB sources; a fresh
run of `curate_waste_dataset.py` includes those same road frames directly.

All scripts are idempotent: finished downloads are skipped and dataset folders are
rebuilt from scratch on each curation run.

## `waste_detection/` — 3 classes

| Class id | Class | Incoming categories mapped into it |
|---|---|---|
| 0 | `garbage_bag` | TACO paper bags / garbage bags / carrier bags / polypropylene bags; CLICK `Plastic Bag` |
| 1 | `waste_pile` | Indian domestic trash-heap boxes; large TACO "unlabeled litter"/food-waste regions (area >= 0.08) |
| 2 | `loose_litter` | bottles, packets, wrappers, cardboard, cans, tissues, cups, straws, etc. |

Sources:
- **TACO** (`RandyHuynh5815/TACO-Reformatted-Full`, 1,500 roadside litter photos) — public HF mirror of the TACO dataset named in the brief; category ids decoded with the official `pedropro/TACO` annotation JSON.
- **CLICK Trash** (`manjt/click_trash_dataset`, 1,126 hand-reviewed outdoor litter photos) — outdoor ground/paths perspective, 13 fine-grained material classes.
- **Domestic Trash / Garbage** (`Dataclusterlabspvtltd`, VOC boxes) — Indian trash heaps, supplies `waste_pile`.
- **Indian-Vehicle-Dataset** (`Dataclusterlabspvtltd`) — clean road/commuter scenes used as ~12% hard negatives with empty label files.

Cleaning: microscopic boxes (normalised area < 0.0008) dropped; boxes clamped into
`[0,1]`; corrupt/broken images skipped; perceptual-hash (dHash, Hamming <= 4)
near-duplicates removed; images resized to max side 1280 px. Split is stratified
by dominant class at 80/15/5.

## `indian_plates/` — 1 class

| Class id | Class |
|---|---|
| 0 | `number_plate` |

Sources:
- **`vinod2006/Anpr_V1`** — 1,842 Indian road images (cars, scooters, auto-rickshaws, trucks) with YOLO plate boxes.
- **`Dataclusterlabspvtltd/indian-number-plates-dataset`** — additional Indian plate close-ups (VOC → YOLO).

The brief's Kaggle datasets were substituted with these public mirrors because no
`~/.kaggle/kaggle.json` was present; `download_sources.py` logs the fallback and
continues. Split is 80/15/5.

## Baseline checkpoint

`models/baselines/ishaqinu_yolo26n_license_plate_detection/` contains the requested
pretrained `alpr_26n.pt` (plus ONNX/config files where available) for zero-shot
benchmarking before fine-tuning.
