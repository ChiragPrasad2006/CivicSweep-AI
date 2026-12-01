# CivicSweep-AI Phase 1 Model Evaluation & Benchmarking Report

**Generated:** 2026-11-30 14:27:50 UTC  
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
| `waste_yolo26s.pt` | `test` | 0.7114 | 0.3461 | 0.4750 | 0.3711 |

### Per-Class Test Performance
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **garbage_bag** | 0.5756 | 0.3846 | 0.3837 | 0.3586 |
| 1 | **waste_pile** | 0.7142 | 0.2143 | 0.4177 | 0.2834 |
| 2 | **loose_litter** | 0.8444 | 0.4393 | 0.6236 | 0.4712 |

### Single-Frame Latency (RTX 5060 Ti)
- **Mean Forward Latency:** `20.75 ms / frame`
- **Throughput:** `48.2 FPS`
- **Min / Max Latency:** `19.46 ms` / `22.94 ms`
- **Standard Deviation:** `0.77 ms`

### Qualitative Prediction Sample (4x4 Grid)
- **File Path:** `C:/Users/Kmai1/Documents/GitHub/CivicSweep-AI/models/trained/waste_test_preds.jpg`
- **Relative Path:** `models/trained/waste_test_preds.jpg`

---

## 3. Indian License Plate Detector Evaluation (`plates_yolo26n.pt`)

### Overall Test Metrics
| Model Checkpoint | Test Split | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plates_yolo26n.pt` | `test` | 0.8087 | 0.7778 | 0.7577 | 0.3454 |

### Per-Class Test Performance
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **number_plate** | 0.8087 | 0.7778 | 0.7577 | 0.3454 |

### Single-Frame Latency (RTX 5060 Ti)
- **Mean Forward Latency:** `25.26 ms / frame`
- **Throughput:** `39.6 FPS`
- **Min / Max Latency:** `24.23 ms` / `29.22 ms`
- **Standard Deviation:** `0.75 ms`

### Qualitative Prediction Sample (4x4 Grid)
- **File Path:** `C:/Users/Kmai1/Documents/GitHub/CivicSweep-AI/models/trained/plates_test_preds.jpg`
- **Relative Path:** `models/trained/plates_test_preds.jpg`

---

## 4. Baseline vs. Fine-Tuned Plate Detector Comparison

Comparison between the off-the-shelf ALPR baseline (`alpr_26n.pt`) and the domain-fine-tuned Indian vehicle plate detector (`plates_yolo26n.pt`):

| Evaluation Metric | Baseline (`alpr_26n.pt`) | Fine-Tuned (`plates_yolo26n.pt`) | Delta (Improvement) |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.9856 | 0.8087 | -0.1769 |
| **Recall** | 0.9585 | 0.7778 | -0.1807 |
| **mAP@50** | 0.9642 | 0.7577 | -0.2065 |
| **mAP@50-95** | 0.6904 | 0.3454 | -0.3450 |

*Comparison Data Source:* `C:\Users\Kmai1\Documents\GitHub\CivicSweep-AI\models\baselines\ishaqinu_yolo26n_license_plate_detection\evaluation_metrics.json`

---

## 5. Hardware Latency & Deployment SLA Summary

| Task | Architecture | Checkpoint | Device | Mean Latency | Throughput | Target SLA | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Waste Detection | YOLO26-Small | `waste_yolo26s.pt` | RTX 5060 Ti | 20.75 ms | 48.2 FPS | > 30 FPS | MET |
| Plate Detection | YOLO26-Nano | `plates_yolo26n.pt` | RTX 5060 Ti | 25.26 ms | 39.6 FPS | > 60 FPS | INVESTIGATE |

---

## 6. Generated Visual Artifacts

- **Waste Prediction Grid (4x4):** `[waste_test_preds.jpg](waste_test_preds.jpg)`
- **Plates Prediction Grid (4x4):** `[plates_test_preds.jpg](plates_test_preds.jpg)`
- **Report Path:** `C:/Users/Kmai1/Documents/GitHub/CivicSweep-AI/models/trained/PHASE1_REPORT.md`
