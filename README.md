# PCB Edge Inspection

Edge AI system for PCB defect detection and quality inspection using a fine-tuned YOLO object detection model, FastAPI backend, a browser-based operator dashboard with USB-camera capture, NVIDIA Jetson Orin Nano deployment, and TensorRT FP16 optimization.

<p align="center">
  <img src="git_assets/system_architecture_phase2.png" alt="PCB Edge Inspection System Architecture" width="100%">
</p>

<p align="center">
  <em>End-to-end PCB defect inspection pipeline with image upload, live camera input, FastAPI, YOLOv8n, TensorRT FP16, and NVIDIA Jetson Orin Nano deployment.</em>
</p>

---

## Project Overview

This project develops an end-to-end computer vision system for automated PCB manufacturing defect inspection.

A fine-tuned YOLOv8n model detects manufacturing defects in PCB images. Model predictions are processed by a decision engine that converts raw detections into an application-level inspection result.

The system currently detects three PCB defect classes:

- `missing_hole`
- `mouse_bite`
- `open_circuit`

The backend exposes the inspection pipeline through a FastAPI service that returns structured inspection results.

A browser-based operator dashboard, served by the same FastAPI application, lets an operator upload a PCB image or capture a frame from a USB camera, run the inspection, and review the result with bounding boxes drawn on the image.

The system runs on an NVIDIA Jetson Orin Nano Developer Kit using Docker, CUDA, and a TensorRT FP16 engine. The Docker image carries the application code and dashboard; the TensorRT engine is mounted at runtime.

---

## System Architecture

```text
PCB Image Upload                    USB Camera (Jetson)
        │                                   ↓
        │                      FastAPI /camera/snapshot
        │                                   ↓
        └─────────────────┬─────────────────┘
                          ↓
            Operator Dashboard (browser)
                          ↓
                FastAPI /inspect Endpoint
                          ↓
                 Fine-Tuned YOLOv8n
                          ↓
             PyTorch / TensorRT Inference
                          ↓
                  Defect Detection
                          ↓
           Class + Bounding Box + Confidence
                          ↓
                Frame-Quality Check
                          ↓
                   Decision Engine
                          ↓
        FAIL / UNCERTAIN / PASS (optional, off by default)
                          ↓
              Structured JSON Response
                          ↓
      Result Panel + Bounding-Box Overlay (dashboard)

Request or camera failure → ERROR (not a verdict about the board)
```

The architecture separates four responsibilities:

1. **Perception** — detect PCB defects using YOLO.
2. **Optimization** — accelerate inference using TensorRT on NVIDIA Jetson.
3. **Decision making** — check frame quality and convert detections into inspection decisions.
4. **Presentation** — show structured results in an operator dashboard, and to other clients through an API.

An inspection returns `FAIL` or `UNCERTAIN` by default. `PASS` is optional and disabled unless `PCB_ALLOW_PASS=1` is set. `ERROR` marks a failure and says nothing about the board: the API reports a failed request with an HTTP error status, which the dashboard shows as an `ERROR` badge. See [Decision Engine](#decision-engine).

## Demo

The following demo shows the trained PCB defect detector processing representative held-out test images and returning defect classifications, confidence scores, and inspection decisions.

<p align="center">
  <img src="git_assets/pcb_detection_demo.gif" alt="PCB Defect Detection Demo" width="80%">
</p>

<p align="center">
  <em>YOLOv8n PCB defect detection on held-out examples for missing_hole, mouse_bite, and open_circuit.</em>
</p>
---

## Dataset

The project uses the **PCB Error Detection** dataset from Roboflow Universe.

Dataset information:

- Workspace: `pcb-error-detection`
- Project: `defect-vtuov`
- Version used: `5`
- License: `CC BY 4.0`
- Task: Object Detection

The dataset itself is not stored in this GitHub repository.

### Defect Classes

The dataset contains three classes:

1. `missing_hole`
2. `mouse_bite`
3. `open_circuit`

### Dataset Split

The downloaded training set contained augmented copies of the original training images.

The final split used for this project is:

| Split | Images |
| --- | ---: |
| Training | 1,938 |
| Validation | 115 |
| Held-out Test | 116 |

The 1,938 training images were generated from **969 unique source training images**, with two generated versions for each source image.

Each of these 969 unique crops is present twice: once in color and once as a Rec.709 grayscale copy. The 1,938 training images are therefore **not 1,938 independent images**. The validation and test images are color only.

The original validation pool contained 231 images. It was reproducibly divided into validation and test sets using a fixed random seed.

The held-out test set was kept separate from model training and model selection.

### Dataset Limitation

All available training, validation, and test images contain at least one annotated defect.

There are currently **no confirmed defect-free PCB images** in the dataset.

Because of this limitation, the system cannot yet scientifically validate the rule:

```text
No detected defect → PASS
```

A missing detection could represent either:

- a genuinely defect-free PCB, or
- a defect that the model failed to detect.

Therefore, the current backend conservatively returns:

```text
Reliable defect detected
→ FAIL

Only medium-confidence detections
→ UNCERTAIN

No defect detected
→ UNCERTAIN
```

Defect-free PCB images will be needed before a reliable `PASS` decision can be validated.

---

## Model

### Baseline Model

The detector is based on:

```text
YOLOv8n
```

The model was initialized using pretrained YOLO weights and fine-tuned for the three PCB defect classes.

### Training Configuration

| Parameter | Value |
| --- | --- |
| Model | YOLOv8n |
| Epochs | 30 |
| Image size | 416 × 416 |
| Batch size | 8 |
| Training device | CPU |
| Python | 3.11 |
| Random seed | 42 |
| Training images | 1,938 |
| Validation images | 115 |
| Test images | 116 |

The model was trained in the local development environment using CPU-based PyTorch.

---

## Baseline Evaluation Results

### Held-Out Test Results

The selected baseline model was evaluated on the separate 116-image held-out test set.

The test set contained **248 labeled defect instances**.

| Metric | Result |
| --- | ---: |
| Precision | **96.2%** |
| Recall | **95.7%** |
| mAP@0.50 | **96.6%** |
| mAP@0.50:0.95 | **54.9%** |

### Example Held-Out Test Detections

The following examples show predictions from the trained YOLOv8n model on representative held-out test images from all three defect classes.

<p align="center">
  <img src="git_assets/sample_detections.png" alt="PCB Defect Detection Examples" width="100%">
</p>

<p align="center">
  <em>Representative detections for missing_hole, mouse_bite, and open_circuit from the held-out test set.</em>
</p>

### Per-Class Test Results

| Defect Class | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| --- | ---: | ---: | ---: | ---: |
| `missing_hole` | 98.8% | 93.9% | 97.1% | 60.3% |
| `mouse_bite` | 93.1% | 97.2% | 95.7% | 55.9% |
| `open_circuit` | 96.7% | 96.2% | 96.9% | 48.6% |

The results show strong defect-detection performance across all three classes.

The lower mAP@0.50:0.95 values indicate that exact bounding-box localization is more difficult than determining whether a defect exists and approximately where it is located.

---

## Validation Results

The final validation results were:

| Metric | Result |
| --- | ---: |
| Precision | 97.8% |
| Recall | 96.6% |
| mAP@0.50 | 97.7% |
| mAP@0.50:0.95 | 58.0% |

These validation figures, and the held-out test figures above, are a **known-board result**. A later audit found that every board appears in all splits and that 115 of the 116 test images share a source photo with training images. See [Phase 2: Leakage Audit, Unseen-Board Evaluation and Threshold Calibration](#phase-2-leakage-audit-unseen-board-evaluation-and-threshold-calibration).

---

## Phase 2: Leakage Audit, Unseen-Board Evaluation and Threshold Calibration

### Leakage Audit

Two read-only scripts check whether the test and validation images are related to the training images:

| Script | Checks |
| --- | --- |
| `scripts/audit_split.py` | name keys (same base name after removing Roboflow's `.rf.<hash>` suffix, same source photo after removing the crop suffix, same leading board id) and an image-content near-duplicate check using an 8 × 8 dHash |
| `scripts/audit_pairs.py` | parses the full file names into variant, board, defect, source photo and crop; reports source-photo and board overlap with training; compares 16 × 16 dHash distances for same-source and different-source images; saves a picture of test images next to same-source training crops |

```bash
python scripts/audit_split.py
python scripts/audit_pairs.py
```

Findings on the original split:

| Check | Result |
| --- | --- |
| Boards present in the training, validation and test splits | all 10 boards in all three |
| Test images sharing a source photo with a training image | 115 / 116 |
| Validation images sharing a source photo with a training image | 112 / 115 |
| Test images with the same base name as a training image | 0 / 116 |
| Median 16 × 16 dHash distance from a test image to the closest training image of the **same** source photo (256 bits) | 120 |
| Median distance to the closest training image of a **different** source photo | 1 |

No test image shares a base name with a training image, but the splits are not independent. There are also near-identical images across different source photos, so separating the data by source photo alone would not be enough.

The board-ID check in `audit_split.py` does not parse the `l_light_` file names, so board-level findings come from `audit_pairs.py` and the [split manifest](results/phase2/unseen_boards/split_manifest.csv).

The audit writes `audit_report.csv` and `audit_pairs.png`. Both are local outputs and are not committed.

### Two Evaluation Protocols

**A. Known-board:** the original split. Every test board also appears in training.

**B. Unseen-board:** whole boards are held out. `scripts/make_board_split.py` selects them with random seed 42: boards `06` and `09` for test, board `10` for validation, and the remaining 7 boards for training. It writes a new folder, `data/pcb_boards/`, and does not change the original data.

```bash
python scripts/make_board_split.py
```

Unseen-board split sizes, from [split_manifest.csv](results/phase2/unseen_boards/split_manifest.csv):

| Split | Boards | Images | Color | Grayscale |
| --- | --- | ---: | ---: | ---: |
| Training | `01`, `04`, `05`, `07`, `08`, `11`, `12` | 1,564 | 866 | 698 |
| Validation | `10` | 71 | 71 | 0 |
| Test | `06`, `09` | 263 | 263 | 0 |

The training boards keep both color and grayscale copies where both exist. Crops that came from the original validation and test splits exist in color only. The held-out boards use color images only.

### Results

Both protocols use the same training recipe: YOLOv8n, 30 epochs, image size 416, batch size 16, seed 42, trained on the Jetson with `scripts/train_experiment.py`.

```bash
python3 scripts/train_experiment.py --dataset-dir data/pcb_defects --name gpu_known_boards --device 0 --batch 16 --workers 2
python3 scripts/train_experiment.py --dataset-dir data/pcb_boards --name gpu_unseen_boards --device 0 --batch 16 --workers 2
```

Test results:

| Protocol | Test images | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| A. Known-board | 116 | 96.0% | 55.1% | 96.5% | 96.0% |
| B. Unseen-board | 263 | 88.3% | 43.7% | 81.6% | 82.1% |

Per-class test results:

| Protocol | Defect Class | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| --- | --- | ---: | ---: | ---: | ---: |
| A. Known-board | `missing_hole` | 98.8% | 96.5% | 97.4% | 61.2% |
| A. Known-board | `mouse_bite` | 95.8% | 97.0% | 95.9% | 54.5% |
| A. Known-board | `open_circuit` | 94.9% | 94.6% | 94.6% | 49.5% |
| B. Unseen-board | `missing_hole` | 69.1% | 98.9% | 95.7% | 51.9% |
| B. Unseen-board | `mouse_bite` | 93.0% | 76.5% | 87.9% | 39.0% |
| B. Unseen-board | `open_circuit` | 82.7% | 70.9% | 81.1% | 40.0% |

The known-board run here is a separate training run from the baseline reported above (Jetson with batch size 16, against CPU with batch size 8), so its numbers differ slightly.

Metrics, training curves and training arguments are in [results/phase2/known_boards/](results/phase2/known_boards/) and [results/phase2/unseen_boards/](results/phase2/unseen_boards/).

<p align="center">
  <img src="git_assets/protocol_comparison.png" alt="Known-board vs unseen-board test results" width="85%">
</p>

<p align="center">
  <em>Known-board vs unseen-board test results (30 epochs, 416 px, seed 42, one run each). Known-board test images share source photos with training images; the unseen-board test uses boards 06 and 09 (263 images), held out of training entirely.</em>
</p>

| A. Known-board | B. Unseen-board |
| :---: | :---: |
| <img src="results/phase2/known_boards/confusion_matrix_normalized.png" alt="Normalized confusion matrix, known-board test" width="100%"> | <img src="results/phase2/unseen_boards/confusion_matrix_normalized.png" alt="Normalized confusion matrix, unseen-board test" width="100%"> |
| <img src="results/phase2/known_boards/BoxPR_curve.png" alt="Precision-recall curve, known-board test" width="100%"> | <img src="results/phase2/unseen_boards/BoxPR_curve.png" alt="Precision-recall curve, unseen-board test" width="100%"> |

### Caveats

- The unseen-board number comes from a single split and a single training run.
- There are few boards: only 2 are held out for test and 1 for validation.
- The dataset has no defect-free images.
- The two protocols have different training and test sets, so the difference between them is not measured on the same images.

### Threshold Calibration

`scripts/calibrate_thresholds.py` calibrates the decision thresholds:

- thresholds are selected on the **validation split only**, then applied to the test split
- positives are the labeled images, each containing at least one defect
- defect-free negatives are 300 × 300 crops from regions without labels (at least 20 px from any labeled box, blank crops skipped), run at image size 224 so the board appears at about the same scale
- 400 negative crops are used per split
- the weights calibrated are those of the CPU baseline model (`yolov8n_pcb_baseline/weights/best.pt`)

```bash
python scripts/calibrate_thresholds.py --weights runs/detect/training_runs/yolov8n_pcb_baseline/weights/best.pt
python scripts/calibrate_thresholds.py --weights runs/detect/training_runs/yolov8n_pcb_baseline/weights/best.pt --t-fail 0.45 --t-unc 0.10 --tag plateau
```

#### Two Policies

**Policy v1 (automatic rule).** `T_fail` is the smallest threshold at which at most 2% of defect-free crops are flagged and detection precision is at least 95%. `T_uncertain` is the smallest threshold at which at most 10% of defect-free crops get any detection. The rule selected `T_fail` = 0.10 and `T_uncertain` = 0.05.

**Final choice.** Policy v1 picked the edge of a plateau, which was judged too permissive after reading the validation table:

| Threshold (validation) | Image recall | Detection precision | Defect-free crops flagged |
| ---: | ---: | ---: | ---: |
| 0.05 | 100.0% | 93.3% | 5.25% |
| 0.10 | 99.1% | 95.3% | 1.75% |
| 0.45 | 99.1% | 97.6% | 1.00% |
| 0.50 | 98.3% | 97.6% | 1.00% |

<p align="center">
  <img src="git_assets/threshold_tradeoff.png" alt="Validation-set threshold trade-off: defective images caught and defect-free crops falsely flagged" width="70%">
</p>

<p align="center">
  <em>Threshold trade-off computed on the validation set only. Rates are per crop, the clean crops include plain substrate, and the thresholds were calibrated on known boards. Dashed lines mark the chosen UNCERTAIN (0.10) and FAIL (0.45) thresholds.</em>
</p>

The final values are `T_fail` = 0.45 and `T_uncertain` = 0.10, with a detector confidence floor of 0.10. They were set by hand, overriding the rule.

**The test results of policy v1 had been seen before this choice was made.** The test figures for the final thresholds are therefore not a fully untouched held-out result.

| Outcome | v1 validation | v1 test | **Chosen validation** | **Chosen test** |
| --- | ---: | ---: | ---: | ---: |
| Defective images → FAIL | 99.1% | 98.3% | **99.1%** | **98.3%** |
| Defective images → UNCERTAIN | 0.9% | 0.0% | **0.0%** | **0.0%** |
| Defective images → PASS (false pass) | 0.0% | 1.7% | **0.9%** | **1.7%** |
| Defect-free crops → FAIL (false alarm) | 1.75% | 2.25% | **1.00%** | **0.75%** |
| Defect-free crops → UNCERTAIN | 3.50% | 7.00% | **0.75%** | **1.50%** |
| Defect-free crops → PASS | 94.75% | 90.75% | **98.25%** | **97.75%** |

The PASS rows describe what the thresholds would give with PASS enabled. In all four result columns, each defective image that was marked FAIL had at least one correct detection at or above `T_fail`.

Full tables are in [calibration_summary.json](results/phase2/calibration/calibration_summary.json) (policy v1) and [calibration_summary_plateau.json](results/phase2/calibration/calibration_summary_plateau.json) (chosen policy).

### Limitations of the Calibration

- Rates for defect-free samples are per crop, not per board.
- The negatives include a lot of plain substrate, so the false-alarm rates are optimistic.
- The thresholds were tuned on known boards and are not expected to transfer unchanged to unseen boards or to the real camera.
- The frame-quality cutoffs (brightness 35–200, sharpness 15) are initial values that still need to be recalibrated on real Logitech C270 frames.
- The calibration run used a maximum brightness cutoff of 225 for its frame-quality statistics; the cutoff has since been lowered to 200. A detection above the thresholds produces `FAIL` or `UNCERTAIN` regardless of frame quality. The reported clean-crop PASS rate is based on detection confidence only: `calibrate_thresholds.py` does not apply the frame-quality check to it. With the check active in the backend, any clean crop judged unusable would be `UNCERTAIN` instead of `PASS`.

---

## Local Backend Inference Performance

The complete backend pipeline was initially benchmarked on an Intel Core i5-13420H CPU.

A six-run benchmark produced:

```text
Run 1: 2124.68 ms
Run 2:   96.53 ms
Run 3:   35.82 ms
Run 4:   38.52 ms
Run 5:   36.15 ms
Run 6:   35.76 ms
```

Summary:

| Measurement | Latency |
| --- | ---: |
| Cold first inference | 2124.68 ms |
| Average warm latency | 48.56 ms |
| Fastest warm latency | 35.76 ms |
| Slowest warm latency | 96.53 ms |

The large first-request latency is caused by model and runtime warm-up.

Once the model is loaded and warmed up, backend inspection operates in approximately the 36–50 ms range on the development-machine CPU.

The backend loads the YOLO model once when the service starts rather than reloading it for each request.

---

## Project Structure

Files tracked in Git:

```text
pcb-edge-inspection/
│
├── src/
│   ├── __init__.py
│   ├── inference.py
│   ├── decision_engine.py
│   ├── quality.py
│   ├── stream_decider.py
│   ├── stream_session.py
│   ├── backend.py
│   ├── camera.py
│   ├── runtime_info.py
│   └── api.py
│
├── scripts/
│   ├── smoke_test.py
│   ├── split_valid_test.py
│   ├── train.py
│   ├── evaluate.py
│   ├── benchmark_backend.py
│   ├── audit_split.py
│   ├── audit_pairs.py
│   ├── make_board_split.py
│   ├── train_experiment.py
│   ├── calibrate_thresholds.py
│   ├── eval_precision.py
│   ├── create_readme_detection_examples.py
│   ├── create_readme_latency_chart.py
│   ├── create_readme_demo_gif.py
│   ├── create_readme_phase2_charts.py   # draws the two Phase 2 charts from results/phase2/
│   └── create_readme_architecture.py    # draws the system overview diagram
│
├── tests/
│   ├── test_decision_engine.py
│   ├── test_quality.py
│   ├── test_stream_decider.py
│   ├── test_stream_session.py
│   └── test_stream_api.py
│
├── results/
│   └── phase2/
│       ├── known_boards/
│       ├── unseen_boards/
│       └── calibration/
│
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── git_assets/
│   ├── system_architecture.png
│   ├── sample_detections.png
│   ├── latency_comparison.png
│   ├── pcb_detection_demo.gif
│   ├── system_architecture_phase2.png   # system overview diagram used at the top of this README
│   ├── protocol_comparison.png          # known-board vs unseen-board test chart
│   ├── threshold_tradeoff.png           # validation threshold trade-off chart
│   ├── live_inspection_demo.gif         # informal screen recording of live inspection
│   ├── live_inspection_session.png      # live session summary on a real PCB
│   └── live_inspection_unconfirmed.png  # motion-blurred frame with unconfirmed detections
│
├── Dockerfile.jetson
├── .dockerignore
├── .gitattributes
├── .gitignore
├── requirements.txt
└── README.md
```

Two scripts regenerate the README visuals from the repository root:

```bash
python scripts/create_readme_phase2_charts.py   # protocol_comparison.png and threshold_tradeoff.png
python scripts/create_readme_architecture.py    # system_architecture_phase2.png
```

`create_readme_phase2_charts.py` reads `results/phase2/known_boards/test_metrics.json`, `results/phase2/unseen_boards/test_metrics.json` and `results/phase2/calibration/calibration_summary_plateau.json`. `create_readme_architecture.py` reads no files; the values shown in the diagram are written in the script. The live-inspection GIF and screenshots are screen captures and are not generated by a script.

The `data/`, `runs/` and `training_runs/` folders are ignored by Git, so the dataset and generated training outputs are not in the repository. PyTorch model weight files (`*.pt`) are also ignored.

The TensorRT engine is generated on the target Jetson device and mounted into the application container at runtime rather than being baked into the Docker image. The application code (`src/`) and the dashboard (`frontend/`) are baked into the image.

---

## Python Environment

Recommended local Python version:

```text
Python 3.11
```

Install dependencies using:

```bash
pip install -r requirements.txt
```

Current direct project dependencies:

```text
ultralytics==8.4.184
fastapi==0.162.0
uvicorn==0.54.0
python-multipart==0.0.32
```

---

## Training

Run baseline training from the repository root:

```bash
python scripts/train.py
```

The current training script:

- loads pretrained YOLOv8n weights
- fine-tunes the model for three PCB defect classes
- trains for 30 epochs
- uses 416 × 416 images
- validates during training
- saves the best and final model weights

Model weights and generated training outputs are intentionally excluded from Git tracking.

---

## Evaluation

Run held-out test evaluation using:

```bash
python scripts/evaluate.py
```

The evaluation script loads the selected `best.pt` model and evaluates it using:

```text
split="test"
```

This ensures that final baseline performance is measured using the held-out test set instead of the validation set.

---

## Inference Module

The inference layer is implemented in:

```text
src/inference.py
```

It loads the YOLO model and converts Ultralytics prediction objects into structured Python data.

The model path and inference device can be configured using environment variables:

```text
PCB_MODEL_PATH
PCB_DEVICE
```

The local development environment defaults to:

```text
PCB_DEVICE=cpu
```

The Jetson deployment uses:

```text
PCB_DEVICE=0
```

to explicitly select the NVIDIA GPU.

Example detection:

```json
{
  "class_id": 0,
  "class_name": "missing_hole",
  "confidence": 0.8161,
  "bbox": [
    188.18,
    266.28,
    222.50,
    303.17
  ]
}
```

The inference layer is intentionally separate from application decision logic.

---

## Decision Engine

Inspection decision logic is implemented in:

```text
src/decision_engine.py    per-frame decision
src/quality.py            frame-quality check
src/stream_decider.py     decision across consecutive frames
```

### Statuses

| Status | Meaning |
| --- | --- |
| `FAIL` | a reliable defect was detected |
| `UNCERTAIN` | the evidence is not sufficient either way; the reason says why |
| `PASS` | no detection on usable input; **disabled by default** |
| `ERROR` | camera or inference failure; never a verdict about the board (produced by `StreamDecider.update_error()`) |

### Per-Frame Decision

Thresholds used by the backend:

```text
Detector confidence floor: 0.10
FAIL threshold:            0.45
UNCERTAIN threshold:       0.10
```

Rules, applied in order:

```text
Any detection with confidence >= 0.45
→ FAIL

Otherwise, any detection with confidence >= 0.10
→ UNCERTAIN

Otherwise, frame not usable (too dark, too bright or blurred)
→ UNCERTAIN

Otherwise, PASS enabled
→ PASS

Otherwise
→ UNCERTAIN
```

### Frame-Quality Check

`src/quality.py` measures mean grayscale brightness and sharpness (variance of the Laplacian). A frame is unusable if it is empty, its brightness is below 35 or above 200, or its sharpness is below 15. A missing detection on such a frame is never treated as evidence of a clean board. A reliable detection still produces `FAIL`.

### Stream Decision

`StreamDecider` combines consecutive frames so that a single false detection, for example from glare or noise, does not decide the result:

- a defect is **confirmed** only if it is seen in at least 3 of the last 5 frames, with the same class and IoU >= 0.3
- `FAIL` requires a confirmed defect at or above the FAIL threshold
- `PASS` requires PASS to be enabled and 5 consecutive clean, usable frames
- an unusable frame counts as no evidence and resets the clean-frame count
- `reset()` is called when a new board is placed in front of the camera

`StreamDecider` is pure Python and is covered by tests. The API uses it for [Live Inspection](#live-inspection), passing in the calibrated thresholds; its constructor defaults remain 0.60 (FAIL) and 0.40 (UNCERTAIN).

### PASS Is Disabled by Default

PASS was validated only on defect-free **crops** of known boards, not on whole defect-free boards. It can be enabled with `PCB_ALLOW_PASS=1`. Without it, a frame with no detection is `UNCERTAIN`.

---

## Unified Backend

The end-to-end inspection pipeline is implemented in:

```text
src/backend.py
```

The backend combines:

```text
Image
   ↓
PCBDefectDetector
   ↓
Structured detections
   ↓
Frame-Quality Check
   ↓
Decision Engine
   ↓
Structured inspection result
```

Example backend result:

```json
{
  "image": "pcb_image.jpg",
  "image_width": 600,
  "image_height": 600,
  "status": "FAIL",
  "reason": "Reliable defect detection(s): missing_hole",
  "defect_count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "missing_hole",
      "confidence": 0.8161,
      "bbox": [
        188.18,
        266.28,
        222.50,
        303.17
      ]
    }
  ],
  "quality": {
    "ok": true,
    "reason": "",
    "brightness": 85.06,
    "sharpness": 627.65
  },
  "thresholds": {
    "confidence_floor": 0.1,
    "fail": 0.45,
    "uncertain": 0.1,
    "pass_enabled": false
  },
  "inference_pipeline_ms": 50.39
}
```

---

## Backend API

The backend is exposed through FastAPI.

Start the API locally from the repository root:

```bash
python -m uvicorn src.api:app --reload
```

Then open `http://127.0.0.1:8000` for the operator dashboard, or `/docs` for the interactive API documentation.

Available endpoints:

```text
GET  /                  operator dashboard
GET  /health            API liveness
GET  /runtime           device, engine, precision and input size in use
GET  /camera/status     camera state
GET  /camera/stream     live MJPEG preview
GET  /camera/snapshot   single JPEG from the camera
POST /inspect           inspect an uploaded or captured image
POST /stream/start      start a new live session (new board)
POST /stream/step       inspect the camera's latest frame
GET  /stream/summary    running summary of the live session
```

### Health Endpoint

Request:

```text
GET /health
```

Example response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### Inspection Endpoint

The inspection endpoint accepts an uploaded PCB image:

```text
POST /inspect
```

Supported image formats:

- JPG
- JPEG
- PNG
- BMP

The endpoint returns structured JSON containing:

- original image filename
- image dimensions
- inspection status
- explanation
- number of detected defects
- detected defect classes
- confidence scores
- bounding boxes
- frame-quality result (`quality`)
- decision thresholds in use (`thresholds`)
- backend pipeline latency

Example (the `quality`, `thresholds` and latency fields are omitted here; see [Unified Backend](#unified-backend)):

```json
{
  "image": "pcb_example.jpg",
  "image_width": 600,
  "image_height": 600,
  "status": "FAIL",
  "reason": "Reliable defect detection(s): missing_hole, missing_hole",
  "defect_count": 2,
  "detections": [
    {
      "class_id": 0,
      "class_name": "missing_hole",
      "confidence": 0.8029,
      "bbox": [
        364.47,
        16.64,
        398.23,
        50.59
      ]
    },
    {
      "class_id": 0,
      "class_name": "missing_hole",
      "confidence": 0.7883,
      "bbox": [
        435.38,
        306.82,
        473.42,
        340.37
      ]
    }
  ]
}
```

### Runtime Endpoint

```text
GET /runtime
```

Reports what the backend is actually running on, so the dashboard never has to hard-code device or engine labels.

Example response from the Jetson Orin Nano deployment:

```json
{
  "device": "Jetson Orin Nano",
  "device_detail": "NVIDIA Jetson Orin Nano Developer Kit",
  "accelerator": "GPU (CUDA)",
  "engine": "TensorRT",
  "precision": "FP16",
  "input_size": [416, 416],
  "model": "YOLOv8n",
  "model_file": "best.engine"
}
```

How each value is determined:

| Field | Source |
| --- | --- |
| `engine` | model file extension (`.engine` is TensorRT, `.pt` is PyTorch) |
| `precision`, `input_size` | metadata header that Ultralytics stores inside the TensorRT engine file |
| `device` | `PCB_BOARD` if set, otherwise the CUDA device name for a GPU or the CPU architecture |
| `model` | `PCB_MODEL_LABEL` (default `YOLOv8n`): a configured label, because the model file does not store it |

Values that cannot be determined are returned as `null` rather than guessed. For example, a PyTorch `.pt` model reports no precision or input size.

### Camera Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /camera/status` | whether the camera is running and ready, its resolution, and the last error |
| `GET /camera/stream` | live MJPEG preview (about 10 frames per second) |
| `GET /camera/snapshot` | one JPEG of the current frame, returned once camera warm-up has finished |

The camera is opened on first use, so the API starts normally on machines without a camera. If the camera cannot be opened, the camera endpoints return `503` with a readable message while the rest of the API keeps working.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PCB_MODEL_PATH` | `runs/detect/training_runs/yolov8n_pcb_baseline/weights/best.pt` | model weights or TensorRT engine (the Jetson image sets `/models/best.engine`) |
| `PCB_DEVICE` | `cpu` | inference device: `cpu`, or a CUDA index such as `0` (the Jetson image sets `0`) |
| `PCB_CAMERA_INDEX` | `0` | V4L2 camera index (`/dev/video0`) |
| `PCB_BOARD` | unset | board name reported by `/runtime`; pass it from the host at `docker run` |
| `PCB_MODEL_LABEL` | `YOLOv8n` | model label reported by `/runtime` |
| `PCB_CONF_FLOOR` | `0.10` | detector confidence floor; must not be above the UNCERTAIN threshold |
| `PCB_FAIL_THRESHOLD` | `0.45` | confidence at or above which a detection produces `FAIL` |
| `PCB_UNCERTAIN_THRESHOLD` | `0.10` | confidence at or above which a detection produces `UNCERTAIN` |
| `PCB_ALLOW_PASS` | `0` | set to `1` to enable `PASS` |

### Interactive API Documentation

When the FastAPI server is running locally, Swagger documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Invalid File Handling

Unsupported files are rejected with:

```text
HTTP 400 Bad Request
```

Example response:

```json
{
  "detail": "Unsupported file type. Please upload JPG, JPEG, PNG, or BMP."
}
```

---

## Live Inspection

Live inspection runs the detector continuously on the camera attached to the machine running the backend, and decides across several frames instead of one.

### Stream Endpoints

| Endpoint | Description |
| --- | --- |
| `POST /stream/start` | starts a new session (a new board): resets the frame window and the counters, and returns the empty summary |
| `POST /stream/step` | the server grabs the camera's latest frame, runs detection and the frame-quality check, applies the stream decision and returns it; no image is uploaded |
| `GET /stream/summary` | the running summary of the current session |

A camera or inference failure is returned as status `ERROR` with HTTP 200, so the live view keeps running. There is **one global session**, intended for one camera and one operator.

Shape of a `/stream/step` response for a defect seen on three consecutive frames. Measured values are shown as placeholders:

```jsonc
{
  "status": "FAIL",
  "reason": "Confirmed defect(s) in 3 of the last 5 frames: mouse_bite",
  "confirmed_defects": [
    { "class_id": 1, "class_name": "mouse_bite", "confidence": <number>, "bbox": [<x1>, <y1>, <x2>, <y2>] }
  ],
  "unconfirmed_defects": [],
  "clean_frames": 0,
  "frames_in_window": 3,
  "frame_count": 3,
  "detections": [
    { "class_id": 1, "class_name": "mouse_bite", "confidence": <number>, "bbox": [<x1>, <y1>, <x2>, <y2>] }
  ],
  "image_width": <number>,
  "image_height": <number>,
  "quality": { "ok": true, "reason": "", "brightness": <number>, "sharpness": <number> },
  "latency_ms": <number>,
  "thresholds": { "confidence_floor": 0.1, "fail": 0.45, "uncertain": 0.1, "pass_enabled": false },
  "summary": {
    "frames": 3,
    "elapsed_s": <number>,
    "fps": <number>,
    "avg_latency_ms": <number>,
    "max_latency_ms": <number>,
    "status_counts": { "FAIL": 1, "UNCERTAIN": 2, "PASS": 0, "ERROR": 0 },
    "confirmed_defect_frames": { "mouse_bite": 1 },
    "unusable_frames": 0,
    "history": ["UNCERTAIN", "UNCERTAIN", "FAIL"],
    "last_status": "FAIL",
    "pass_enabled": false
  }
}
```

On an `ERROR` step, `detections` is empty and `image_width`, `image_height`, `quality` and `latency_ms` are `null`.

### Stream Decision

The session (`src/stream_session.py`) wraps `StreamDecider` with the same thresholds as the single-image path (detector floor 0.10, FAIL 0.45, UNCERTAIN 0.10) and the same `PCB_ALLOW_PASS` flag, and keeps the running counters.

- a defect is **confirmed** only if it is seen in at least 3 of the last 5 frames, at IoU >= 0.3 and with the same class
- `FAIL` requires a confirmed defect whose confidence is at or above the FAIL threshold
- an unusable frame gives no evidence either way: it cannot confirm a defect or count as clean
- `PASS` stays disabled unless `PCB_ALLOW_PASS=1`

### Dashboard Live Mode

- a **Start / Stop Live Inspection** button in the Live Camera tab; the page polls `/stream/step` about every 100 ms
- an overlay on the live feed:
  - red box: confirmed and above the FAIL threshold
  - solid amber box: confirmed but low confidence
  - dashed amber box with "?": seen in this frame, not yet confirmed
- a verdict strip of the last 40 frames
- a session summary: frames, speed, average latency, elapsed time, counts of `FAIL` / `UNCERTAIN` / `PASS` / `ERROR`, frames with a confirmed defect per class, and frames rejected as unusable. The **Session Summary** card is shown only in the Live Camera view and is hidden in Upload mode
- a **New board** button that starts a new session
- the detection list marks unconfirmed detections and shows only the 5 strongest, with a "+ N more" line
- the camera workspace stays pinned while the result column scrolls

<p align="center">
  <img src="git_assets/live_inspection_demo.gif" alt="Live inspection on the Jetson: a PCB in front of the camera, then the camera is moved" width="80%">
</p>

<p align="center">
  <em>Live inspection on the Jetson (informal screen recording, not a benchmark): a real PCB in front of the camera, then the camera is moved and the frames become unusable.</em>
</p>

### Jetson Measurements

Measured in two screen recordings on the Jetson (`jetson-v5`, TensorRT FP16, Logitech C270 at 1280 × 720):

| Measurement | Result |
| --- | --- |
| Frame rate | about 10 frames per second (the loop is paced at 100 ms) |
| Average step latency, recording 1 | 34.3 ms over 172 frames |
| Average step latency, recording 2 | 38.7 ms |

The latency is measured by the server, starting at the frame grab and covering detection and the frame-quality check. **This is not a formal benchmark.**

### Live Inspection Observations (Informal)

These observations come from the same screen recordings. They are **not a validation**: the scenes were not labelled with ground truth.

1. **Camera looking at a room, not a PCB** (a closet with doors and clothes): 244 of 246 frames returned `FAIL`, with confirmed `missing_hole`, `open_circuit` and `mouse_bite` detections at about 50–65% confidence. The model has only ever seen PCB crops, and nothing checks that a board is in view. A static scene gives the same false detection on every frame, so the 3-of-5 confirmation cannot remove it.
2. **A real green PCB in front of the camera**, about 180 frames: no `FAIL` frames. Every frame was `UNCERTAIN` (`PASS` is disabled), and 2 frames had a confirmed low-confidence `open_circuit`. The true condition of this board was not recorded, so this does not show that it is defect-free.
3. **Moving or covering the camera** (motion blur, dark frames): single frames showed many `open_circuit` detections at up to 100% confidence. They stayed unconfirmed and the session stayed `UNCERTAIN`, where a single-frame decision would have returned `FAIL` on those frames. The quality check rejected 17 to 18 frames as unusable in that session.

<p align="center">
  <img src="git_assets/live_inspection_session.png" alt="Live inspection session summary on a real PCB" width="80%">
</p>

<p align="center">
  <em>Session summary after about 5 s on a real PCB. The board's true condition was not recorded, so this does not show correctness. PASS is disabled by default, so frames without a confirmed defect show UNCERTAIN.</em>
</p>

<p align="center">
  <img src="git_assets/live_inspection_unconfirmed.png" alt="Motion-blurred frame with unconfirmed detections" width="80%">
</p>

<p align="center">
  <em>Motion-blurred frame. The detector fires on many boxes (dashed, marked '?'), but none are confirmed by the 3-of-5 rule and the frame is flagged unusable.</em>
</p>

Conclusions:

- there is **no board-presence check**, so a non-PCB scene can produce a false `FAIL`
- temporal confirmation filtered flicker and motion artefacts, but it does not remove persistent static false positives
- `PASS` stays disabled by default

---

## Operator Dashboard

The operator dashboard (`frontend/`) is a static HTML, CSS and JavaScript application served by the same FastAPI process at `/`. It needs no separate web server and no build step.

### Input Modes

| Mode | Workflow |
| --- | --- |
| Upload Image | Select or drag and drop a JPG, JPEG, PNG or BMP image, preview it, then run **Inspect PCB**. |
| Live Camera | Watch a live preview from the camera attached to the machine running the backend. **Capture Frame** freezes the current frame, **Inspect PCB** inspects it, and **Resume Live** returns to the preview. **Start Live Inspection** inspects frames continuously (see [Live Inspection](#live-inspection)). |

### Result Panel

- a status badge with its own style for `FAIL`, `UNCERTAIN` and `PASS` (`PASS` is only returned when it is enabled)
- for these statuses: the defect count, the class and confidence of each detection (or "No qualifying detections"), and the backend's reason text under **Decision**. An `UNCERTAIN` reason, including an unusable-frame reason, is shown exactly as returned
- bounding boxes drawn over the image, positioned from the image's actual rendered size and redrawn when the window is resized
- pipeline latency of the inspection request
- a neutral `ERROR` badge when an inspection request or a frame capture fails, so an error is never shown as a defect verdict. The error message appears under **Decision** (the server's `detail` text where there is one), the defect count and latency show "—", and the detection list is cleared
- if the live preview itself fails, the camera view shows "Camera unavailable" with a message instead of the `ERROR` badge
- the `quality` and `thresholds` response fields are not displayed separately
- previous results are cleared whenever a new image is loaded or the input mode changes

The **Runtime** panel, header status chips and footer show the device, inference engine, precision, model and input size reported by `GET /runtime`. Values the backend cannot determine are shown as "—".

### Camera Design

- The backend owns the camera (V4L2, MJPEG, 1280 × 720 by default). A background thread always keeps the latest frame available.
- The first 15 frames after the camera opens are discarded, because auto-exposure has not settled and early frames are underexposed.
- Capture Frame downloads one JPEG snapshot and sends that same file through the normal `/inspect` path, so the frame that is inspected is exactly the frame the operator saw.

### Current Limitations

- Live inspection supports one session at a time (one camera, one operator).
- Live results are fetched by polling `/stream/step`, not over WebSockets.
- There is no board-presence check, so a scene without a PCB can produce a false `FAIL`.
- `PASS` is disabled by default.
- The camera backend uses V4L2, so camera features target the Jetson (Linux). On other platforms the API and image upload work normally, and the Live Camera tab reports that the camera is unavailable.
- The model was trained on a public dataset of controlled PCB images. Its performance on frames from the USB camera has not been evaluated yet.
- Dashboard behaviour has been verified manually. There are no automated frontend tests in the repository yet.

---

## Backend Tests

The tests can be run from the repository root (requires `pytest`):

```bash
python -m pytest tests -q
```

There are currently 49 tests:

| File | Tests | Covers |
| --- | ---: | --- |
| `tests/test_decision_engine.py` | 9 | `FAIL` and `UNCERTAIN` rules, threshold boundaries, `PASS` off by default, no `PASS` on an unusable frame |
| `tests/test_quality.py` | 7 | good, dark, bright, washed-out, blurred, grayscale and empty frames |
| `tests/test_stream_decider.py` | 17 | IoU, k-of-N confirmation, clean-frame counting for `PASS`, unusable frames, reset, `ERROR` handling |
| `tests/test_stream_session.py` | 7 | session counters, per-class confirmed-defect tally, unusable and error frames, reset, history cap, `PASS` flag |
| `tests/test_stream_api.py` | 9 | `/stream` endpoints, confirmation on the third frame, new-board reset, camera failures as `ERROR`, a check that `/inspect` still works, and a check that the reported pipeline time includes image decoding. The model and the camera are stubbed |

The browser behavior of live inspection was checked with ad-hoc headless-browser scripts that are not in the repository. There are no automated frontend tests in the repository yet.

---

## NVIDIA Jetson Deployment

The backend was deployed and tested on an **NVIDIA Jetson Orin Nano Developer Kit**.

### Platform

| Component | Configuration |
| --- | --- |
| Device | NVIDIA Jetson Orin Nano Developer Kit |
| Architecture | ARM64 / aarch64 |
| JetPack | 6.2.3 |
| L4T | 36.5.2 |
| Host CUDA | 12.6 |
| Docker | NVIDIA Container Runtime enabled |
| Container base | `nvcr.io/nvidia/pytorch:25.06-py3-igpu` |
| Container PyTorch | `2.8.0a0+5228986c39.nv25.06` |
| TensorRT | 10.11.0.33 |
| Ultralytics | 8.4.184 |

CUDA GPU access was verified from inside the NVIDIA container.

---

## Jetson Docker Image

Four image versions exist:

| Image | Contents |
| --- | --- |
| `pcb-edge-inspection:jetson-v2` | backend only. The benchmarks and validation in this README were measured on this image. |
| `pcb-edge-inspection:jetson-v3` | the `jetson-v2` backend plus the operator dashboard and camera support, with the inference code path unchanged from `jetson-v2`. |
| `pcb-edge-inspection:jetson-v4` | `jetson-v3` plus decision engine v2, the frame-quality check and the calibrated thresholds. Built from commit `541d385`. |
| `pcb-edge-inspection:jetson-v5` | latest image: `jetson-v4` plus live stream inspection and the dashboard live mode. |

`src/` is baked into the image. The `jetson-v3` image was built before the decision engine v2 and frame-quality check changes and does not contain them; `jetson-v4` does. It was built from a fresh clone of the repository at commit `541d385`; only the `COPY` layers were rebuilt, and the `pip` layers were cached from `jetson-v3`.

The image is built from the current source using:

```bash
docker build \
  -f Dockerfile.jetson \
  -t pcb-edge-inspection:jetson-v5 \
  .
```

`Dockerfile.jetson` defaults to:

```text
PCB_MODEL_PATH=/models/best.engine
PCB_DEVICE=0
```

The TensorRT engine is mounted into the container at runtime.

Example deployment:

```bash
docker run -d --rm \
  --runtime nvidia \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --device /dev/video0 \
  -p 8000:8000 \
  -e PCB_BOARD="$(tr -d '\0' < /proc/device-tree/model)" \
  -v /path/to/best.engine:/models/best.engine:ro \
  --name pcb-edge-api \
  pcb-edge-inspection:jetson-v5
```

- `--device /dev/video0` gives the container access to the USB camera. Omit it if no camera is attached; image upload still works and the Live Camera tab reports the camera as unavailable.
- `PCB_BOARD` passes the board name from the host, because `/proc/device-tree` is not visible inside the container.

The dashboard is then available on:

```text
http://<jetson-ip>:8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

Runtime check:

```bash
curl http://127.0.0.1:8000/runtime
```

For faster iteration during development, the source and dashboard can be mounted over the copies baked into the image (`-v $PWD/src:/app/src:ro -v $PWD/frontend:/app/frontend:ro`). Run without these mounts for the final deployment.

---

## TensorRT Optimization

The trained YOLOv8n PyTorch model was exported to an **FP16 TensorRT engine** directly on the Jetson Orin Nano.

Export configuration:

| Parameter | Value |
| --- | --- |
| Source model | `best.pt` |
| Export format | TensorRT engine |
| Precision | FP16 |
| Image size | 416 × 416 |
| Batch size | 1 |
| Target device | Jetson Orin Nano GPU |

The generated engine:

```text
best.engine
```

was approximately 8.7 MB.

The TensorRT build was performed on the target Jetson hardware so that the engine was generated for the deployment environment.

---

## PyTorch vs TensorRT Prediction Validation

TensorRT FP16 predictions were compared against the original PyTorch model using representative held-out images from all three defect classes.

### Confidence Comparison

| Defect | PyTorch | TensorRT FP16 | Difference |
| --- | ---: | ---: | ---: |
| `missing_hole` #1 | 0.8029 | 0.8032 | +0.0003 |
| `missing_hole` #2 | 0.7883 | 0.7879 | -0.0004 |
| `mouse_bite` | 0.7124 | 0.7138 | +0.0014 |
| `open_circuit` | 0.8088 | 0.8081 | -0.0007 |

All tested images retained the same predicted defect class.

Bounding boxes were also nearly identical between PyTorch and TensorRT.

These representative checks indicate that FP16 conversion preserved prediction behavior while significantly improving inference performance.

A full held-out TensorRT evaluation remains a useful future extension if exact metric-level equivalence across the complete test set is required.

---

## Jetson Performance Benchmark

### Raw YOLO Inference

For the same representative PCB image:

| Backend | Raw inference latency |
| --- | ---: |
| PyTorch GPU | ~20.60 ms |
| TensorRT FP16 | ~6.65 ms |

TensorRT produced approximately:

```text
3.1× faster raw model inference
~68% lower raw inference latency
```

### End-to-End FastAPI Pipeline

Ten warm API requests were measured using the same image and Jetson device.

#### PyTorch GPU Backend

Warm request latencies:

```text
50.45 ms
39.63 ms
38.63 ms
39.90 ms
40.22 ms
42.68 ms
42.69 ms
35.08 ms
36.22 ms
36.45 ms
```

Average:

```text
40.20 ms
```

#### TensorRT FP16 Backend

Warm request latencies:

```text
26.97 ms
23.02 ms
21.91 ms
23.59 ms
23.45 ms
22.22 ms
23.51 ms
22.29 ms
27.17 ms
22.81 ms
```

Summary:

| Measurement | TensorRT FP16 |
| --- | ---: |
| Average | 23.69 ms |
| Median | 23.24 ms |
| Fastest | 21.91 ms |
| Slowest | 27.17 ms |

### End-to-End Improvement

| Backend | Average warm API latency |
| --- | ---: |
| Jetson PyTorch GPU | 40.20 ms |
| Jetson TensorRT FP16 | 23.69 ms |

### Performance Visualization

<p align="center">
  <img src="git_assets/latency_comparison.png" alt="PyTorch vs TensorRT latency comparison on NVIDIA Jetson Orin Nano" width="85%">
</p>

<p align="center">
  <em>TensorRT FP16 reduced raw inference latency by approximately 68% and warm end-to-end API latency by approximately 41%.</em>
</p>

TensorRT therefore achieved approximately:

```text
1.70× faster end-to-end backend execution
~41% reduction in warm API latency
```

The first request after starting a fresh container incurs a substantially larger cold-start cost.

Observed cold requests were approximately:

```text
PyTorch API:   ~3.45 s
TensorRT API:  ~2.82 s
```

Warm-request latency is therefore the more representative measurement for a continuously running inspection service.

---

## Deployment Validation

The `jetson-v2` backend deployment was validated end-to-end using the TensorRT FP16 engine.

Example held-out `open_circuit` response:

```json
{
  "image": "l_light_01_open_circuit_14_2_600_jpg.rf.bc80119d8c20aba52ac90da53dd40e0d.jpg",
  "image_width": 600,
  "image_height": 600,
  "status": "FAIL",
  "reason": "Reliable defect detection(s): open_circuit",
  "defect_count": 1,
  "detections": [
    {
      "class_id": 2,
      "class_name": "open_circuit",
      "confidence": 0.8081,
      "bbox": [
        470.76,
        123.37,
        485.29,
        140.52
      ]
    }
  ],
  "inference_pipeline_ms": 2826.61
}
```

The latency shown above corresponds to the first cold request after container startup. Warm TensorRT requests operate around the benchmarked 23.69 ms average.

Representative held-out examples of all three classes were successfully processed through the optimized deployment:

- `missing_hole`
- `mouse_bite`
- `open_circuit`

### Dashboard and Camera Validation (`jetson-v3`)

The `jetson-v3` image was run **without** mounting any source code, with only the TensorRT engine mounted, and checked on the Jetson Orin Nano:

- `/runtime` reported TensorRT, FP16, a 416 × 416 input and the board name, with precision and input size read from the engine's own metadata header
- the Logitech C270 was reachable inside the container through `--device /dev/video0`, and the dashboard's live preview and frame capture worked from the `jetson-v3` container
- in a separate OpenCV test inside a Docker container (1280 × 720, MJPEG), the camera delivered about 15 frames per second in a single measurement, which depends on lighting
- in a standalone capture test, the first frame was underexposed (a 19 KB JPEG, against 93 KB after 30 frames), which is why the backend discards warm-up frames
- image upload, live preview, Capture Frame and inspection of the captured frame were exercised manually in the browser
- a captured frame that contained no PCB returned `UNCERTAIN` with no detections

These checks cover function, not performance. The latency benchmarks above were measured on `jetson-v2`; `jetson-v3` has not been re-benchmarked.

### `jetson-v4` Smoke Test

Tested on the Jetson on 2026-12-03/04, using the run command shown in [Jetson Docker Image](#jetson-docker-image): the TensorRT engine mounted from the host, `--device /dev/video0`, and the `jetson-v4` image tag. `/health` returned `{"status":"ok","model_loaded":true}`.

One validation image (`l_light_01_mouse_bite_07_3_600...`) was sent to `/inspect` three times:

| Field | Result |
| --- | --- |
| Status | `FAIL` |
| Reason | "Reliable defect detection(s): mouse_bite" |
| Confidence | 0.7138 |
| Frame quality | ok (brightness 85.12, sharpness 627.63) |
| Reported thresholds | confidence floor 0.1, FAIL 0.45, UNCERTAIN 0.1, `pass_enabled` false |

| Request | `inference_pipeline_ms` |
| --- | ---: |
| 1 (first request, engine load) | 3506.63 |
| 2 | 30.82 |
| 3 | 29.84 |

This is a smoke test of 3 requests on one image, **not a benchmark**. A proper re-benchmark is still to do.

The two warm requests are roughly 6–7 ms slower than the 23.69 ms average warm end-to-end latency measured earlier with TensorRT FP16 on `jetson-v2`. The cause of this difference has **not yet been isolated**. Plausible causes are:

- the backend now decodes each image a second time for the frame-quality check
- the lower detector confidence floor (0.10 instead of 0.25) sends more candidate boxes to non-maximum suppression (NMS)

Passing the decoded frame to the detector instead of the file path is a possible optimization. It has not been implemented.

### `jetson-v5` Smoke Test

The same `mouse_bite` validation image was sent through the upload path (`/inspect`) on `jetson-v5`. This path now decodes the image once and passes the array to the model. The `inference_pipeline_ms` timer starts before the image is decoded, so the reported time includes that decode.

| Field | Result |
| --- | --- |
| Status | `FAIL` |
| Confidence | 0.7138 |
| `inference_pipeline_ms`, first request (engine load) | 2824.67 |
| `inference_pipeline_ms`, five warm requests | 28.69, 26.55, 25.83, 28.34, 24.97 |
| Warm mean (range) | 26.9 ms (25.0 to 28.7) |

Comparison with the earlier images. All of these are to be read as smoke-test figures, **not benchmarks**:

| Image | Warm `inference_pipeline_ms` | Image decodes | Frame-quality check | Detector floor |
| --- | --- | ---: | --- | ---: |
| `jetson-v2` | 23.69 (average) | 1 | no | 0.25 |
| `jetson-v4` | 29.84 and 30.82 | 2 | yes | 0.10 |
| `jetson-v5` | 26.9 (mean of 5) | 1 | yes | 0.10 |

The drop of about 3 ms from `jetson-v4` is consistent with removing the second decode. The remaining difference of about 3 ms over `jetson-v2` is probably due to the quality check and the lower detector floor, but **this has not been isolated**. A proper repeated benchmark is still to do.

### Camera Frame Check

30 saved Logitech C270 frames (`cam_000` to `cam_029`), taken during earlier camera tests, were sent to `/inspect` on `jetson-v4`. The scene content of these frames was not recorded.

| Frames | Count | Brightness | Sharpness | Frame quality | Result |
| --- | ---: | ---: | ---: | --- | --- |
| 000–007 | 8 | 16 | 0 | too dark (camera auto-exposure warm-up) | all `UNCERTAIN`: "Frame not usable: image too dark" |
| 008–029 | 22 | 82–121 | 35–66 | ok | no `FAIL`; 12 `UNCERTAIN` with low-confidence detections, 10 `UNCERTAIN` with no detection because `PASS` is disabled |

The validation image in the smoke test above has a sharpness of about 630, against 35–66 for these camera frames. The sharpness cutoff of 15 is therefore untested on real frames, and the difference in scale is not yet understood.

This is an informal smoke test, **not a validation**. Because the scene was not recorded, the detections on these frames cannot be judged as true or false alarms.

---

## Backend Progress

- [x] GitHub repository created
- [x] project structure created
- [x] isolated Python environment created
- [x] dataset downloaded and inspected
- [x] dataset class distribution inspected
- [x] augmentation structure identified
- [x] reproducible validation/test split created
- [x] dataset configuration verified
- [x] YOLO inference smoke test completed
- [x] one-epoch training dry run completed
- [x] full YOLOv8n training completed
- [x] held-out baseline evaluation completed
- [x] production inference module
- [x] configurable inference device
- [x] decision engine
- [x] structured backend response
- [x] FastAPI backend interface
- [x] invalid upload handling
- [x] basic decision-engine tests
- [x] local backend latency benchmark
- [x] NVIDIA Jetson environment verified
- [x] Docker deployment created
- [x] YOLO model deployed on Jetson GPU
- [x] TensorRT FP16 model export
- [x] PyTorch vs TensorRT comparison
- [x] Jetson API latency benchmark
- [x] three-class TensorRT prediction validation
- [x] final TensorRT FastAPI deployment
- [x] operator dashboard (upload, drag and drop, result panel)
- [x] frontend integration with bounding-box overlay
- [x] runtime reporting from the deployed engine (`/runtime`)
- [x] USB camera capture verified on the Jetson (Logitech C270)
- [x] camera preview and capture-and-inspect
- [x] Jetson image carrying the application and dashboard (`jetson-v3`)
- [x] continuous live camera inspection
- [ ] real-camera robustness evaluation
- [ ] automated API and frontend tests
- [ ] defect-free PCB validation

### Phase 2

- [x] leakage audit of the original dataset split
- [x] unseen-board evaluation with whole boards held out
- [x] threshold calibration on the validation split
- [x] decision engine v2 (frame-quality check, optional `PASS`, stream decider)
- [x] calibrated thresholds and quality check wired into the backend
- [x] Jetson image rebuilt with the Phase 2 backend (`jetson-v4`)
- [x] `jetson-v4` smoke test on the Jetson

### Live Inspection

- [x] `/stream/start`, `/stream/step` and `/stream/summary` endpoints
- [x] stream decision with the calibrated thresholds
- [x] dashboard live mode with overlay, verdict strip and session summary
- [x] stream session and stream API tests
- [x] `jetson-v5` smoke test and informal live recordings
- [ ] board-presence check

---

## Current Status

The complete backend and edge-deployment pipeline is operational:

```text
PCB Image or Live Camera Frame
    ↓
FastAPI
    ↓
YOLOv8n TensorRT FP16
    ↓
NVIDIA Jetson Orin Nano GPU
    ↓
Structured Defect Detection
    ↓
Frame-Quality Check + Decision Engine (stream decision in live mode)
    ↓
FAIL / UNCERTAIN (PASS optional, off by default)
    ↓
JSON Response
```

The project currently provides:

- fine-tuned PCB defect detection
- three supported defect classes
- held-out model evaluation
- structured bounding-box and confidence output
- conservative quality-inspection decision logic
- FastAPI image-upload service
- upload validation
- latency measurement
- interactive Swagger API documentation
- Docker-based Jetson deployment
- explicit NVIDIA GPU selection
- TensorRT FP16 acceleration
- PyTorch vs TensorRT performance comparison
- representative TensorRT validation across all three classes
- browser-based operator dashboard with bounding-box overlay
- USB camera preview and capture-and-inspect on the Jetson
- live stream inspection with multi-frame defect confirmation and a session summary
- runtime information detected from the deployed engine instead of hard-coded
- Docker image that carries the application code and dashboard
- leakage audit of the original dataset split
- unseen-board evaluation with whole boards held out
- decision thresholds calibrated on the validation split

The Jetson deployment reduced average warm end-to-end backend latency from approximately **40.20 ms with PyTorch GPU inference to 23.69 ms with TensorRT FP16**, while preserving nearly identical predictions on the representative held-out samples tested.

---

## Remaining Work

The primary remaining development tasks are:

1. Collect a real-camera validation set on labelled boards, and use it to evaluate the model across lighting, distance, angle, blur and exposure and to check the decision thresholds.
2. Add a board-presence check, so that a scene without a PCB cannot produce `FAIL`.
3. Validate `PASS` on whole defect-free boards before enabling it. It has so far been checked only on defect-free crops of known boards.
4. Recalibrate the frame-quality cutoffs on deliberate C270 captures of real boards.
5. Run a proper repeated Jetson benchmark of `jetson-v5`, and isolate the remaining latency difference from `jetson-v2`.
6. Evaluate the TensorRT engine across the complete held-out test set. It has so far been validated on representative samples.
7. Add automated frontend tests, and extend the API and inference tests.
8. Extend performance analysis with additional edge metrics such as sustained throughput, power consumption, and resource utilization.
9. Optionally, add CSV export of the live session log.

---

## Key Result

The project demonstrates an end-to-end edge AI workflow:

```text
Dataset
    ↓
YOLO Fine-Tuning
    ↓
Held-Out Evaluation
    ↓
Inspection Decision Engine
    ↓
FastAPI Backend
    ↓
Docker Deployment
    ↓
NVIDIA Jetson Orin Nano
    ↓
TensorRT FP16 Optimization
    ↓
Low-Latency Edge Inference
    ↓
Operator Dashboard with Camera Capture
```

The final optimized Jetson backend achieved approximately **23.69 ms average warm end-to-end inference pipeline latency**, compared with **40.20 ms using the PyTorch GPU backend**, while maintaining effectively equivalent predictions on representative held-out examples from all three PCB defect classes.