# Helmet and Motorbike Tracking: DINOv3-Distilled YOLO26 and Six Multi-Object Trackers

![Python](https://img.shields.io/badge/python-3.13.16%20(Kaggle)-blue)
![Ultralytics](https://img.shields.io/badge/ultralytics-8.4.226-informational)
![lightly-train](https://img.shields.io/badge/lightly--train-0.18.0-informational)
![License](https://img.shields.io/badge/code%20license-MIT-green)

A three-notebook computer vision pipeline built for **CSE445 (Computer Vision), East West University, Fall 2026, Group 02**.
It trains a YOLO26s detector on the EdgeVision helmet dataset in three different ways (random start, COCO-pretrained, DINOv3-distilled),
runs the six trackers that ship with Ultralytics on a 30-second traffic clip, and scores them with TrackEval (HOTA, MOTA, IDF1 and friends).

Everything in this repository comes from three executed Kaggle notebooks (Tesla T4). No number below was typed in by hand from memory; the tables are
parsed from the notebook outputs and saved as CSV files in [`results/`](results/).

> A heads-up before you read the results: the DINOv3 distillation did **not** beat the COCO-pretrained baseline on this dataset, and the tracking
> evaluation uses a single short clip with a region-restricted ground truth. Both points are discussed honestly in [Limitations](#17-limitations).

**Kaggle notebooks (executed versions with all outputs):**
[Notebook 1, detection](https://www.kaggle.com/code/afiamahpara/group2-cse445project-notebook1) |
[Notebook 2, trackers](https://www.kaggle.com/code/afiamahpara/group2-cse445project-notebook2) |
[Notebook 3, evaluation](https://www.kaggle.com/code/afiamahpara/group2-cse445project-notebook3)

## Table of contents

1. [Project overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Motivation and problem statement](#3-motivation-and-problem-statement)
4. [Technologies and libraries](#4-technologies-and-libraries)
5. [Models and methodology](#5-models-and-methodology)
6. [Dataset information](#6-dataset-information)
7. [Repository structure](#7-repository-structure)
8. [Experimental setup](#8-experimental-setup)
9. [Implementation workflow](#9-implementation-workflow)
10. [Results and performance comparison](#10-results-and-performance-comparison)
11. [Output visualizations](#11-output-visualizations)
12. [Installation](#12-installation)
13. [How to run the notebooks](#13-how-to-run-the-notebooks)
14. [Kaggle environment setup](#14-kaggle-environment-setup)
15. [GPU requirements](#15-gpu-requirements)
16. [What the three notebooks are (and are not)](#16-what-the-three-notebooks-are-and-are-not)
17. [Limitations](#17-limitations)
18. [Future improvements](#18-future-improvements)
19. [References and acknowledgements](#19-references-and-acknowledgements)

---

## 1. Project overview

The application is helmet-compliance monitoring on motorbike traffic. The detector finds three things in a frame: a motorbike with its rider
(`BikeWithRider`), a rider without a helmet (`NoHelmet`) and a rider with a helmet (`Helmet`). A tracker then links the detections across video
frames so each bike keeps one ID over time.

The three notebooks are **sequential stages of one pipeline**, not three competing approaches:

| Notebook | Stage | What it produces |
|---|---|---|
| [`01_dinov3_yolo26_detection.ipynb`](notebooks/01_dinov3_yolo26_detection.ipynb) | Detection | DINOv3-to-YOLO26s distillation, three fine-tuned detectors (scratch, COCO, DINOv3), test-split metrics, detector selection |
| [`02_six_tracker_comparison.ipynb`](notebooks/02_six_tracker_comparison.ipynb) | Tracking | The six Ultralytics trackers run on one evaluation clip with two detectors, MOT-format outputs, annotated videos, CVAT pre-annotation |
| [`03_trackeval_analysis.ipynb`](notebooks/03_trackeval_analysis.ipynb) | Evaluation | TrackEval metrics, ranking, accuracy-vs-speed plot, failure cases, detector-to-tracker link, one sensitivity study |

The comparisons live **inside** the notebooks: three detector initialisations in notebook 01, six trackers times two detectors in notebooks 02 and 03.

```mermaid
flowchart LR
    A[EdgeVision images and labels] --> B[70/15/15 split, seed 0]
    B --> C[DINOv3 ViT-B/16 teacher to YOLO26s student<br/>train images only, no labels]
    C --> D[Fine-tune: DINOv3]
    B --> E[Fine-tune: scratch]
    B --> F[Fine-tune: COCO]
    D --> G[Test-split evaluation and selection]
    E --> G
    F --> G
    G --> H[Six trackers on the evaluation clip]
    H --> I[TrackEval with CVAT ground truth]
    I --> J[Ranking, failure cases, sensitivity]
```

## 2. Objectives

- Check whether distilling a self-supervised DINOv3 teacher into a YOLO26s student gives a better starting point than random or COCO weights.
- Compare the six Ultralytics trackers (BoT-SORT, ByteTrack, OC-SORT, Deep OC-SORT, FastTracker, TrackTrack) under identical detector settings.
- Measure them with standard MOT metrics and an end-to-end speed number on the same GPU.
- See whether a better detector (higher mAP) actually leads to better tracking.

## 3. Motivation and problem statement

Detection tells you where helmets and riders are in one frame. For compliance monitoring you also need to know that the rider in frame 100 is the same
rider in frame 130, otherwise one violation gets counted many times. Dense motorbike traffic is hard for trackers: bikes overlap, partly hide each other
and cross paths. This project asks which tracker copes best and whether the detector backbone matters.

## 4. Technologies and libraries

| Component | Version reported by the notebooks |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 (CUDA 13.0) |
| Ultralytics (YOLO26, trackers) | 8.4.226 (the assignment requires 8.4.63 or newer) |
| lightly-train (distillation) | 0.18.0 |
| OpenCV | 4.14.0 |
| NumPy | 2.1.3 |
| TrackEval | official `JonathonLuiten/TrackEval` from GitHub (no version pin was recorded) |
| lap | 0.5.14 (installed automatically by Ultralytics) |
| pandas, matplotlib, SciPy, PyYAML, Pillow, tqdm | used in the notebooks; versions were not printed |
| CVAT | used outside the notebooks for the ground truth (MOT 1.1 export); version not recorded |

## 5. Models and methodology

**Detector.** YOLO26s (`yolo26s.yaml` / `yolo26s.pt`). The notebook reports 10.01 M parameters for the untrained YAML build, 9.95 M (22.75 GFLOPs) in its
comparison table and 9,466,341 parameters (20.8 GFLOPs) for the fused model that Ultralytics prints during validation. Same architecture in all three runs.

**DINOv3 distillation.** The frozen teacher is `dinov3/vitb16` (85.7 M parameters, weights downloaded automatically by lightly-train). The YOLO26s backbone is
the student (6.2 M trainable parameters in the distillation module). The method is lightly-train's `distillation`, run on the 1,674 **training images only**,
without labels. The notebook asserts that no validation or test image enters this step.

**Three controlled detectors.** Only the starting weights differ: (A) `yolo26s.yaml` from scratch, (B) `yolo26s.pt` COCO-pretrained, (C) the distilled checkpoint.

**Trackers.** All six are tracking-by-detection and are used with their default Ultralytics YAML files.

| Tracker | Main idea (from the course brief) | `track_high_thresh` in the default YAML |
|---|---|---|
| BoT-SORT | Kalman filter plus camera-motion compensation, ReID off in the default YAML | 0.25 |
| ByteTrack | Second association stage that also uses low-score boxes | 0.25 |
| OC-SORT | Observation-centric re-update to limit Kalman drift during occlusion | 0.25 |
| Deep OC-SORT | OC-SORT plus adaptive appearance cues, ReID off in the default YAML | 0.30 |
| FastTracker | Occlusion-aware ByteTrack variant | 0.25 |
| TrackTrack | Track-focused association | 0.60 |

**Metrics.** Detection: precision, recall, mAP@0.5, mAP@0.5:0.95, per-class AP, parameters, GFLOPs, ms/image. Tracking (official TrackEval,
`MotChallenge2DBox`): HOTA, DetA, AssA, MOTA, IDF1, ID switches, number of predicted vs ground-truth tracks, and end-to-end FPS.

## 6. Dataset information

**Detection data: EdgeVision Dataset** (Mendeley Data; images and YOLO labels, uploaded by the team as a Kaggle dataset named `edgevision12`).
The dataset has no official split, so notebook 01 makes a random 70/15/15 split with seed 0.

| Split | Images | BikeWithRider | NoHelmet | Helmet | Instances |
|---|---:|---:|---:|---:|---:|
| Train | 1,674 | 2,615 | 1,944 | 1,140 | 5,699 |
| Val | 359 | 617 | 445 | 271 | 1,333 |
| Test | 359 | 561 | 421 | 260 | 1,242 |
| **Total** | **2,392** | **3,793** | **2,810** | **1,671** | **8,274** |

The dataset card says 8,275 boxes. The notebook's validation step found 64 boxes slightly outside the image (clipped, kept) and 1 box smaller than one pixel
(dropped), which accounts for the single missing box. All 2,392 images had a label file and no duplicate images were found.

**Tracking data: evaluation clip.** `CSE445_evaluation_clip.mp4`, 1280x720, 25 fps, 748 frames (29.92 s). A hard scene cut happens at frame 424
(first shot 423 frames, second shot 325 frames), so track IDs cannot continue across it. Ground truth was exported from CVAT in MOT 1.1 format.

| Ground-truth fact (from notebooks 02 and 03) | Value |
|---|---|
| Rows in `gt.txt` (all three classes) | 3,090 |
| `BikeWithRider` tracks / boxes over the whole frame | 57 / 2,425 |
| Evaluation region (box centre inside) | x 320-960, y 180-540 |
| `BikeWithRider` tracks / boxes inside the region | 44 / 1,152 |
| Mean / max simultaneous GT bikes in the region | 1.54 / 4 |
| Frames with at least 3 GT bikes in the region | 119 |
| Occlusion runs marked in the CVAT visibility flag | 1 |
| Overlapping GT pairs (overlap of at least 40 percent of the smaller box) | 6 |

Datasets and the clip are **not** stored in this repository. See [Kaggle environment setup](#14-kaggle-environment-setup).

## 7. Repository structure

```
object-tracking-project/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── notebooks/
│   ├── 01_dinov3_yolo26_detection.ipynb
│   ├── 02_six_tracker_comparison.ipynb
│   └── 03_trackeval_analysis.ipynb
├── results/
│   ├── 01_detection/        CSV tables parsed from notebook 01 outputs
│   ├── 02_tracking/         runtime summary of the 12 tracker runs
│   └── 03_evaluation/       TrackEval tables, detector link, sensitivity study
├── assets/
│   ├── figures/             real figures taken from the executed notebooks
│   │   ├── 01_detection/
│   │   ├── 02_tracking/
│   │   └── 03_evaluation/
│   └── videos/              six 480x270 tracker previews (COCO detector)
└── docs/
    ├── reproducibility_notes.md
    ├── notebook_cleaning.md
    ├── licensing_notes.md
    └── publishing_on_github.md
```

There is no `src/` folder because all code lives in the notebooks.

## 8. Experimental setup

**Hardware and software:** Kaggle notebook, Tesla T4 (two visible, device 0 used for everything), software as in section 4.

**Detector training (identical for scratch, COCO and DINOv3):**

| Setting | Value |
|---|---|
| Epochs / image size / batch | 100 / 640 / 16 |
| Optimizer | AdamW, `lr0` 0.001, `lrf` 0.01, weight decay 0.0005, 3 warm-up epochs |
| Seed / deterministic / workers | 0 / False / 2 |
| Early-stopping patience | 100 (effectively off) |
| Mixed precision | on |
| Augmentation | Ultralytics defaults (the notebook does not override them) |

**Distillation:** teacher `dinov3/vitb16`, student `ultralytics/yolo26s.yaml`, 100 epochs, batch 32, 16-bit mixed precision, 224x224 input, random resize
scale 0.35 to 1.0, horizontal flip 0.5, grayscale 0.10, seed 0, one GPU.

**Test-split evaluation:** `conf=0.001`, `iou=0.7`, `imgsz=640`, batch 16. The "predict, bs=1" speed uses the first 200 test images after 10 warm-up images
with `conf=0.25`.

**Tracking:** same for all six trackers and both detectors: `conf=0.25`, `iou=0.7`, `imgsz=640`, `persist=True`, default tracker YAML, device 0.
FPS is end-to-end (video decode, detection, tracking) measured in notebook 02.

**TrackEval protocol (notebook 03):** only the `BikeWithRider` class is scored. Ground truth and predictions are both restricted to boxes whose centre lies
inside the region (320, 180, 960, 540). TrackEval `MotChallenge2DBox` with `DO_PREPROC=True` and a 0.5 IoU matching threshold.

**Time spent (wall clock on the T4):**

| Stage | Seconds |
|---|---:|
| DINOv3 distillation | 2,517.9 |
| Fine-tune scratch / COCO / DINOv3 | 3,502.1 / 3,572.2 / 3,595.9 |
| Twelve tracker runs in notebook 02 | about 628 in total (46 to 63 each) |

## 9. Implementation workflow

**Notebook 01, detection.**
1. Install and check versions, confirm lightly-train supports the `distillation` method, the YOLO26s student and the DINOv3 teacher.
2. Pair images with labels, hash for duplicates, make the seeded 70/15/15 split, validate and clip boxes, write `mydata.yaml`.
3. Distil DINOv3 into YOLO26s on the training images only and check that the exported checkpoint loads in Ultralytics (708 of 708 tensors match a fresh `yolo26s.yaml`).
4. Fine-tune scratch, COCO and DINOv3 with identical settings (the notebook can resume interrupted runs).
5. Evaluate all three on val and test, benchmark speed, plot confusion matrices and curves.
6. Select the detector with the highest **validation** mAP@0.5:0.95 and write a justification.

**Notebook 02, tracking.**
1. Load the selected detector and the other detector from notebook 01 outputs, check that all six tracker YAMLs exist in the installed Ultralytics.
2. Inspect the clip (resolution, frames, scene cut), run a detector-only pass to find crowded and overlapping stretches.
3. Summarise the CVAT ground truth.
4. Run the six trackers with both detectors (12 runs), write MOT-format files plus a class-aware CSV, render annotated videos, validate the MOT files.
5. Build a CVAT pre-annotation zip from a ByteTrack run for the annotation workflow, and save everything for notebook 03.

**Notebook 03, evaluation.**
1. Load outputs of notebooks 01 and 02, check weight hashes match, locate the ground truth.
2. Convert to TrackEval format and compute HOTA, DetA, AssA, MOTA, IDF1, IDSW for all 12 runs, plus a TP/FP/FN diagnostic.
3. Rank by HOTA, plot HOTA against FPS.
4. Find ID-switch and lost-track events and render side-by-side failure cases.
5. Compare COCO and DINOv3 detectors under every tracker.
6. Sensitivity study on the best tracker (`track_buffer`, five values).

## 10. Results and performance comparison

All numbers below are copied from executed cells. The CSV versions are in [`results/`](results/).

### 10.1 Detection, test split (359 images, 1,242 instances), Tesla T4

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Params (M) | GFLOPs | ms/img (val pipeline) | ms/img (predict, bs=1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: scratch (`yolo26s.yaml`) | 0.9212 | 0.8640 | 0.9022 | 0.6527 | 9.95 | 22.75 | 8.59 | 45.70 |
| B: COCO (`yolo26s.pt`) | 0.9217 | 0.8772 | **0.9131** | **0.6803** | 9.95 | 22.75 | 8.13 | 41.50 |
| C: DINOv3-distilled | 0.9189 | 0.8729 | 0.9025 | 0.6541 | 9.95 | 22.75 | 8.04 | 41.35 |

Per-class AP on the test split:

| Class | AP50 scratch | AP50 COCO | AP50 DINOv3 | AP50-95 scratch | AP50-95 COCO | AP50-95 DINOv3 |
|---|---:|---:|---:|---:|---:|---:|
| BikeWithRider | 0.9550 | 0.9497 | 0.9517 | 0.8105 | 0.8210 | 0.8062 |
| Helmet | 0.8723 | 0.8905 | 0.8771 | 0.6022 | 0.6367 | 0.6103 |
| NoHelmet | 0.8794 | 0.8990 | 0.8787 | 0.5454 | 0.5832 | 0.5458 |

Validation split (used for selection): mAP@0.5:0.95 was 0.6536 (scratch), 0.6776 (COCO), 0.6525 (DINOv3).

**What this says.** COCO initialisation is the best of the three on test mAP@0.5:0.95 (+0.0262 over DINOv3) and on every per-class AP@0.5:0.95, so the COCO
detector was selected for tracking. DINOv3 distillation ended up about level with training from scratch (+0.0014 on test mAP@0.5:0.95). The notebook itself
warns that differences of a few tenths of a point are within noise because there is one seed and a 359-image test split. All three have the same architecture,
so parameter count and GFLOPs are identical and the speed differences are measurement noise.

The final distillation losses logged in notebook 01 were: total 1.8189, local 0.4416, global 1.3773.

Possible reasons for the weak distillation result, as listed by the notebook (not tested here): only 1,674 distillation images, 100 distillation epochs at 224 px,
a domain gap between the teacher's web-image pre-training and traffic scenes, and COCO already containing person and motorcycle classes.

### 10.2 Tracking, COCO detector (main comparison), conf 0.25, IoU 0.7

Region-restricted `BikeWithRider` evaluation, 44 GT tracks, TrackEval, Tesla T4. The best-HOTA tracker (TrackTrack) is in bold; it is not the best on every column (ByteTrack is fastest, and Deep OC-SORT ties it on IDSW with the COCO detector).

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Pred. tracks | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BoT-SORT | 38.75 | 25.24 | 60.74 | -67.10 | 45.94 | 10 | 148 | 29.29 |
| ByteTrack | 37.43 | 25.09 | 56.76 | -67.36 | 45.20 | 9 | 146 | 60.49 |
| OC-SORT | 37.26 | 24.79 | 56.97 | -68.84 | 44.80 | 9 | 137 | 51.12 |
| Deep OC-SORT | 37.57 | 25.30 | 56.85 | -63.02 | 45.34 | 8 | 132 | 51.48 |
| FastTracker | 38.01 | 25.18 | 58.39 | -67.62 | 44.98 | 11 | 130 | 58.54 |
| **TrackTrack** | **42.95** | **30.45** | **61.79** | **-16.06** | **53.04** | **8** | **94** | **28.72** |

Same trackers with the DINOv3 detector:

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Pred. tracks | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BoT-SORT | 39.59 | 26.90 | 59.62 | -30.38 | 47.23 | 8 | 139 | 30.27 |
| ByteTrack | 38.21 | 26.16 | 56.31 | -31.25 | 46.05 | 8 | 134 | 64.39 |
| OC-SORT | 37.69 | 26.30 | 54.47 | -31.77 | 46.44 | 10 | 117 | 55.05 |
| Deep OC-SORT | 37.74 | 26.44 | 54.34 | -28.99 | 45.81 | 9 | 115 | 56.12 |
| FastTracker | 38.36 | 26.09 | 57.01 | -31.86 | 46.74 | 10 | 125 | 61.60 |
| **TrackTrack** | **43.63** | **30.36** | **63.20** | **6.68** | **53.13** | **4** | **80** | **29.40** |

**Ranking by HOTA (COCO detector):** TrackTrack (42.95), BoT-SORT (38.75), FastTracker (38.01), Deep OC-SORT (37.57), ByteTrack (37.43), OC-SORT (37.26).
The other five trackers span only 1.49 HOTA points, which the notebook calls too close to separate on one short clip.

**Speed.** ByteTrack is the fastest (60.49 FPS end-to-end) and TrackTrack and BoT-SORT are the slowest (about 29 FPS), only slightly above the 25 fps video rate.
The Pareto-optimal trackers in the HOTA-versus-FPS plot are BoT-SORT, ByteTrack, FastTracker and TrackTrack. The notebook's deployment pick for helmet-compliance
monitoring is TrackTrack, with ByteTrack as the safer choice if more than one stream has to be handled.

**Read the MOTA column with care.** MOTA is strongly negative for five trackers because they output many more boxes than the ground truth has
(for COCO + BoT-SORT: 3.38 predicted boxes per frame against 1.54 GT boxes per frame, precision about 35 percent). The notebook suspects part of this comes from
incomplete ground truth, where an unannotated but real bike counts as a false positive. TrackTrack outputs the fewest boxes (strict score thresholds), so some of its
advantage may come from that rather than from better association. Full TP/FP/FN numbers are in [`results/03_evaluation/`](results/03_evaluation/).

### 10.3 Does a better detector give better tracking?

Switching from the COCO detector (test mAP@0.5:0.95 0.6803 per the notebook 01 table) to the DINOv3 detector gave a small **positive** HOTA change for all six trackers:

| Tracker | dHOTA | dIDF1 | dDetA | dAssA |
|---|---:|---:|---:|---:|
| BoT-SORT | +0.84 | +1.29 | +1.67 | -1.12 |
| ByteTrack | +0.79 | +0.84 | +1.07 | -0.45 |
| OC-SORT | +0.43 | +1.64 | +1.51 | -2.50 |
| Deep OC-SORT | +0.17 | +0.47 | +1.14 | -2.51 |
| FastTracker | +0.35 | +1.76 | +0.91 | -1.37 |
| TrackTrack | +0.68 | +0.09 | -0.08 | +1.41 |

The detector with the lower test mAP scored slightly higher HOTA on this clip, so detection mAP did not translate into better tracking here. The changes are all under
1 HOTA point, the DINOv3 detector outputs fewer boxes inside the region (for BoT-SORT 1,846 against 2,531 with COCO), and mAP is measured on the full test split while
HOTA comes from one region of one clip. There is also a version question about the DINOv3 weights, described in [Limitations](#17-limitations).

### 10.4 Sensitivity study (TrackTrack, COCO detector, `track_buffer`)

| `track_buffer` | HOTA | DetA | AssA | IDF1 | IDSW | Pred. tracks |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 43.88 | 30.86 | 63.60 | 53.87 | 7 | 100 |
| 15 | 43.29 | 30.72 | 62.23 | 53.52 | 8 | 96 |
| **30 (default)** | 42.95 | 30.45 | 61.79 | 53.04 | 8 | 94 |
| 60 | 42.85 | 30.31 | 61.79 | 52.86 | 8 | 94 |
| 120 | 42.85 | 30.31 | 61.79 | 52.86 | 8 | 94 |

HOTA moves by only 1.03 points and ID switches by 1 across the five values. Re-running the default reproduced the main-table HOTA exactly (42.95).
Values of 60 and 120 give identical results, so the buffer stops mattering beyond 60 on this clip.

### 10.5 Failure cases (COCO detector)

Event counts found by the notebook's own matcher next to TrackEval's IDSW:

| Tracker | ID-switch events found | Lost-track events found | TrackEval IDSW |
|---|---:|---:|---:|
| BoT-SORT | 10 | 7 | 10 |
| ByteTrack | 8 | 5 | 9 |
| OC-SORT | 8 | 3 | 9 |
| Deep OC-SORT | 8 | 3 | 8 |
| FastTracker | 10 | 5 | 11 |
| TrackTrack | 6 | 3 | 8 |

- **Case 1, ID switch on GT bike 53 near frame 582** (one annotated bike in the frame). BoT-SORT, OC-SORT, Deep OC-SORT and TrackTrack switched IDs; ByteTrack and FastTracker kept the bike.
- **Case 2, ID switch on GT bike 56 near frame 626** (three annotated bikes in the frame). Only Deep OC-SORT switched; the other five kept the bike.

The notebook pairs a failing tracker with a holding one, links each to its design idea (for example ByteTrack's low-score second association) and says these explanations are
hypotheses to check against the frames, not proven causes. See the figures below and cells 22 to 25 of notebook 03.

## 11. Output visualizations

All images are real outputs from the executed notebooks (downscaled for repository size).

### Detection (notebook 01)

| | |
|---|---|
| ![Class distribution](assets/figures/01_detection/class_distribution.png) | ![Distillation loss](assets/figures/01_detection/distillation_loss.png) |
| Instances per class in each split | Distillation loss curves |

![Training curves](assets/figures/01_detection/training_curves_comparison.png)
*Training/validation loss and validation mAP for scratch, COCO and DINOv3.*

![Test confusion matrices](assets/figures/01_detection/confusion_matrices_test.png)
*Normalised test confusion matrices for the three detectors.*

![Test predictions](assets/figures/01_detection/test_predictions_coco.jpg)
*Predictions of the selected (COCO) detector on eight test images, `conf=0.25`.*

More: [sample annotations](assets/figures/01_detection/sample_annotations.jpg), [Ultralytics `results.png` for all three runs](assets/figures/01_detection/ultralytics_results_png.jpg).

### Tracking (notebook 02)

![COCO detector, frame 160](assets/figures/02_tracking/preview_coco_frame160.jpg)
*Frame 160, all six trackers with the COCO detector. The same bike gets a different ID in each tracker, so IDs are not comparable across panels.*

![DINOv3 detector, frame 561](assets/figures/02_tracking/preview_dinov3_frame561.jpg)
*Frame 561, all six trackers with the DINOv3 detector.*

![Detector frame statistics](assets/figures/02_tracking/detector_frame_stats.png)
*Detector-only pass: bikes per frame and strongly overlapping pairs per frame; the dotted line is the scene cut at frame 424.*

Short annotated previews (480x270, 25 fps, 748 frames, COCO detector):
[BoT-SORT](assets/videos/coco_botsort.mp4),
[ByteTrack](assets/videos/coco_bytetrack.mp4),
[OC-SORT](assets/videos/coco_ocsort.mp4),
[Deep OC-SORT](assets/videos/coco_deepocsort.mp4),
[FastTracker](assets/videos/coco_fasttrack.mp4),
[TrackTrack](assets/videos/coco_tracktrack.mp4).
The full-resolution videos for both detectors were written by notebook 02 and are not stored here.

More: [other preview frames](assets/figures/02_tracking/), [candidate segments contact sheet](assets/figures/02_tracking/candidate_segments_contact_sheet.jpg), [CVAT pre-annotation region](assets/figures/02_tracking/cvat_preannotation_region.jpg).

### Evaluation (notebook 03)

| | |
|---|---|
| ![HOTA vs FPS](assets/figures/03_evaluation/hota_vs_fps_coco.png) | ![Sensitivity](assets/figures/03_evaluation/sensitivity_tracktrack.png) |
| HOTA against end-to-end FPS with the Pareto front | TrackTrack `track_buffer` sweep |

![Failure case 1](assets/figures/03_evaluation/failure_case_1.jpg)
*Failure case 1: a failing tracker (top row) against a tracker that holds the ID (bottom row), frames before, at and after the event.*

![Failure case 2](assets/figures/03_evaluation/failure_case_2.jpg)
*Failure case 2.*

![Detector link](assets/figures/03_evaluation/detector_link_top2.png)
*Change in HOTA, IDF1, DetA and AssA when swapping COCO for DINOv3 under the two best trackers.*

## 12. Installation

The notebooks were written and run on Kaggle (Python 3.13.16). Running locally is possible but untested by the authors.

```bash
git clone https://github.com/afiaMahpara/helmet-bike-tracking-dinov3-yolo26.git
cd helmet-bike-tracking-dinov3-yolo26
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps "git+https://github.com/JonathonLuiten/TrackEval.git"
```

Notes:
- `requirements.txt` pins only the versions that the notebooks actually printed. Other packages are left unpinned because their versions were not recorded.
- Notebook 03 installs TrackEval with `--no-deps` and adds `np.float`, `np.int`, `np.bool` and `np.object` aliases before importing it, because TrackEval predates NumPy 2.
- Install a PyTorch build that matches your CUDA driver from the official PyTorch selector if the default wheel does not fit. The Kaggle run used CUDA 13.0.

## 13. How to run the notebooks

Run them in order. Each notebook has a numbered cell-order guide at the top, and each saves a folder of outputs that the next one reads.

| # | Notebook | Needs as input | Writes |
|---|---|---|---|
| 1 | `01_dinov3_yolo26_detection.ipynb` | EdgeVision dataset (images and YOLO labels) | `nb01_outputs/` with weights, metrics, plots, `selected_detector.json` |
| 2 | `02_six_tracker_comparison.ipynb` | `nb01_outputs`, the evaluation clip, the CVAT MOT 1.1 `gt/gt.txt` | `nb02_outputs/` with MOT files, videos, logs, pre-annotation zip |
| 3 | `03_trackeval_analysis.ipynb` | `nb01_outputs`, `nb02_outputs`, the clip, the ground truth | `nb03_outputs/` with metrics, plots, summary |

Dataset preparation for notebook 01 is automatic: it finds the attached dataset, pairs labels, splits and writes `mydata.yaml`. Notebook 02 will still run the trackers without a
ground-truth file but cannot evaluate them; notebook 03 stops without it and says so rather than inventing numbers.
Notebooks 02 and 03 enforce a 12-hour session limit with a 45-minute safety margin inside the code.

## 14. Kaggle environment setup

1. Create a Kaggle dataset from the EdgeVision files (the notebook looks for the folder with the most images under `/kaggle/input`).
2. Create a second dataset with the evaluation clip and the CVAT MOT 1.1 export (`gt/gt.txt` and `gt/labels.txt`, labels in the order BikeWithRider, NoHelmet, Helmet).
3. Notebook 01: Settings, Accelerator GPU T4 x2 (or P100), Internet on (pip install and DINOv3 weight download). Add the EdgeVision dataset. Run all, then save the version.
4. Notebook 02: add the output of notebook 01 and the clip/ground-truth dataset as inputs.
5. Notebook 03: add the outputs of notebooks 01 and 02 and the ground-truth dataset.

The input names that appear in the logs of the original runs were `edgevision12` (images), `cse445-evaluation-clip-mp4` or `cse445-evaluation-clip2-mp4` (clip),
`mot1-1` or `cse445-mot-review-zip` (ground truth) and the outputs of `group2-cse445project-notebook1` and `...notebook2`. Search paths in the code are generic, so your own names work.

## 15. GPU requirements

- A CUDA GPU is mandatory: notebooks 01 and 02 raise an error without one, and notebook 03 does too (the sensitivity study needs it). The runs used one Tesla T4 (15.6 GB) even though two were visible.
- Fine-tuning at batch 16 and 640 px used about 5.8 GB of GPU memory in the logged epochs. The distillation ran with batch 32 at 224 px in 16-bit mixed precision.
- If you run out of memory, lower the batch **identically** for all three detector runs, as the notebook's error message says.
- Rough wall-clock on a T4: about 42 minutes distillation plus about 60 minutes per fine-tuning run, and about 10 minutes for all twelve tracker runs.

## 16. What the three notebooks are (and are not)

- They are three stages of one pipeline, each reading the previous one's outputs.
- Comparison 1 (notebook 01): three detector initialisations, identical settings, one seed.
- Comparison 2 (notebooks 02 and 03): six trackers, two detectors (COCO as the main one, DINOv3 as the alternative), one clip.
- Not implemented: custom trackers, appearance (ReID) models (ReID is off in the default YAMLs that were used), multi-seed runs, other model sizes, other datasets.

## 17. Limitations

- **One short clip, one seed.** The tracking evaluation is a single 748-frame clip with a hard cut, and each detector was trained once. Differences of about 1 HOTA point are not trustworthy.
- **Region-restricted, possibly incomplete ground truth.** Scoring uses only `BikeWithRider` boxes whose centre is inside one rectangle (44 GT tracks, 1,152 boxes). Helmet and NoHelmet are not tracked or scored. Notebook 03 flags the ground truth as potentially incomplete, which inflates false positives and drives MOTA negative.
- **Ground truth origin.** Notebook 02 builds a CVAT pre-annotation from a ByteTrack run with the COCO detector. If the final ground truth started from it, say so when you present the results, because it could favour trackers that behave like ByteTrack. The final export (57 bike tracks over the full frame, three classes) clearly differs from the pre-annotation (35 tracks in the region), so it was edited, but how much is not recorded in the notebooks.
- **TrackTrack's lead may be partly a thresholding effect.** It has the strictest score threshold and outputs the fewest boxes.
- **Version question on the DINOv3 detector.** The notebook 01 file in this repository reports DINOv3 val/test mAP@0.5:0.95 of 0.6525/0.6541, while the `selected_detector.json` that notebooks 02 and 03 read reports 0.6464/0.6457 for the same detector. COCO and scratch values agree in both places. This suggests notebook 01 was re-run after notebooks 02 and 03 consumed its outputs. Tracking results with the "DINOv3" detector therefore belong to the weights behind the 0.6457 figure. Details in [`docs/reproducibility_notes.md`](docs/reproducibility_notes.md).
- **Parameter count differs by where it is read.** 10.01 M (untrained YAML), 9.95 M (comparison table), 9.47 M (fused model in validation logs).
- **Detector speed:** "predict, bs=1" times (about 41 to 46 ms) include Python and I/O overhead per image and are far above the roughly 8 ms per-image time that validation reports.
- **Dataset size.** About 1,700 training images for distillation is small for self-supervised distillation.
- **The failure-case explanations are hypotheses** generated from templates and not verified frame by frame in the notebook.

## 18. Future improvements

Ideas, none of which are implemented here:
- Repeat detector training with several seeds and report mean and spread.
- Distil for longer, at higher resolution, or on more unlabelled traffic images.
- Annotate more and longer clips fully (all bikes, whole frame) and report HOTA with confidence intervals.
- Track helmet state per bike (link `Helmet` and `NoHelmet` boxes to their `BikeWithRider` track).
- Turn ReID on for BoT-SORT and Deep OC-SORT and see whether it helps in crossings.
- Sweep more tracker parameters than `track_buffer`, and apply the same score threshold to all trackers to separate thresholding from association quality.

## 19. References and acknowledgements

- Course: CSE445 Computer Vision, Department of CSE, East West University, Dhaka, Fall 2026. Assignment and guidance by Dr. Mohammad Rifat Ahmmad Rashid.
- Team (Group 02): Afia Mahpara, Adiba Muttaqin, Shahriar Mahabub Oishik, Yeamin Rahman Mahid.
- Dataset: EdgeVision Dataset, Mendeley Data. See [`docs/licensing_notes.md`](docs/licensing_notes.md) for the citation and licence checklist.
- Ultralytics YOLO and tracker implementations: https://docs.ultralytics.com
- DINOv3: Oriane Simeoni et al., "DINOv3", arXiv:2508.10104 (2025).
- lightly-train (distillation): https://docs.lightly.ai/train
- TrackEval: https://github.com/JonathonLuiten/TrackEval
- HOTA: Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", IJCV 2021 (arXiv:2009.07736).
- ByteTrack: Zhang et al., arXiv:2110.06864. BoT-SORT: Aharon et al., arXiv:2206.14651. OC-SORT: Cao et al., arXiv:2203.14360. Deep OC-SORT: Maggiolino et al., arXiv:2302.11813. FastTracker and TrackTrack: see the Ultralytics tracker documentation and the original papers listed in the course brief.
- CVAT (annotation tool): https://github.com/cvat-ai/cvat

AI-use note: the course requires declaring AI assistance. The notebooks and this repository were prepared with help from an AI assistant for code and documentation; all numbers come from the executed notebooks.
