# Reproducibility notes

Things a reader (or an examiner) should know before trusting or re-running the notebooks. Everything here was found by reading the executed notebooks.

## 1. The DINOv3 detector numbers differ between notebook 01 and the files notebooks 02 and 03 read

| Where | DINOv3 val mAP@0.5:0.95 | DINOv3 test mAP@0.5:0.95 | COCO val / test | Scratch val / test |
|---|---:|---:|---|---|
| Notebook 01 as saved in this repo (cells 22 and 25) | 0.6525 | 0.6541 | 0.6776 / 0.6803 | 0.6536 / 0.6527 |
| `selected_detector.json` printed by notebook 02 (cell 6) and notebook 03 (cell 6) | 0.6464 | 0.6457 | 0.6776 / 0.6803 | 0.6536 / 0.6527 |

COCO and scratch agree exactly, only DINOv3 differs. The most likely explanation is that notebook 01 was run again (the distillation and the DINOv3 fine-tune are not bit-for-bit
deterministic, `deterministic=False`) after notebooks 02 and 03 had already consumed the earlier outputs. Notebook 03 checks that the weight hashes match between notebook 02 and
notebook 03 (they do: COCO `c93ec5dc...`, DINOv3 `a05e519b...`), but it does not compare them with the current notebook 01 run.

What to do: decide which run is final. Either re-run 01, 02 and 03 in one pass, or state in the report that the tracking results use the DINOv3 weights with test mAP@0.5:0.95 of 0.6457.
The README reports notebook 01's own saved table in the detection section and the 0.6803 / 0.6457 pair in the detector-link section, with a pointer to this note.

## 2. Different Kaggle input names in notebooks 02 and 03

| Item | Notebook 02 | Notebook 03 |
|---|---|---|
| Clip | `cse445-evaluation-clip-mp4` | `cse445-evaluation-clip2-mp4` |
| Ground truth | `mot1-1/gt/gt.txt` | `cse445-mot-review-zip/gt/gt.txt` |

Both report 1280x720, 25 fps, 748 frames, and the ground-truth summaries in both notebooks match (3,090 rows, 44 tracks and 1,152 boxes inside the region), so they are probably the same files.
File hashes of the clip and ground truth were not logged. Confirm they are identical before publishing.

## 3. Parameter count and GFLOPs

- 10.01 M parameters: untrained `yolo26s.yaml` built in notebook 01 cell 4.
- 9,466,341 parameters, 20.8 GFLOPs: fused model summary printed by Ultralytics during validation.
- 9.95 M parameters, 22.75 GFLOPs: `model.info()` on the trained checkpoint, used in the comparison table.

All three describe the same architecture, measured at different points. The README table uses the third one because that is what notebook 01 saved in its comparison table.

## 4. Library versions

Printed by the notebooks: Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, ultralytics 8.4.226, lightly-train 0.18.0, OpenCV 4.14.0, NumPy 2.1.3, lap 0.5.14 (auto-installed).
Not recorded: pandas, matplotlib, SciPy, PyYAML, Pillow, tqdm, the exact TrackEval commit, and the CVAT version.
`requirements.txt` pins only the recorded ones. Their existence on PyPI was checked, but the full file was not install-tested in a clean environment.

Ultralytics auto-installs `lap` during the first tracker run and prints a "restart runtime" warning. The runs still completed.

## 5. Results from a single seed

Seed 0, one run per detector, `deterministic=False`. Re-running will not reproduce the third decimal.
The sensitivity study re-ran the default `track_buffer` and got HOTA 42.95 again, so the tracking part itself is reproducible on the same weights and clip.

## 6. Things not in the notebooks

The evaluation clip's source (recorded by the team or taken from somewhere, which the course brief says must be cited), the exact way the CVAT ground truth was produced, the dataset DOI and
licence, and the public Kaggle links. These are marked as to-do items in `licensing_notes.md`.
