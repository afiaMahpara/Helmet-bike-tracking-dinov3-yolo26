# Publishing this repository on GitHub

## 1. Check the repo size first

```bash
du -sh .
git count-objects -vH
```

The folder is about 50 MB: the cleaned notebook 02 is the biggest file (24 MB, mostly embedded figures). GitHub warns above 50 MB for a single file and blocks above 100 MB, so nothing here is a problem.
GitHub also will not render very large notebooks inline. If notebook 02 does not render, open it in nbviewer or Colab, or strip its image outputs in a separate copy.

## 2. Create the empty repository

On github.com click New repository. Suggested name: `helmet-bike-tracking-dinov3-yolo26`. Leave "Add a README" unticked because the folder already has one.

## 3. Push

```bash
cd object-tracking-project
git init
git add .
git commit -m "Add notebooks, results and documentation for the DINOv3 + YOLO26 tracking project"
git branch -M main
git remote add origin https://github.com/afiaMahpara/helmet-bike-tracking-dinov3-yolo26.git
git push -u origin main
```

## 4. After pushing

1. The README clone command and Kaggle links are already filled in.
2. Add the Kaggle links, dataset citation and clip source (see `licensing_notes.md`).
3. Settings, About: add a one-line description and topics such as `computer-vision`, `object-tracking`, `yolo`, `dinov3`, `knowledge-distillation`, `trackeval`.
4. Optional: create a Release and attach the weights and the original, unmodified notebooks.
5. Open the repository page in a private window and check that every figure in the README shows up.

## 5. A note on your course

This repository contains a full solution to a graded assignment. Check with your instructor whether a public repository is fine before you publish, and keep the repository private until the viva is over if you are unsure.
