# What was changed in the notebooks

The files in `notebooks/` are GitHub-friendly copies of the three executed Kaggle notebooks. The code cells, markdown cells and all text and image outputs are unchanged.

| Change | Notebooks | Why |
|---|---|---|
| Removed `metadata.widgets` | 01 and 02 | Kaggle saves progress-bar widget state there. GitHub refuses to render notebooks whose widget metadata has no `state` key. The progress-bar cells still show their text fallback. |
| Replaced six embedded base64 `<video>` outputs with a one-line note | 02 (cell 23) | They made the notebook 41 MB. The same six clips are saved separately in `assets/videos/`. |
| Renamed files | all | `01_...`, `02_...`, `03_...` instead of the Kaggle download names |

The unmodified originals (as uploaded to the assistant) are kept outside the repository folder on purpose, because notebook 02 is 41 MB with the videos in it. If you want them on GitHub,
attach them to a Release instead of committing them.

Nothing was re-executed. No metric, table or figure was regenerated.
