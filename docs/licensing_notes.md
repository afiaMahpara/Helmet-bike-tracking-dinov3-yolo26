# Licensing notes and citation checklist

This is a practical checklist, not legal advice.

## Code in this repository

`LICENSE` is MIT, with the four group members as copyright holders. Change it if the group prefers something else.

One thing to be aware of: the notebooks import **Ultralytics**, which is released under AGPL-3.0 (with a separate commercial licence), and, as far as I know, **lightly-train**, which is also AGPL-3.0.
Importing them in a notebook does not change the licence of the files you wrote, but if you ever distribute trained Ultralytics weights or build a product on this, read their licence terms first.
For a purely academic portfolio repository, MIT for your own code is common. If you want zero ambiguity, AGPL-3.0 is the conservative alternative.
Check the current licence pages before you publish.

## Things deliberately not committed

- The EdgeVision dataset (third-party data).
- The evaluation clip (see below).
- Model weights. The distilled checkpoint and the three `best.pt` files are Ultralytics-format weights, and the DINOv3 teacher weights are distributed by Meta under their own licence.
  Host the fine-tuned weights as a Kaggle dataset or a GitHub Release and link them, after checking the terms.

## To fill in before publishing

- [ ] EdgeVision dataset: authors, title, DOI or Mendeley URL, and licence (read it on the dataset page; it was not recorded in the notebooks).
- [ ] Evaluation clip: who recorded it or where it came from, and whether you may redistribute it. The course brief requires a citation if the team did not record it. If you are not allowed to share it, keep the video out of the repository.
- [x] Kaggle notebook links added to the README (confirm the notebooks are set to public).
- [ ] Public Kaggle dataset links for the weights and tracking outputs.
- [x] Teammates agreed to have their names in the README.
