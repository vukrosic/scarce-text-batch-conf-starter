# Baselines: At a fixed number of sequences, how does the best batch size change as the unique text shrinks?

Score on this pack's test: validation loss at the batch the rule picks minus the lowest loss at that unique-text level, averaged over 7 levels (1 to 12 passes) and at 12 passes. Every batch runs at its own best learning rate; each rule starts from the 1-pass best batch, 7.3 sequences. Lower is better. Numbers come from runs/rules.json.

| # | Method or rule | Source | What it predicts | How to score it here | Score (mean / at 12 passes) |
|---|---|---|---|---|---|
| 1 | Best batch set by total training tokens | Bergsma et al. 2025 (arXiv:2505.13738) | Total tokens are fixed, so the batch stays at 7.3 | loss at batch 7.3 at every level | 0.013 / 0.062 |
| 2 | Tuned-epoch fit, best batch proportional to Du^0.357 | Min 2026 (arXiv:2610.15965) | Batch shrinks with unique data: 3.0 at 12 passes | loss at the predicted batch | 0.026 / 0.093 |
| 3 | Critical batch from loss, B proportional to L^(-1/0.21) | Kaplan et al. 2020 (arXiv:2001.08361) | Higher loss at many passes, so a smaller batch: 3.0 | loss at the batch from each level's best loss | 0.025 / 0.093 |
| 4 | Effective data D' with R* = 15.4, batch proportional to D'^0.4 | Muennighoff et al. 2023 (arXiv:2305.16264) | Repeated tokens are worth less, batch drifts down to 6.5 | loss at the predicted batch | 0.014 / 0.066 |
| 5 | Optimal batch proportional to training-set size | Smith and Le 2018 (arXiv:1710.06451) | Batch proportional to unique sequences: 0.6 at 12 passes | loss at the predicted batch, clipped to batch 2 | 0.048 / 0.107 |
| | Fixed optimizer steps per pass (control, extra row) | none | Batch proportional to passes: 87 at 12 passes | loss at the predicted batch, clipped to batch 64 | 0.018 / 0.004 |
| | Knee rule fitted in sample (extra row) | this pack | Flat to 2.9 passes, then passes to the power 1.1: 34 at 12 passes | same, no held-out test | 0.001 / 0.000 |
