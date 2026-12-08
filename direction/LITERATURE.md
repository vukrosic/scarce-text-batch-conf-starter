# Closest published work

Closest paper: Min 2026 (arXiv 2610.15965, "Scaling Repeated-Data Pretraining: Batch Size, Regularization, and GPU-Time Tradeoffs"). It fixes the unique-data pool (0.111B-3B tokens), tunes learning rate, weight decay and the number of epochs for each batch size, and finds a U-shaped loss against batch size with the best batch near 64 sequences, smaller than single-pass recipes. Appendix D.1, Eq. 5 fits the best batch as B* = 101.75 (N/1e9)^-0.136 (Du/1e9)^0.357 sequences (12 points, R^2 0.77): less unique text gives a smaller best batch. The explanation offered is that small-batch gradient noise regularizes against repetition.

Gap this starter takes: Min 2026 lets every batch stop at its own best epoch (early stopping), so the number of passes is chosen after the fact. Here the training budget is fixed in sequences (1,968 sequences of 64 tokens) and runs to the end, so less unique text forces more passes. In that setting the best batch moves the other way: it grows as unique text shrinks (flat at about 6-7 sequences up to 4 passes, then 13, 25 and 41 at 6, 8 and 12 passes, each batch at its own tuned learning rate). The claim is only this opposite sign at a fixed sequence budget, at small scale (125,720 parameters) with Muon on hidden matrices and Adam on embeddings. No Adam-only rows exist, so nothing here is claimed to be specific to Muon.

## Verdict

PARTLY KNOWN. Min 2026 already studies best batch against unique data and fits a rule; it is not dropped because its rule has the opposite sign of what a fixed sequence budget gives, and the paper never fixes the sequence budget.

## Related papers

| Paper | What it measured | What it leaves open |
|---|---|---|
| Min 2026, arXiv:2610.15965 | Best batch under repeated data with tuned epochs; B* grows as Du^0.357; small batches regularize. | Fixed sequence budget without early stopping; best batch then grows as unique text shrinks. |
| Kim et al. 2025, arXiv:2509.14786 (pre-training under infinite compute) | Fixed unique data, unlimited compute; weight decay tuning delays overfitting. | Holds one small batch fixed for all epoch counts. |
| Muennighoff et al. 2023, arXiv:2305.16264 | Up to about 4 epochs of repeated data are almost as good as fresh data. | Batch held fixed. |
| Bergsma et al. 2025, arXiv:2505.13738 (Power Lines) | Best batch grows as a power of total training tokens, independent of model size, in single-pass training. | At a fixed token budget it predicts no change with unique text. |
| Zhang et al. 2025, arXiv:2410.21676 | Critical batch size grows with data size, not model size. | Fresh data only. |
| McCandlish et al. 2018, arXiv:1812.06162; Kaplan et al. 2020, arXiv:2001.08361 | Critical batch from the gradient noise scale; Kaplan fits B_crit proportional to L^(-1/0.21). | Higher loss predicts a smaller batch; no repeated data. |
| Keskar et al. 2017, arXiv:1609.04836; Smith and Le 2018, arXiv:1710.06451 | Small batches find flatter minima and generalize better. | Image classification; predicts smaller batches under more repetition. |
| Fang et al. 2025 (repeated filtered data with weight decay) | Repeated filtered data beats a 10x superset with tuned regularization. | Batch not studied. |
