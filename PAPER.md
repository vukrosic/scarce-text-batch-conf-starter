# With Less Unique Text, a Fixed Training Budget Wants a Bigger Batch

## Abstract

When text is scarce, a fixed training budget has to be cut from fewer unique tokens, so each token is seen several times. Min (2026) found that the best batch shrinks with less unique data when every batch may stop at its best epoch. We instead fix the number of training sequences, run every batch to the end at its own tuned learning rate, and shrink the unique text twelvefold on a small-scale transformer (Muon and Adam). The best batch moves the other way: it stays flat for the first few passes, then grows roughly in proportion to the number of passes (on the three most repeated levels), from about 6 to 41 sequences; the largest value lies between the swept batches 32 and 64. Min's fit, a constant batch and three other published rules keep the batch at or below its single-pass value and lose 0.06 to 0.11 in loss at the most repeated level. The main limit: one width and depth, no weight decay and no early stopping, so Min's setting may restore the opposite sign.

![](figs/fig1_main.png)

**Figure 1.** (a) Validation loss minus the level's lowest loss against batch, each batch at its own best learning rate, one line per number of passes over the unique text; triangles mark the best batch (parabola vertex in log batch). Up to 4 passes batch 4 and 8 are within 0.008 of each other and batch 64 is 0.06 to 0.12 worse; at 12 passes batch 32 and 64 are best and batch 2 is 0.11 worse. (b) Best batch against passes (black dots) and five published rules, each anchored at the 1-pass best (7.3 sequences); legend values are the mean loss above each level's best when the batch follows that rule. Weakest point: the rise rests on three levels (6, 8 and 12 passes), the 12-pass best (41) lies between swept batches 32 and 64, which differ by 0.004, and the knee rule (dashed) is fitted to these same points.

## 1 Introduction

The batch is the number of sequences averaged into one optimizer step. With a fixed budget of training sequences, a bigger batch means fewer, less noisy steps. When text is scarce, the same budget has to be cut from a smaller pool of unique tokens, so the model sees each token several times (several passes). Should the batch then go up or down?

Two answers exist. Batch rules for fresh data set the best batch from the total number of training tokens (Bergsma et al., 2025; Zhang et al., 2025); total tokens are fixed here, so they predict no change. Min (2026) studied repeated data directly: tuning learning rate, weight decay and the stopping epoch for each batch, the best batch shrinks with the unique data, B* proportional to Du^0.357, because small-batch noise acts as a regulariser. Both predict the same or a smaller batch when unique text shrinks.

We fix the budget at 1,968 sequences of 64 tokens and run every batch to the end of it, at its own tuned learning rate, from 1 to 12 passes. We find:

1. **The best batch is flat, then grows.** At 1,968 sequences, the best batch stays at 5.5 to 7.3 sequences from 1 to 4 passes, then rises to 13, 25 and 41 at 6, 8 and 12 passes. Every best batch lies inside the swept range. Weakest point: the rise rests on three levels.
2. **Published rules miss the rise.** A constant batch and Min's tuned-epoch fit lose 0.06 and 0.09 in validation loss at 12 passes; three other rules lose 0.07 to 0.11. A two-parameter knee rule, flat to 2.9 passes and then growing as passes to the power 1.1, loses at most 0.003, but it is fitted to the same points.
3. **Small batches lose more learning rate to repetition.** From 1 to 12 passes the best rate falls 7 to 8 times at batch 2 to 8 and 3.5 to 4.5 times at batch 16 to 64. The gap between validation and trained-text loss does not shrink with batch, so the bigger batch does not win by memorising less.

Who it is for: anyone training a small model on a fixed budget of a scarce corpus (a low-resource language, a narrow domain, a private dataset) without early stopping, who has to choose the batch.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head: width 40, 2 layers, 2 heads, 125,720 parameters. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains; one learning rate drives both. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. Cosine schedule with 5% warmup, no weight decay, no early stopping: the loss is the validation loss (8,192 held-out tokens) after the last step.

**Budget and unique text.** Every run trains on 1,968 sequences of 64 tokens (125,952 tokens). The sequences are cut from the first U tokens of the training file, with U from 10,496 to 125,952, so the run makes 1 to 12 passes over its unique text. Batch 2, 4, 8 and 16 take 984, 492, 246 and 123 steps. Batch 32 and 64 take 62 and 31 steps (1,984 sequences, 0.8% more).

**Runs.** 358 runs. 274 are reused from the shared run index: batch 2, 4, 8 and 16 at the 7 unique-text levels, 6 to 16 learning rates per cell (two more levels with only batch 8 or 16 are not used). 84 are new: batch 32 and 64, 6 learning rates spaced by 1.41 around 1.4 and 2 times the batch-16 best, run on a shared CPU server (one thread, 7 to 27 s each). Two reruns of logged runs matched to 4 decimals before the new grid started. No cell's best learning rate is at the end of its sweep.

**Best learning rate, best batch.** For each (unique text, batch) cell the best learning rate is the vertex of a parabola in log rate through the lowest loss and its two neighbours; its loss is the cell's loss. For each unique-text level the best batch is the vertex of a parabola in log batch through the lowest cell and its two neighbours. A best at the end of a grid is marked.

**Scoring a rule.** Each rule predicts the best batch at every level from the best batch at 1 pass (A = 7.3 sequences). The score is the loss at the predicted batch (linear in log batch between swept batches, clipped to the swept range) minus the level's lowest loss, averaged over the 7 levels.

## 3 Results

**Table 1.** Each rule's best batch at 12 passes and the loss it gives up (validation loss at the rule's batch minus the level's lowest, linear in log batch between swept batches, clipped to the swept range), averaged over the 7 levels and at 12 passes. All rules start from the 1-pass best, 7.3 sequences.

| Rule | Source | Batch at 12 passes | Mean loss lost | Loss lost at 12 passes |
|---|---|---|---|---|
| Constant (set by total tokens) | Bergsma et al. 2025 | 7.3 | 0.013 | 0.062 |
| Tuned-epoch fit, Du^0.357 | Min 2026 | 3.0 | 0.026 | 0.093 |
| Critical batch from loss, L^-4.76 | Kaplan et al. 2020 | 3.0 | 0.025 | 0.093 |
| Effective data, D'^0.4 | Muennighoff et al. 2023 | 6.5 | 0.014 | 0.066 |
| Proportional to unique sequences | Smith and Le 2018 | 0.6 (below grid) | 0.048 | 0.107 |
| Fixed steps per pass (control) | none | 87 (above grid) | 0.018 | 0.004 |
| Knee rule, fitted in sample | this paper | 34 | 0.001 | 0.000 |


### 3.1 The best batch stays put, then grows

Figure 1(a) shows the shape. At one pass the loss against batch has its floor at batch 4 to 8 and rises by 0.05 at batch 32 and 0.10 at batch 64. Up to 4 passes the floor stays there (best batch 5.5 to 7.3). From 6 passes on the small batches fall behind: at 12 passes batch 8, the 1-pass best, is 0.060 above the best and batch 2 is 0.11 above. The best batch is 13.4, 25.4 and 41.3 at 6, 8 and 12 passes: it grows 3.1 times while the passes double, close to proportional. A plain power law over all 7 levels gives an exponent of 0.76, because it averages the flat part with the rise.

Two simple accounts fail on opposite ends (Table 1). The five published rules keep the batch at or below its 1-pass value of 7.3 and give up 0.06 to 0.11 at 12 passes. The control that keeps the number of optimizer steps per pass fixed (batch proportional to passes) is right at 12 passes but gives up 0.03 at 2 to 4 passes, where the best batch has not moved yet. A knee rule, B = 7.3 max(1, E/2.9)^1.1 with E the number of passes, follows every level within 0.003 of loss; it has no held-out test.

### 3.2 Small batches lose more learning rate to repetition

![](figs/fig2_gap.png)

**Figure 2.** (a) Best learning rate (parabola vertex in log rate) against passes, one line per batch. (b) Validation loss minus loss on the trained text at the best rate, against batch, one line per number of passes. Weakest point: each cell's gap comes from one run, and the 1-pass and 2-pass rates at batch 32 and 64 come from the 6-rate new grid.

Figure 2(a) shows the learning rate behind each cell. At one pass the best rate grows with batch, from 4.4e-3 at batch 2 to 3.6e-2 at batch 64. With more passes every best rate falls, by different amounts: from 1 to 12 passes it falls 7.2, 7.1 and 8.3 times at batch 2, 4 and 8, but 4.5, 4.2 and 3.5 times at batch 16, 32 and 64. Each ratio compares two parabola vertices and carries their error.

Figure 2(b) rules out one simple account. The gap between validation loss and loss on the trained text grows with passes, from about 0.5 at one pass to 1.7 to 2.2 at 12, but it does not shrink with batch: at 12 passes batch 64 has the largest gap (2.19) and batch 2 the smallest (1.71). At many passes the bigger batch wins while memorising as much or more.

### 3.3 Reproduce

The reproduce script reruns 12 runs, the best-rate run of every batch at 1 pass and at 12 passes, and checks each loss against the logged one within 0.003. On the shared CPU server all 12 matched, the largest difference 0.0001, at 7 to 27 s per run. The analysis script rebuilds every number in this paper and both figures from the run rows.

## 4 Related work

**Closest paper:** Min (2026) fixes the unique-data pool (0.111B to 3B tokens, models of 153M to 1.5B parameters), tunes learning rate, weight decay and the number of epochs for each batch, and finds a U-shaped loss against batch with the best batch near 64 sequences, smaller than single-pass recipes. Its fit (Eq. 5) has the best batch growing with unique data as Du^0.357. Because each batch stops at its own best epoch, the number of passes is chosen after the fact. What is new here: a fixed sequence budget run to the end, where the best batch moves the other way, with a flat part up to about 4 passes, and five published rules scored on the same cells.

**Rules scored here.** Bergsma et al. (2025) and Zhang et al. (2025) find that the best and the critical batch grow with total training tokens, not model size. Kaplan et al. (2020), following McCandlish et al. (2018), fit the critical batch as a power of the loss, proportional to L^(-1/0.21). Muennighoff et al. (2023) give the effective value of repeated tokens, D' = U(1 + R*(1 - exp(-R/R*))) with R* = 15.4, and find up to about 4 epochs nearly as good as fresh data. Smith and Le (2018) derive an optimal batch proportional to the number of training examples. Keskar et al. (2017) link small batches to better generalisation. Kim et al. (2025) hold one small batch fixed while studying repeated data under unlimited compute. Muon is from Jordan et al. (2024) and its scaling from Liu et al. (2025).

## 5 Limits and open questions

- **One model and one budget.** 125,720 parameters (width 40, 2 layers, 64-token sequences), 1,968 sequences. The 7 levels cover 1 to 12 passes; the knee position (about 3 passes) may move with model size or budget.
- **No weight decay and no early stopping.** Min (2026) tunes both and finds the opposite sign. Whether stopping each batch at its best step brings back a shrinking best batch is open question 2.
- **Batch and step count move together.** At a fixed budget a bigger batch also means fewer steps; open question 1 separates them.
- **Optimizer.** Muon on the block matrices and Adam elsewhere, one shared rate. No Adam-only row exists, so nothing here is claimed about Muon in particular.
- **Grid ends.** Batch 32 and 64 see 1,984 sequences (0.8% more). There is no batch 128, so the 12-pass best (41) rests on batch 16, 32 and 64, and 32 and 64 differ by only 0.004.
- **Small scale, CPU only.** No GPU-size check; 8,192 validation tokens per run.

Open questions with run commands are in the pack's IDEAS file.

## References

- Bergsma, S., Dey, N., Gosal, G., Gray, G., Soboleva, D., and Hestness, J. Power lines: Scaling laws for weight decay and batch size in LLM pre-training. arXiv:2505.13738, 2025.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv:2001.08361, 2020.
- Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., and Tang, P. T. P. On large-batch training for deep learning: Generalization gap and sharp minima. arXiv:1609.04836, 2017.
- Kim, K., Kotha, S., Liang, P., and Hashimoto, T. Pre-training under infinite compute. arXiv:2509.14786, 2025.
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- McCandlish, S., Kaplan, J., Amodei, D., and OpenAI Dota Team. An empirical model of large-batch training. arXiv:1812.06162, 2018.
- Min, S. Scaling repeated-data pretraining: Batch size, regularization, and GPU-time tradeoffs. arXiv:2610.15965, 2026.
- Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., and Raffel, C. Scaling data-constrained language models. arXiv:2305.16264, 2023.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Smith, S. L. and Le, Q. V. A Bayesian perspective on generalization and stochastic gradient descent. arXiv:1710.06451, 2018.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Zhang, H., Morwani, D., Vyas, N., Wu, J., Zou, D., Ghai, U., Foster, D., and Kakade, S. How does critical batch size scale in pre-training? arXiv:2410.21676, 2025.
