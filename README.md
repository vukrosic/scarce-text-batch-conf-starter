<!-- starter-top:start -->
# With Less Unique Text, a Fixed Training Budget Wants a Bigger Batch

**Paper starter** · Training data: repeated text, tokens per parameter · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At a fixed number of training sequences, how does the best batch size change as the unique text shrinks?

**Result:** At 1,968 sequences run to the end, the best batch stays at about 6-7 sequences up to 4 passes and then grows roughly in proportion to passes, to 41 at 12 passes, the opposite sign to the tuned-epoch fit of Min (2026).

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/scarce-text-batch-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/scarce-text-batch-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/scarce-text-batch-conf-starter
cd scarce-text-batch-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day. Commands use the pack testbed; "grid" means 6 learning rates spaced by 1.41 around the best rate of the neighbouring batch.

**Steps or sequences per step?** At a fixed budget a bigger batch also means fewer optimizer steps. Split the two at 12 passes: batch 8 of 256-token sequences takes the same 62 steps and the same tokens per step as batch 32 of 64-token sequences, but averages over 4 times fewer sequences. If the two match, the step count sets the best batch; if batch 8 x 256 is worse, the number of sequences per step matters.
   `python3 testbed/train.py --data data/fineweb_v1024 --d 40 --layers 2 --heads 2 --seq 256 --batch 8 --steps 62 --lr <rate> --unique_tokens 10496 --eval_tokens 8192 --out runs/new.jsonl --tag steps-split`

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "With Less Unique Text, a Fixed Training Budget Wants a Bigger Batch".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
A 125,720-parameter transformer trains on a fixed budget of 1,968 sequences of 64 tokens. When those sequences are cut from less unique text (126k down to 10.5k unique tokens, so 1 to 12 passes), the best batch, each batch at its own tuned learning rate, grows: it sits near 6-7 sequences for 1-4 passes, then grows roughly in proportion to passes, to 41 at 12 passes (between swept batches 32 and 64). Five published batch rules give up 0.06-0.11 in loss at 12 passes. Min (2026) fit the opposite trend (smaller best batch with less unique data) when every batch may stop at its best epoch. Paper: PAPER.pdf (source PAPER.md).

| Path | What it is |
|---|---|
| testbed/ | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; one learning rate shared by both; each run appends one JSON row. |
| data/ | FineWeb-Edu token files, 1,024-token BPE (made by the testbed's data script). |
| runs/index_rows | 274 reused runs from the shared run index: batch 2, 4, 8, 16, 8 unique-token levels, learning rate swept. |
| runs/new | New runs on a CPU server: batch 32 and 64 at 7 unique-token levels, 6 learning rates each, plus 2 reruns of logged runs. |
| runs/summary, runs/rules | Best learning rate and loss per cell, best batch per level, the fitted exponent and the five scored rules. |
| analysis/ | batch analysis (cells, best batch, rules, both figures), reproduce grid maker, grid runner, reproduce check. |
| baselines/README.md | The 5 published rules for choosing the batch and their scores. |
| direction/ | DIRECTION.md, IDEAS.md (open questions with commands), LITERATURE.md (closest papers). |
| reproduce script | Reruns 12 runs (the best-rate run of every batch at 1 and at 12 passes) and checks each loss within 0.003. |

## Run it

1. Install the packages in the training requirements file.
2. Run the reproduce script: it reruns 12 runs and checks each loss within 0.003 (7-27 s each on one CPU thread).
3. Run the batch analysis script in analysis/: it rebuilds the cells, best batches, rule scores and both figures from the run rows.
4. Run the build script in paper/ with this folder as its argument: it writes PAPER.pdf from PAPER.md.

Small scale: one width (40) and depth (2 layers), 1,968 sequences, no weight decay, no early stopping, CPU only, no Adam-only or GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
