# Open questions

Each can start the same day. Commands use the pack testbed; "grid" means 6 learning rates spaced by 1.41 around the best rate of the neighbouring batch.

1. **Steps or sequences per step?** At a fixed budget a bigger batch also means fewer optimizer steps. Split the two at 12 passes: batch 8 of 256-token sequences takes the same 62 steps and the same tokens per step as batch 32 of 64-token sequences, but averages over 4 times fewer sequences. If the two match, the step count sets the best batch; if batch 8 x 256 is worse, the number of sequences per step matters.
   `python3 testbed/train.py --data data/fineweb_v1024 --d 40 --layers 2 --heads 2 --seq 256 --batch 8 --steps 62 --lr <rate> --unique_tokens 10496 --eval_tokens 8192 --out runs/new.jsonl --tag steps-split`
2. **Early stopping.** Add a validation curve (--eval_every 8) and pick each batch's best checkpoint instead of the last one. If the best batch then falls with fewer unique tokens, as in Min (2026), the opposite sign here comes from running every batch to the end of the budget.
3. **Weight decay.** All runs use no weight decay. Repeat the 12-pass and 1-pass levels with Muon weight decay 0.1 and 1.0 (tuned with the learning rate). Changes the claim if the best batch at 12 passes falls back to 8 once weight decay is on.
4. **Wider and deeper.** One level pair (1 and 12 passes) at width 128 and 4 layers (about 1M parameters), batch 4 to 128. Changes the claim if the best-batch ratio between 12 and 1 passes drops below 2.
5. **More passes.** Extend to 24 and 48 passes (5,248 and 2,624 unique tokens) with batch 32 to 128. Does the best batch keep growing as a power of passes, or does it saturate where every batch overfits?
6. **Adam on every layer.** Add an Adam-only option for the block matrices and repeat the 1-pass and 12-pass levels. Needed before any claim that the sign is tied to Muon.
7. **GPU check.** Three Kaggle run-bank settings (25M-100M parameters, 1 and 8 passes, batch 32-512) to test whether the fixed-budget sign survives at sizes where Min (2026) measured the opposite trend with early stopping.
