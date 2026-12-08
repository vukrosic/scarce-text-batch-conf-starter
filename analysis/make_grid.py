#!/usr/bin/env python3
"""Write grid.jsonl: the best-lr run of every batch at 12 passes (10,496 unique tokens) and at 1 pass
(125,952 unique tokens), 12 runs that show the best batch moving. Each row keeps its logged loss.

    python3 analysis/make_grid.py
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
best = {}
for f in ("runs/index_rows.jsonl", "runs/new.jsonl"):
    for l in open(os.path.join(ROOT, f)):
        r = json.loads(l)
        if r.get("tag", "").startswith("chk_") or r.get("diverged"):
            continue
        k = r.get("knobs") or r.get("config")
        key = (k["unique_tokens"], k["batch"])
        if k["unique_tokens"] in (10496, 125952) and (key not in best or r["val_loss"] < best[key][0]):
            best[key] = (r["val_loss"], k)
with open(os.path.join(ROOT, "grid.jsonl"), "w") as out:
    for (U, B), (loss, k) in sorted(best.items()):
        args = {"data": "fineweb_v1024", "d": 40, "layers": 2, "heads": 2, "seq": 64, "batch": B, "steps": k["steps"],
                "sched": "cos", "warmup": 0.05, "lr": k["lr"], "unique_tokens": U, "eval_tokens": 8192}
        out.write(json.dumps({"tag": f"b{B}_U{U}_lr{k['lr']}", "args": args, "expected_val_loss": round(loss, 5)}) + "\n")
print(len(best), "rows")
