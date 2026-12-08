#!/usr/bin/env python3
"""Best batch against unique text at a fixed sequence budget.

    python3 analysis/batch_analysis.py            # from the pack folder

Reads runs/index_rows.jsonl (reused rows) and runs/new.jsonl (new batch 32 and 64 cells).
For every (unique tokens, batch) cell: the lowest-loss learning rate, refined by a parabola in log lr
through the best grid point and its two neighbours (edge bests are flagged). For every unique-token level:
the best batch, refined by a parabola in log2 batch over the per-batch best losses (edge bests flagged).
Published rules for the best batch are scored by the loss at their predicted batch (linear in log2 batch
between swept batches) minus the level's lowest loss. Writes runs/summary.json, runs/rules.json,
figs/fig1_main.png and figs/fig2_gap.png.
"""
import json, math, os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEQS = 1968          # sequences per run (batch 32 and 64 run 1,984: 62 x 32, 31 x 64)
TOK = SEQS * 64      # 125,952 training tokens


def load():
    rows = []
    for f in ("runs/index_rows.jsonl", "runs/new.jsonl"):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        for l in open(p):
            if not l.strip():
                continue
            r = json.loads(l)
            k = r.get("knobs") or r.get("config")
            if r.get("tag", "").startswith("chk_"):
                continue
            loss = r.get("val_loss")
            if loss is None or not math.isfinite(loss) or r.get("diverged"):
                continue
            rows.append(dict(U=k["unique_tokens"], B=k["batch"], steps=k["steps"], lr=k["lr"], loss=loss,
                             train=r.get("train_loss"), mgap=r.get("gap"), src=f))
    return rows


def parabola_min(xs, ys, i):
    """Vertex of the parabola through points i-1, i, i+1 (x in log space); falls back to the grid point."""
    if i == 0 or i == len(xs) - 1:
        return xs[i], ys[i], True
    x, y = np.array(xs[i - 1:i + 2]), np.array(ys[i - 1:i + 2])
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        return xs[i], ys[i], False
    xv = -b / (2 * a)
    xv = min(max(xv, x[0]), x[2])
    return xv, a * xv * xv + b * xv + c, False


def excess(d, b):
    xs = [math.log2(x) for x in d["batches"]]
    x = min(max(math.log2(b), xs[0]), xs[-1])
    return float(np.interp(x, xs, d["losses"])) - min(d["losses"])


def main():
    rows = load()
    cells = defaultdict(list)
    for r in rows:
        cells[(r["U"], r["B"])].append(r)
    cell = {}
    for (U, B), rs in cells.items():
        rs.sort(key=lambda r: r["lr"])
        # merge duplicate lrs (keep the lower loss)
        xs, ys, tr = [], [], []
        for r in rs:
            x = math.log(r["lr"])
            if xs and abs(x - xs[-1]) < 1e-9:
                if r["loss"] < ys[-1]:
                    ys[-1], tr[-1] = r["loss"], r["mgap"]
                continue
            xs.append(x); ys.append(r["loss"]); tr.append(r["mgap"])
        i = int(np.argmin(ys))
        xv, yv, edge = parabola_min(xs, ys, i)
        cell[(U, B)] = dict(U=U, B=B, n=len(rs), lr=math.exp(xv), loss=yv, grid_loss=ys[i], lr_edge=edge,
                            gap=tr[i], steps=rs[0]["steps"])

    levels = sorted({U for U, _ in cell})
    per = {}
    for U in levels:
        bs = sorted(B for (u, B) in cell if u == U)
        if len(bs) < 3:
            continue
        xs = [math.log2(B) for B in bs]
        ys = [cell[(U, B)]["loss"] for B in bs]
        i = int(np.argmin(ys))
        xv, yv, edge = parabola_min(xs, ys, i)
        per[U] = dict(U=U, passes=TOK / U, batches=bs, losses=ys, best_grid=bs[i], best_B=2 ** xv,
                      best_loss=yv, edge=edge, lr_edge=[B for B in bs if cell[(U, B)]["lr_edge"]])

    # rules -----------------------------------------------------------------
    anchor = max(per)                     # 1 pass (126k unique tokens)
    A = per[anchor]["best_B"]
    L0 = per[anchor]["best_loss"]
    fit_U = [U for U in per if not per[U]["edge"]]
    p = np.polyfit([math.log(TOK / U) for U in fit_U], [math.log(per[U]["best_B"]) for U in fit_U], 1)
    # knee rule (in sample): fresh-data batch up to K passes, then a power of passes
    from itertools import product
    best_knee = None
    for K, k in product(np.geomspace(1.5, 8, 41), np.linspace(0, 3, 61)):
        f = lambda U, L, K=K, k=k: A * max(1.0, (TOK / U) / K) ** k
        sc = np.mean([excess(per[U], f(U, per[U]["best_loss"])) for U in per])
        if best_knee is None or sc < best_knee[0]:
            best_knee = (sc, K, k)
    _, K, k = best_knee
    def dprime(U):                         # Muennighoff et al. 2023 effective data, R* = 15.4
        R = TOK / U - 1
        return U * (1 + 15.4 * (1 - math.exp(-R / 15.4)))
    rules = [
        dict(name="Constant (batch set by total tokens)", cite="Bergsma et al. 2025", arxiv="2505.13738",
             about="best batch is a power of total tokens; total tokens are fixed here", f=lambda U, L: A),
        dict(name="Tuned-epoch fit, B ~ Du^0.357", cite="Min 2026", arxiv="2610.15965",
             about="Eq. 5: best batch grows with unique data", f=lambda U, L: A * (U / anchor) ** 0.357),
        dict(name="Critical batch from loss, B ~ L^-4.76", cite="Kaplan et al. 2020", arxiv="2001.08361",
             about="B_crit proportional to L^(-1/0.21); higher loss, smaller batch", f=lambda U, L: A * (L / L0) ** (-1 / 0.21)),
        dict(name="Effective data, B ~ D'^0.4", cite="Muennighoff et al. 2023", arxiv="2305.16264",
             about="total-token batch power 0.4 applied to effective data D' (R* = 15.4)", f=lambda U, L: A * (dprime(U) / TOK) ** 0.4),
        dict(name="Batch proportional to training-set size", cite="Smith and Le 2018", arxiv="1710.06451",
             about="optimal batch grows linearly with the number of distinct examples", f=lambda U, L: A * U / anchor),
        dict(name="Fixed steps per pass, B ~ passes", cite="(no source; control)", arxiv="",
             about="each pass over the unique text gets the 1-pass number of steps", f=lambda U, L: A * anchor / U),
        dict(name="Knee rule (in sample)", cite="this pack", arxiv="",
             about=f"B = A up to {K:.1f} passes, then A (passes/{K:.1f})^{k:.2f}",
             f=lambda U, L: A * max(1.0, (TOK / U) / K) ** k),
    ]
    out_rules = []
    for ru in rules:
        sc, preds, outside = [], {}, 0
        for U, d in per.items():
            b = ru["f"](U, d["best_loss"])
            preds[U] = b
            xs = [math.log2(x) for x in d["batches"]]
            x = math.log2(b)
            if x < xs[0] or x > xs[-1]:
                outside += 1
            x = min(max(x, xs[0]), xs[-1])
            loss = float(np.interp(x, xs, d["losses"]))
            sc.append(loss - min(d["losses"]))
        out_rules.append(dict(name=ru["name"], cite=ru["cite"], arxiv=ru["arxiv"], about=ru["about"],
                              mean_excess=float(np.mean(sc)), max_excess=float(np.max(sc)),
                              excess_12pass=sc[list(per).index(min(per))] if min(per) in per else None,
                              outside=outside, pred={str(U): round(v, 2) for U, v in preds.items()}))

    summary = dict(sequences=SEQS, tokens=TOK, params=125720, n_rows=len(rows),
                   n_reused=sum(r["src"].endswith("index_rows.jsonl") for r in rows),
                   n_new=sum(r["src"].endswith("new.jsonl") for r in rows),
                   fit=dict(slope=float(p[0]), coef=float(math.exp(p[1])), levels=fit_U), knee=dict(K=float(K), k=float(k)), anchor_B=A,
                   levels={str(U): d for U, d in per.items()},
                   cells={f"{U}_{B}": c for (U, B), c in cell.items()})
    json.dump(summary, open(os.path.join(ROOT, "runs/summary.json"), "w"), indent=1, default=float)
    json.dump(out_rules, open(os.path.join(ROOT, "runs/rules.json"), "w"), indent=1)

    print(f"{len(rows)} rows ({summary['n_reused']} reused, {summary['n_new']} new)")
    print("passes  unique   best_B  grid  edge   " + "  ".join(f"B{B:<5d}" for B in (2, 4, 8, 16, 32, 64)))
    for U, d in sorted(per.items(), reverse=True):
        row = "  ".join(f"{cell[(U, B)]['loss']:.3f}{'*' if cell[(U, B)]['lr_edge'] else ' '}" if (U, B) in cell else "  -   "
                        for B in (2, 4, 8, 16, 32, 64))
        print(f"{d['passes']:5.1f}  {U:6d}  {d['best_B']:6.1f}  {d['best_grid']:4d}  {str(d['edge'])[0]}   {row}")
    print(f"fit: B = {math.exp(p[1]):.2f} passes^{p[0]:.3f} on {len(fit_U)} levels")
    for r in out_rules:
        print(f"{r['name']:42s} mean {r['mean_excess']:.4f} max {r['max_excess']:.4f} 12-pass {r['excess_12pass']:.4f} outside {r['outside']}")
    figures(per, cell, out_rules, rules, anchor, A, L0)


def figures(per, cell, out_rules, rules, anchor, A, L0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6})
    seq = ["#86b6ef", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#104281", "#0d366b"]
    levels = sorted(per, reverse=True)          # 1 pass first (lightest) to 12 passes (darkest)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for i, U in enumerate(levels):
        d = per[U]
        ys = [l - d["best_loss"] for l in d["losses"]]
        c = seq[min(i * len(seq) // len(levels), len(seq) - 1)]
        a.plot(d["batches"], ys, "-o", color=c, lw=2, ms=4.5, label=f"{d['passes']:.0f}x ({U / 1000:.1f}k)")
        a.plot([d["best_B"]], [0], marker="v", color=c, ms=6, mec="white", mew=0.8)
    a.set_xscale("log", base=2)
    a.set_xticks([2, 4, 8, 16, 32, 64]); a.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    a.set_xlabel("batch (sequences), each at its best learning rate")
    a.set_ylabel("validation loss minus level's best")
    a.set_ylim(-0.005, 0.125)
    a.text(0.02, 0.97, "(a)", transform=a.transAxes, fontsize=8, va="top", fontweight="bold")
    a.legend(fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=0.7, handlelength=1.4, title="passes (unique tokens)", title_fontsize=5.5)

    cat = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", None, "#0b0b0b"]
    short = ["Bergsma 2025 const.", "Min 2026", "Kaplan 2020", "Muennighoff 2023", "Smith & Le 2018", None, "knee (in sample)"]
    passes = [per[U]["passes"] for U in levels]
    xx = np.geomspace(min(passes), max(passes), 60)
    for j, (ru, sc) in enumerate(zip(rules, out_rules)):
        if cat[j] is None:
            continue
        ys = []
        for pz in xx:
            U = 125952 / pz
            L = float(np.interp(math.log(pz), [math.log(per[u]["passes"]) for u in sorted(per, reverse=True)],
                                [per[u]["best_loss"] for u in sorted(per, reverse=True)]))
            ys.append(ru["f"](U, L))
        b.plot(xx, ys, "--" if j == 6 else "-", color=cat[j], lw=1.4 if j == 6 else 1.6,
               label=f"{short[j]}: +{sc['mean_excess']:.3f}")
    bx = [per[U]["passes"] for U in levels]
    by = [per[U]["best_B"] for U in levels]
    edge = [per[U]["edge"] for U in levels]
    b.scatter([x for x, e in zip(bx, edge) if not e], [y for y, e in zip(by, edge) if not e], s=30, color="#0b0b0b", zorder=5, label="measured best batch")
    if any(edge):
        b.scatter([x for x, e in zip(bx, edge) if e], [y for y, e in zip(by, edge) if e], s=30, facecolor="white", edgecolor="#0b0b0b", zorder=5, label="best at grid edge")
    b.set_xscale("log"); b.set_yscale("log", base=2)
    b.set_xticks([1, 2, 3, 4, 6, 8, 12]); b.set_xticklabels(["1", "2", "3", "4", "6", "8", "12"])
    b.set_yticks([2, 4, 8, 16, 32, 64]); b.set_yticklabels(["2", "4", "8", "16", "32", "64"])
    b.set_ylim(1.5, 90)
    b.set_xlabel("passes over the unique text")
    b.set_ylabel("best batch (sequences)")
    b.text(0.02, 0.97, "(b)", transform=b.transAxes, fontsize=8, va="top", fontweight="bold")
    b.legend(fontsize=5.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=0.7, handlelength=1.4)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.76, wspace=0.25)
    fig.savefig(os.path.join(ROOT, "figs/fig1_main.png"), dpi=200)
    open(os.path.join(ROOT, "figs/fig1_main.custom"), "w").write("written by analysis/batch_analysis.py\n")

    # Figure 2: (a) best learning rate against passes, one line per batch; (b) memorisation gap at the best rate
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
    org = ["#f6c9b0", "#f3a37d", "#eb6834", "#d95926", "#b4441a", "#7f2d0f"]
    for i, B in enumerate((2, 4, 8, 16, 32, 64)):
        us = [U for U in sorted(per, reverse=True) if (U, B) in cell]
        if len(us) < 2:
            continue
        a.plot([TOK / U for U in us], [cell[(U, B)]["lr"] for U in us], "-o", color=org[i], lw=2, ms=4, label=f"batch {B}")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xticks([1, 2, 3, 4, 6, 8, 12]); a.set_xticklabels(["1", "2", "3", "4", "6", "8", "12"])
    a.set_xlabel("passes over the unique text"); a.set_ylabel("best learning rate")
    a.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower left")
    a.text(0.98, 0.97, "(a)", transform=a.transAxes, fontsize=8, va="top", ha="right", fontweight="bold")
    for i, U in enumerate(levels):
        c = seq[min(i * len(seq) // len(levels), len(seq) - 1)]
        bs = per[U]["batches"]
        b.plot(bs, [cell[(U, B)]["gap"] for B in bs], "-o", color=c, lw=2, ms=4, label=f"{per[U]['passes']:.0f}x")
    b.set_xscale("log", base=2); b.set_xticks([2, 4, 8, 16, 32, 64]); b.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    b.set_xlabel("batch (sequences)"); b.set_ylabel("validation minus trained-text loss")
    b.legend(fontsize=5.5, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0.06, 1.0), title="passes", title_fontsize=5.5)
    b.set_ylim(0, 2.9)
    b.text(0.02, 0.97, "(b)", transform=b.transAxes, fontsize=8, va="top", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figs/fig2_gap.png"), dpi=200)


if __name__ == "__main__":
    main()
