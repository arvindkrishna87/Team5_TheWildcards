#!/usr/bin/env python3
"""Slide-ready figures for Presentation 4 (Coders: 128-length embedding + 4-model ensemble). DECISIONS.md D15.

Same look as the P3 figures (presentation3/make_slide_figures.py): Poppins font, Lucas's Google Slides table
colours, no slide titles inside table/diagram images (his slides carry the titles), transparent backgrounds
for tables and diagrams. PNG only: Lucas places them on the team Google Slides and adds the code-link footnotes there.

Reads only finished outputs (runs/*/outer_*/, runs/*/results/, P3 pooled predictions). Retrains and rescores
nothing. Asserts the headline numbers equal DECISIONS.md D13 / audit D14 before drawing.

Writes to runs/slides/:
  1_what_changed.png              P3 pipeline vs P4 pipeline (512 -> 128, refit -> 4-model ensemble)
  2_results_table.png             128 ensemble: x-hat, accuracy, benign recall, HG recall per fold + pooled + range
  3_fold_<G>_ensemble.png  (x5)   the 5 plot sets of slide 36 (members' loss per update, per epoch; mean prob vs label)
  3_all_folds_ensemble.png        the same 5 sets stacked on one image (backup/appendix)
  4_comparison_table.png          P3 vs P4 512 vs P4 128, refit vs ensemble, same 99 cases
  5_refit_vs_ensemble.png         how individual predictions moved from refit to ensemble (both runs)
  6_every_case_split.png          128 ensemble probability for every case, benign | high-grade

Usage:  python figs_p4.py   (conda env /projects/e32998/env)
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

P = os.path.expanduser("~/STAT390_coder/presentation4")
RUNS = {"128": os.path.join(P, "runs/embed128_40trials"), "512": os.path.join(P, "runs/embed512_40trials")}
P3_PRED = os.path.expanduser("~/STAT390_coder/presentation3/runs/full_40trials/results/pooled_predictions.csv")
OUT = os.path.join(P, "runs/slides")
GROUPS = ["A", "B", "C", "D", "E"]

# P3 palette and Lucas's Google Slides table colours (P3 D18 v3)
FONT_DIR = os.path.expanduser("~/STAT390_coder/presentation3/fonts")
HEADC, CELL, HILITE, POOLED, BLUEC = "#f1f0ed", "#e8ebf4", "#ef8a80", "#f7efe8", "#3b7fe0"
TXT, TXT2, MUTED, GRID = "#1f1f1f", "#4a4a4a", "#8a8984", "#e6e5e0"
TRAIN, VAL, ORANGE, GOOD = "#1baf7a", "#7a5bd1", "#eb6834", "#2a78d6"
MEMBER = {"A": "#d4a017", "B": "#4c3a8f", "C": "#2a9d8f", "D": "#e76f51", "E": "#6b6b6b"}

for f in os.listdir(FONT_DIR):
    if f.endswith(".ttf"):
        font_manager.fontManager.addfont(os.path.join(FONT_DIR, f))
plt.rcParams.update({
    "font.family": ["Poppins", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": TXT2,
    "text.color": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


# ------------------------------------------------------------------ data
def load(run):
    R = RUNS[run]
    recs, tabs = {}, []
    for g in GROUPS:
        o = os.path.join(R, f"outer_{g}")
        recs[g] = json.load(open(os.path.join(o, "best_params.json")))
        t = pd.read_csv(os.path.join(o, "ensemble_predictions.csv"))
        t["outer_fold"] = g
        tabs.append(t)
    return recs, pd.concat(tabs, ignore_index=True)


def curves(run, g, rec):
    sdir = "study_widened" if rec["widened"] else "study"
    n = rec["ensemble"]["trial_number"]
    return np.load(os.path.join(RUNS[run], f"outer_{g}", sdir, "curves", f"trial_{n:04d}.npz"))


def m(y, p):
    y, p = np.asarray(y), np.asarray(p)
    b, h = y == 0, y == 1
    return dict(acc=(y == p).mean(), ben=(p[b] == 0).mean(), hg=(p[h] == 1).mean(),
                acc_k=f"{int((y == p).sum())}/{len(y)}", ben_k=f"{int((p[b] == 0).sum())}/{int(b.sum())}",
                hg_k=f"{int((p[h] == 1).sum())}/{int(h.sum())}")


def sci(v):
    if v == 0:
        return "0 (off)"
    e = int(np.floor(np.log10(v)))
    if round(v / 10 ** e, 1) >= 10:
        e += 1
    if e == 0:
        return f"{v:.1f}"
    return f"{v / 10 ** e:.1f}×10{str(e).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def table_canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def cell(ax, x, y, w, h, text, fc, fs=14, bold=False, color=TXT, ha="center"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="white", lw=2.5))
    tx = x + w / 2 if ha == "center" else x + 0.2
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, weight="bold" if bold else "normal",
            color=color, linespacing=1.15)


# ------------------------------------------------------------------ 1. what changed
def what_changed():
    fig, ax = table_canvas(16, 7.2)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=2,
                                                            mutation_scale=18))

    # left: P3 / baseline
    cell(ax, 0.3, 6.25, 7.3, 0.8, "P3 (and our 512 baseline rerun)", HEADC, fs=17, bold=True, ha="left")
    ax.text(0.5, 5.75, "Each patch: 1536 UNI2 numbers → projected to 512", fontsize=14, color=TXT2, va="center")
    for i, g in enumerate(["B", "C", "D", "E"]):
        cell(ax, 0.5 + i * 0.9, 4.35, 0.85, 0.75, g, CELL, fs=16)
    ax.text(4.3, 4.72, "inner search picks x̂\n(4 models per trial)", fontsize=13, color=TXT2, va="center")
    arrow(2.2, 4.25, 2.2, 3.45)
    cell(ax, 0.5, 2.6, 3.55, 0.8, "1 refit model on B–E", CELL, fs=15, bold=True)
    arrow(2.2, 2.5, 2.2, 1.75)
    cell(ax, 1.8, 0.9, 0.8, 0.8, "A", HILITE, fs=18, bold=True)
    ax.text(2.85, 1.3, "test once", fontsize=14, color=TXT2, va="center")

    # right: P4
    cell(ax, 8.4, 6.25, 7.3, 0.8, "P4 (this presentation)", HEADC, fs=17, bold=True, ha="left")
    ax.text(8.6, 5.75, "Each patch: 1536 UNI2 numbers → projected to 128", fontsize=14, color=TXT, va="center",
            weight="bold")
    ax.text(8.6, 5.25, "→ smaller model, so every outer fold is retuned", fontsize=13, color=TXT2, va="center")
    groups = ["B", "C", "D", "E"]
    for r, v in enumerate(groups):
        y = 4.55 - r * 0.5
        for c, g in enumerate(groups):
            val = g == v
            cell(ax, 8.6 + c * 0.6, y, 0.6, 0.5, g, BLUEC if val else CELL, fs=11, bold=val,
                 color="white" if val else TXT)
        ax.text(11.1, y + 0.25, f"model {r + 1}, kept at its own best epoch", fontsize=12, color=TXT2, va="center")
    ax.text(8.6, 2.35, "No refit: the 4 inner models of x̂ are saved and reused", fontsize=13, color=TXT2,
            va="center")
    arrow(10.0, 2.1, 10.0, 1.75)
    cell(ax, 8.6, 0.9, 2.8, 0.8, "average P(high-grade)", CELL, fs=14, bold=True)
    arrow(11.5, 1.3, 12.0, 1.3)
    cell(ax, 12.1, 0.9, 0.8, 0.8, "A", HILITE, fs=18, bold=True)
    ax.text(13.1, 1.3, "> 0.5 → high-grade\ntest once", fontsize=13, color=TXT2, va="center")
    ax.plot([8.0, 8.0], [0.6, 7.05], color=GRID, lw=2)
    fig.savefig(os.path.join(OUT, "1_what_changed.png"), dpi=200, transparent=True)
    plt.close(fig)


# ------------------------------------------------------------------ 2. results table (128 ensemble)
def results_table(recs, pool):
    fig, ax = table_canvas(16, 6.2)
    cols = [("Outer\ntest group", 1.7), ("Learning\nrate", 1.55), ("Weight\ndecay", 1.55), ("Entropy\nweight λ", 1.55),
            ("Classifier\ndropout", 1.35), ("Projector\ndropout", 1.35), ("Accuracy", 2.25), ("Benign\nrecall", 2.25),
            ("High-grade\nrecall", 2.25)]
    x0, top, rh = 0.15, 6.05, 0.62
    xs = np.cumsum([x0] + [w for _, w in cols])
    for (name, w), x in zip(cols, xs):
        cell(ax, x, top - 0.95, w, 0.95, name, HEADC, fs=13.5, bold=True)
    y = top - 0.95
    per = []
    for g in GROUPS:
        y -= rh
        sub = pool[pool.outer_fold == g]
        mm = m(sub.true_label, sub.pred_own_mean)
        per.append(mm)
        hp = recs[g]["hparams"]
        vals = [f"Group {g}", sci(hp["learning_rate"]), sci(hp["weight_decay"]), sci(hp["entropy_lambda"]),
                f"{hp['classifier_dropout']:.2f}", f"{hp['projector_dropout']:.2f}",
                f"{mm['acc']:.3f} ({mm['acc_k']})", f"{mm['ben']:.3f} ({mm['ben_k']})", f"{mm['hg']:.3f} ({mm['hg_k']})"]
        for (name, w), x, v in zip(cols, xs, vals):
            cell(ax, x, y, w, rh, v, CELL, fs=13)
    y -= rh
    mm = m(pool.true_label, pool.pred_own_mean)
    cell(ax, xs[0], y, sum(w for _, w in cols[:6]), rh, "All 99 cases (pooled)", POOLED, fs=14, bold=True)
    for k, (key, kk) in enumerate([("acc", "acc_k"), ("ben", "ben_k"), ("hg", "hg_k")]):
        cell(ax, xs[6 + k], y, cols[6 + k][1], rh, f"{mm[key]:.3f} ({mm[kk]})", POOLED, fs=14, bold=True)
    y -= rh
    cell(ax, xs[0], y, sum(w for _, w in cols[:6]), rh, "Range across the 5 groups", "white", fs=13, color=TXT2)
    for k, key in enumerate(["acc", "ben", "hg"]):
        v = [p[key] for p in per]
        cell(ax, xs[6 + k], y, cols[6 + k][1], rh, f"{min(v):.3f} – {max(v):.3f}", "white", fs=13, color=TXT2)
    ax.text(x0, 0.32, "x̂ = best trial on inner validation loss only (groups C and E: from the 40-trial rerun after the learning-rate "
                      "range was widened). Prediction = mean of the 4 inner models' P(high-grade) > 0.5.",
            fontsize=11.5, color=TXT2, va="center")
    fig.savefig(os.path.join(OUT, "2_results_table.png"), dpi=200, transparent=True)
    plt.close(fig)


# ------------------------------------------------------------------ 3. five plot sets
def fold_axes(axs, run, g, rec, pool, k=20):
    z = curves(run, g, rec)
    members = rec["ensemble"]["members"]
    shared = int(rec["selected_epochs"])
    a1, a2, a3 = axs
    for mem in members:
        v, c = mem["val_group"], MEMBER[mem["val_group"]]
        up = z[f"train_updates_{v}"]
        a1.plot(np.arange(k, len(up) + 1), np.convolve(up, np.ones(k) / k, mode="valid"), color=c, lw=1.3,
                label=f"model validated on {v}")
        ep = np.arange(1, len(z[f"val_epochs_{v}"]) + 1)
        a2.plot(ep, z[f"train_epochs_{v}"], color=c, lw=1.2, ls="--", alpha=0.8)
        a2.plot(ep, z[f"val_epochs_{v}"], color=c, lw=2)
        oe = mem["own_epoch"]
        a2.scatter([oe], [z[f"val_epochs_{v}"][oe - 1]], s=80, color=c, edgecolor=TXT, zorder=5, lw=1.2)
    a2.axvline(shared, color=MUTED, ls=":", lw=1.5)
    a1.set_xlabel("Gradient update (one case)")
    a1.set_ylabel("Train loss (20-update mean)")
    a1.set_ylim(0, None)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Loss")
    a2.set_ylim(0, None)
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.8)
    sub = pool[pool.outer_fold == g].sort_values("case_id")
    rng = np.random.default_rng(0)
    for lab in (0, 1):
        s = sub[sub.true_label == lab]
        x = lab + rng.uniform(-0.18, 0.18, len(s))
        wrong = (s.pred_own_mean != s.true_label).values
        a3.scatter(x[~wrong], s.p_own_mean.values[~wrong], s=55, color=GOOD, zorder=3)
        a3.scatter(x[wrong], s.p_own_mean.values[wrong], s=110, marker="X", color=ORANGE, zorder=4)
        for xi, (cid, p) in zip(x[wrong], zip(s.case_id.values[wrong], s.p_own_mean.values[wrong])):
            left = p > 0.85 and lab == 0  # high-prob benign miss: label on the left, clear of the HG dots
            a3.annotate(f"case {cid}", (xi, p), xytext=(-8 if left else 8, 0), textcoords="offset points", fontsize=11,
                        color=ORANGE, va="center", ha="right" if left else "left", weight="bold")
    a3.axhline(0.5, color=MUTED, ls="--", lw=1.2)
    a3.set_xticks([0, 1], ["Benign", "High-grade"])
    a3.set_xlim(-0.5, 1.6)
    a3.set_ylim(-0.03, 1.03)
    a3.set_ylabel("Mean P(high-grade) of 4 models")
    a3.grid(axis="y", color=GRID, lw=0.8)
    mm = m(sub.true_label, sub.pred_own_mean)
    return mm, shared, members


def legend_handles(members, shared):
    h = [plt.Line2D([], [], color=MEMBER[mm["val_group"]], lw=2.2,
                    label=f"model validated on {mm['val_group']} (own epoch {mm['own_epoch']})") for mm in members]
    h += [plt.Line2D([], [], color=TXT2, lw=1.5, ls="--", label="train loss (dashed)"),
          plt.Line2D([], [], color=TXT2, lw=2, label="balanced validation loss (solid)"),
          plt.Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=TXT, ms=9,
                     label="each model's own best epoch (used)"),
          plt.Line2D([], [], color=MUTED, ls=":", lw=1.5, label=f"shared epoch {shared} (scored the trial)")]
    return h


def fold_plots(recs, pool, run="128"):
    for g in GROUPS:
        fig, axs = plt.subplots(1, 3, figsize=(20, 6.3), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.85]))
        mm, shared, members = fold_axes(axs, run, g, recs[g], pool)
        axs[0].set_title("Train loss per update")
        axs[1].set_title("Train and validation loss per epoch")
        axs[2].set_title("Ensemble probability vs true label")
        fig.suptitle(f"Outer test group {g}:  ensemble accuracy {mm['acc']:.3f} ({mm['acc_k']}),  benign "
                     f"{mm['ben_k']},  high-grade {mm['hg_k']}", x=0.01, ha="left", fontsize=18, weight="bold")
        fig.legend(handles=legend_handles(members, shared), loc="lower center", ncol=4, frameon=False, fontsize=12,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.13, 1, 0.94))
        fig.savefig(os.path.join(OUT, f"3_fold_{g}_ensemble.png"), dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(20, 28), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.85]))
    for row, g in zip(axes, GROUPS):
        mm, shared, members = fold_axes(row, run, g, recs[g], pool)
        row[0].set_title(f"Group {g}: train loss per update")
        row[1].set_title(f"Group {g}: loss per epoch (own epochs " +
                         ", ".join(f"{x['val_group']}={x['own_epoch']}" for x in members) + f"; shared {shared})",
                         fontsize=13)
        row[2].set_title(f"Group {g}: {mm['acc_k']} correct")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_all_folds_ensemble.png"), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 3b. compact: several folds on one slide (D17)
def fold_rows(recs, pool, groups, name, run="128"):
    """One row per outer fold, same 3 panels as the full fold plots, larger text so 2-3 rows fit one slide."""
    with plt.rc_context({"font.size": 15, "axes.titlesize": 16, "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "axes.labelsize": 14}):
        fig, axes = plt.subplots(len(groups), 3, figsize=(15, 2.75 * len(groups) + 1.6),
                                 gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.8]), squeeze=False)
        for r, (row, g) in enumerate(zip(axes, groups)):
            mm, shared, members = fold_axes(row, run, g, recs[g], pool)
            for a in row:
                a.set_title("")
                if r < len(groups) - 1:
                    a.set_xlabel("")
            row[0].set_ylabel("")
            row[1].set_ylabel("")
            row[2].set_ylabel("")
            for t in row[2].texts:
                t.set_fontsize(12)
            row[2].set_xlim(-0.9, 1.95)
            row[0].text(-0.2, 0.5, f"Group {g}\n{mm['acc_k']}", transform=row[0].transAxes, ha="right", va="center",
                        fontsize=17, weight="bold", color=TXT)
            own = ", ".join(str(x["own_epoch"]) for x in members)
            row[1].text(0.98, 0.95, f"own epochs {own}\nshared {shared}", transform=row[1].transAxes, ha="right",
                        va="top", fontsize=12, color=TXT2, bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.3"))
        axes[0, 0].set_title("Train loss per update")
        axes[0, 1].set_title("Loss per epoch")
        axes[0, 2].set_title("Ensemble P(high-grade)")
        h = [plt.Line2D([], [], color=MEMBER[v], lw=2.5, label=f"validated on {v}") for v in GROUPS]
        h += [plt.Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=TXT, ms=10,
                         label="epoch each model uses"),
              plt.Line2D([], [], color=MUTED, ls=":", lw=1.8, label="shared epoch"),
              plt.Line2D([], [], color=TXT2, ls="--", lw=1.6, label="train (dashed)"),
              plt.Line2D([], [], color=TXT2, lw=2.2, label="validation (solid)")]
        fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=12.5, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.6, columnspacing=1.2)
        fig.tight_layout(rect=(0.07, 1.3 / (2.75 * len(groups) + 1.6), 1, 1))
        fig.savefig(os.path.join(OUT, name), dpi=200)
        plt.close(fig)


# ------------------------------------------------------------------ 4. comparison table
def comparison(pools):
    p3 = pd.read_csv(P3_PRED)
    rows = [("P3 (Nov)", "512", "1 refit model", "old folds (seed 436), 895 fewer embeddings", p3.label, p3.pred, False)]
    for run in ("512", "128"):
        pl = pools[run]
        rows.append((f"P4 rerun" if run == "512" else "P4", run, "1 refit model", "instructor folds, all embeddings",
                     pl.true_label, pl.pred_refit, False))
        rows.append((f"P4 rerun" if run == "512" else "P4", run, "4-model ensemble", "instructor folds, all embeddings",
                     pl.true_label, pl.pred_own_mean, run == "128"))
    fig, ax = table_canvas(16, 6.3)
    cols = [("Run", 1.7), ("Embedding\nlength", 1.5), ("Final model", 2.3), ("Data", 4.0), ("Accuracy", 2.1),
            ("Benign\nrecall", 2.1), ("High-grade\nrecall", 2.1)]
    x0, top, rh = 0.1, 6.15, 0.68
    xs = np.cumsum([x0] + [w for _, w in cols])
    for (name, w), x in zip(cols, xs):
        cell(ax, x, top - 0.95, w, 0.95, name, HEADC, fs=13.5, bold=True)
    y = top - 0.95
    for run, dim, model, data, yt, yp, head in rows:
        y -= rh
        mm = m(yt, yp)
        fc = POOLED if head else CELL
        vals = [run, dim, model, data, f"{mm['acc']:.3f} ({mm['acc_k']})", f"{mm['ben']:.3f} ({mm['ben_k']})",
                f"{mm['hg']:.3f} ({mm['hg_k']})"]
        for (name, w), x, v in zip(cols, xs, vals):
            cell(ax, x, y, w, rh, v, fc, fs=12 if name == "Data" else 13, bold=head)
    ax.text(x0, 1.0, "Highlighted row = P4 headline (rule fixed before the runs). Same 99 cases in every row; "
                     "one case = 1 percentage point.", fontsize=11.5, color=TXT2, va="center")
    ax.text(x0, 0.55, "128 vs 512 ensemble: they disagree on 3 cases (1 vs 2), exact McNemar p = 1.0. "
                      "No row differs significantly from another.", fontsize=11.5, color=TXT2, va="center")
    fig.savefig(os.path.join(OUT, "4_comparison_table.png"), dpi=200, transparent=True)
    plt.close(fig)


# ------------------------------------------------------------------ 5. refit -> ensemble
def refit_vs_ensemble(pools):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4))
    for ax, run in zip(axes, ("512", "128")):
        pl = pools[run]
        for lab, mk, name in [(0, "o", "benign"), (1, "^", "high-grade")]:
            s = pl[pl.true_label == lab]
            ax.scatter(s.p_refit, s.p_own_mean, s=45, marker=mk, color=GOOD if lab else TRAIN, alpha=0.75,
                       label=f"true {name}", zorder=3)
        ch = pl[pl.pred_refit != pl.pred_own_mean]
        for _, r in ch.iterrows():
            fixed = r.pred_own_mean == r.true_label
            ax.scatter(r.p_refit, r.p_own_mean, s=230, facecolor="none", edgecolor=TRAIN if fixed else ORANGE, lw=2.2,
                       zorder=4)
            ax.annotate(f"{int(r.case_id)} {'fixed' if fixed else 'broken'}", (r.p_refit, r.p_own_mean),
                        xytext=(10, -4 if fixed else 8), textcoords="offset points", fontsize=11.5,
                        color=TRAIN if fixed else ORANGE, weight="bold")
        ax.axvline(0.5, color=MUTED, ls="--", lw=1)
        ax.axhline(0.5, color=MUTED, ls="--", lw=1)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Refit model: P(high-grade)")
        ax.set_ylabel("Ensemble: mean P(high-grade)")
        a, b = m(pl.true_label, pl.pred_refit), m(pl.true_label, pl.pred_own_mean)
        n_fix = int(((ch.pred_own_mean == ch.true_label)).sum())
        brier = lambda c: ((pl[c] - pl.true_label) ** 2).mean()
        conf = lambda c: (pl[c] - 0.5).abs().mean()
        ax.set_title(f"Embedding {run}: refit {a['acc_k']} → ensemble {b['acc_k']}  "
                     f"({len(ch)} changed: {n_fix} fixed, {len(ch) - n_fix} broken)", fontsize=14)
        ax.text(0.55, 0.44, f"confidence |p − 0.5|: {conf('p_refit'):.3f} → {conf('p_own_mean'):.3f}\n"
                            f"Brier score: {brier('p_refit'):.3f} → {brier('p_own_mean'):.3f} (lower = better)",
                transform=ax.transAxes, fontsize=11.5, va="top", color=TXT2,
                bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.4"))
        ax.grid(color=GRID, lw=0.6)
    axes[1].legend(frameon=False, loc="lower right", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "5_refit_vs_ensemble.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 6. every case
def every_case_split(pool):
    fig, axes = plt.subplots(1, 2, figsize=(16, 10.5))
    for ax, lab, name in [(axes[0], 0, "Benign"), (axes[1], 1, "High-grade")]:
        df = pool[pool.true_label == lab].sort_values("case_id").reset_index(drop=True)
        wrong = (df.pred_own_mean != df.true_label).values
        for i, r in df.iterrows():
            ax.plot([r.true_label, r.p_own_mean], [i, i], color=ORANGE if wrong[i] else MUTED,
                    lw=1.4 if wrong[i] else 0.8, zorder=1)
        ax.scatter(df.true_label, df.index, s=40, color=TRAIN, zorder=2, label="True label")
        ax.scatter(df.p_own_mean, df.index, s=36, color=TXT, marker="x", linewidth=1.2, zorder=3,
                   label="Ensemble mean probability")
        ax.axvline(0.5, color=MUTED, ls="--", lw=1.2, label="0.5 cutoff")
        ax.set_yticks(df.index, [f"{c} ({g})" for c, g in zip(df.case_id, df.outer_fold)],
                      fontsize=9 if lab == 0 else 7.5)
        for t, w in zip(ax.get_yticklabels(), wrong):
            if w:
                t.set_color(ORANGE)
                t.set_fontweight("bold")
        ax.set_ylim(-1, len(df))
        ax.invert_yaxis()
        ax.set_xlim(-0.05, 1.05)
        ax.set_xlabel("Predicted probability of high-grade")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(f"{name}: {int((~wrong).sum())} of {len(df)} correct", fontsize=15)
    axes[0].set_ylabel("Case (outer test group)")
    axes[1].legend(frameon=False, loc="lower left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "6_every_case_split.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    recs, pools = {}, {}
    for run in RUNS:
        recs[run], pools[run] = load(run)
        assert len(pools[run]) == 99 and pools[run].case_id.is_unique
    # guard: numbers must equal DECISIONS.md D13 (verified by audit D14)
    ok = lambda run, col: int((pools[run][col] == pools[run].true_label).sum())
    assert (ok("128", "pred_own_mean"), ok("128", "pred_refit"), ok("512", "pred_own_mean"), ok("512", "pred_refit")) \
        == (94, 94, 95, 91), "numbers differ from D13"
    what_changed()
    results_table(recs["128"], pools["128"])
    fold_plots(recs["128"], pools["128"])
    fold_rows(recs["128"], pools["128"], ["A", "B", "C"], "3_folds_ABC.png")
    fold_rows(recs["128"], pools["128"], ["D", "E"], "3_folds_DE.png")
    comparison(pools)
    refit_vs_ensemble(pools)
    every_case_split(pools["128"])
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
