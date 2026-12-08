#!/usr/bin/env python3
"""
P4 results (DECISIONS.md D9). Reads finished nested-CV runs and writes, per run:
  results/results_table.csv|.txt   slide 36 table: per-fold x_hat, acc, recalls; pooled; range across folds
  results/pooled_predictions.csv   every case once: refit and ensemble probabilities/predictions
  results/plots/outer_<G>_*.png    slide 36: per member train/val loss per update and per epoch,
                                   averaged probability vs true label (5 sets)
and, when given --compare, a case-by-case comparison of predictions between rules/runs.

Primary rule = "own_mean" (D4, D6): own-best-epoch members, mean probability > 0.5.
Nothing here feeds back into training or selection; it only reads saved outputs.

Usage:
  python summ_runs.py ../runs/embed128_40trials
  python summ_runs.py ../runs/embed128_40trials ../runs/embed512_40trials --compare
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUPS = ("A", "B", "C", "D", "E")
RULES = ("own_mean", "refit", "own_vote", "shared_mean", "shared_vote")
RULE_LABEL = {
    "own_mean": "Ensemble (primary: own epoch, mean prob)",
    "refit": "Refit (one model)",
    "own_vote": "Ensemble, majority vote",
    "shared_mean": "Ensemble, shared epoch, mean prob",
    "shared_vote": "Ensemble, shared epoch, vote",
}
PARAMS = ("learning_rate", "weight_decay", "classifier_dropout", "projector_dropout", "entropy_lambda")
COLORS = {"B": "#4C3A8F", "C": "#2A9D8F", "D": "#E76F51", "E": "#8A8A8A", "A": "#D4A017"}


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "accuracy": float((y == p).mean()),
        "benign_recall": float((p[y == 0] == 0).mean()) if (y == 0).any() else float("nan"),
        "high_grade_recall": float((p[y == 1] == 1).mean()) if (y == 1).any() else float("nan"),
        "n": int(len(y)),
        "n_correct": int((y == p).sum()),
    }


def load_run(run_dir):
    folds, tables = {}, []
    for g in GROUPS:
        d = os.path.join(run_dir, f"outer_{g}")
        bp = os.path.join(d, "best_params.json")
        if not os.path.isfile(bp):
            print(f"[warn] {run_dir}: outer {g} not finished")
            continue
        with open(bp) as fh:
            rec = json.load(fh)
        t = pd.read_csv(os.path.join(d, "ensemble_predictions.csv"))
        t.insert(0, "outer_fold", g)
        folds[g] = rec
        tables.append(t)
    if not tables:
        raise SystemExit(f"No finished folds in {run_dir}")
    return folds, pd.concat(tables, ignore_index=True)


def fmt_hp(h):
    return (f"lr={h['learning_rate']:.2e}, wd={h['weight_decay']:.2e}, "
            f"cls_do={h['classifier_dropout']:.3f}, proj_do={h['projector_dropout']:.3f}, "
            f"ent={h['entropy_lambda']:.2e}")


def results_table(folds, pooled, out_dir):
    rows = []
    for g, rec in folds.items():
        sub = pooled[pooled.outer_fold == g]
        for rule in RULES:
            m = metrics(sub.true_label, sub[f"pred_{rule}"])
            rows.append({"outer_fold": g, "rule": rule, **m,
                         **{k: rec["hparams"][k] for k in PARAMS},
                         "shared_epoch": rec["selected_epochs"],
                         "own_epochs": " ".join(f"{mm['val_group']}:{mm['own_epoch']}" for mm in rec["ensemble"]["members"]),
                         "widened": rec["widened"], "still_on_edge": rec["still_on_expandable_edge"]})
    per = pd.DataFrame(rows)
    pooled_rows = []
    for rule in RULES:
        m = metrics(pooled.true_label, pooled[f"pred_{rule}"])
        f = per[per.rule == rule]
        pooled_rows.append({"outer_fold": "pooled", "rule": rule, **m,
                            **{f"{k}_range": f"{f[k].min():.3f}-{f[k].max():.3f}"
                               for k in ("accuracy", "benign_recall", "high_grade_recall")}})
    table = pd.concat([per, pd.DataFrame(pooled_rows)], ignore_index=True)
    table.to_csv(os.path.join(out_dir, "results_table.csv"), index=False)

    lines = []
    for rule in RULES:
        lines.append(f"\n=== {RULE_LABEL[rule]} ===")
        lines.append(f"{'fold':6}{'acc':>8}{'benign':>8}{'HG':>8}  correct")
        for g in folds:
            r = per[(per.outer_fold == g) & (per.rule == rule)].iloc[0]
            lines.append(f"{g:6}{r.accuracy:8.3f}{r.benign_recall:8.3f}{r.high_grade_recall:8.3f}  {r.n_correct}/{r.n}")
        p = [x for x in pooled_rows if x["rule"] == rule][0]
        lines.append(f"{'pooled':6}{p['accuracy']:8.3f}{p['benign_recall']:8.3f}{p['high_grade_recall']:8.3f}  "
                     f"{p['n_correct']}/{p['n']}   ranges acc {p['accuracy_range']}, "
                     f"benign {p['benign_recall_range']}, HG {p['high_grade_recall_range']}")
    lines.append("\n=== Selected configuration per outer fold ===")
    for g, rec in folds.items():
        e = rec["ensemble"]
        lines.append(f"{g}: {fmt_hp(rec['hparams'])}; shared epoch {rec['selected_epochs']}; own epochs "
                     + ", ".join(f"{m['val_group']}={m['own_epoch']}" for m in e["members"])
                     + f"; trial {e['trial_number']}; widened={rec['widened']}; on edge={rec['still_on_expandable_edge']}")
        for note in rec.get("final_edge_notes", []):
            lines.append(f"     edge note: {note}")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "results_table.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


def fold_plots(run_dir, g, rec, pooled, plot_dir):
    study = "study_widened" if rec["widened"] else "study"
    trial = rec["ensemble"]["trial_number"]
    curves = np.load(os.path.join(run_dir, f"outer_{g}", study, "curves", f"trial_{trial:04d}.npz"))
    members = rec["ensemble"]["members"]
    shared = rec["selected_epochs"]
    edim = rec.get("embed_dim", "?")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    ax = axes[0]
    for m in members:
        v = m["val_group"]
        u = curves[f"train_updates_{v}"]
        w = max(1, len(u) // 60)
        smooth = np.convolve(u, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(len(smooth)) + w, smooth, color=COLORS[v], lw=1.2, label=f"member val={v}")
    ax.set(title=f"Train loss per update (moving avg, w={w})", xlabel="update (one case)", ylabel="weighted CE − λH")
    ax.legend(fontsize=8)

    ax = axes[1]
    for m in members:
        v = m["val_group"]
        tr, va = curves[f"train_epochs_{v}"], curves[f"val_epochs_{v}"]
        ep = np.arange(1, len(tr) + 1)
        ax.plot(ep, tr, color=COLORS[v], ls="--", lw=1.2)
        ax.plot(ep, va, color=COLORS[v], lw=1.8, label=f"val={v} (own epoch {m['own_epoch']})")
        ax.plot(m["own_epoch"], va[m["own_epoch"] - 1], "o", color=COLORS[v], ms=7, mec="black")
    ax.axvline(shared, color="black", ls=":", lw=1, label=f"shared epoch {shared}")
    ax.set(title="Per epoch: train (dashed) and balanced val (solid)", xlabel="epoch", ylabel="loss")
    ax.legend(fontsize=7)

    ax = axes[2]
    sub = pooled[pooled.outer_fold == g]
    rng = np.random.default_rng(0)
    for label, name in ((0, "benign"), (1, "high-grade")):
        s = sub[sub.true_label == label]
        x = label + rng.uniform(-0.12, 0.12, len(s))
        wrong = s.pred_own_mean != s.true_label
        ax.scatter(x[~wrong.values], s.p_own_mean[~wrong], color="#4C3A8F", s=30, label="correct" if label == 0 else None)
        ax.scatter(x[wrong.values], s.p_own_mean[wrong], color="#E63946", s=45, marker="X",
                   label="wrong" if label == 0 else None)
        for xi, (_, r) in zip(x[wrong.values], s[wrong].iterrows()):
            ax.annotate(str(int(r.case_id)), (xi, r.p_own_mean), fontsize=7, xytext=(4, 0), textcoords="offset points")
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set(xticks=[0, 1], xticklabels=["benign", "high-grade"], ylim=(-0.03, 1.03),
           title="Averaged P(high-grade) vs true label", ylabel="mean of 4 members")
    ax.legend(fontsize=8)
    m = metrics(sub.true_label, sub.pred_own_mean)
    fig.suptitle(f"Outer fold {g} (embed {edim}): ensemble acc {m['accuracy']:.3f}, "
                 f"benign {m['benign_recall']:.3f}, HG {m['high_grade_recall']:.3f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, f"outer_{g}_ensemble.png"), dpi=150)
    plt.close(fig)


def prob_col(rule):
    """Probability column behind a rule (vote rules show the mean they tie-break with)."""
    return "p_refit" if rule == "refit" else "p_" + rule.split("_")[0] + "_mean"


def compare_rules(pooled, a, b, label_a, label_b):
    changed = pooled[pooled["pred_" + a] != pooled["pred_" + b]]
    lines = [f"\n--- {label_a} vs {label_b}: {len(changed)} case(s) changed class ---"]
    for _, r in changed.iterrows():
        before_ok = r["pred_" + a] == r.true_label
        truth = "HG" if r.true_label else "benign"
        verdict = "right -> WRONG" if before_ok else "wrong -> RIGHT"
        lines.append(f"case {int(r.case_id):>3} (fold {r.outer_fold}, true {truth}): "
                     f"{label_a} p={r[prob_col(a)]:.3f} -> {label_b} p={r[prob_col(b)]:.3f}: {verdict}")
    # Calibration-style summary (slide 42): ensembles are expected to be less extreme.
    for rule in (a, b):
        p = pooled[prob_col(rule)]
        lines.append(f"{rule}: mean |p-0.5| = {np.abs(p - 0.5).mean():.3f}, "
                     f"Brier = {((p - pooled.true_label) ** 2).mean():.4f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    loaded = {}
    for run in args.runs:
        out = os.path.join(run, "results")
        plots = os.path.join(out, "plots")
        os.makedirs(plots, exist_ok=True)
        folds, pooled = load_run(run)
        pooled.to_csv(os.path.join(out, "pooled_predictions.csv"), index=False)
        print(f"\n##### {run}")
        results_table(folds, pooled, out)
        for g, rec in folds.items():
            fold_plots(run, g, rec, pooled, plots)
        lines = compare_rules(pooled, "refit", "own_mean", "refit", "ensemble")
        with open(os.path.join(out, "refit_vs_ensemble.txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        loaded[run] = pooled
    if args.compare and len(loaded) == 2:
        (ra, pa), (rb, pb) = loaded.items()
        m = pa.merge(pb, on=["case_id", "true_label"], suffixes=("_a", "_b"))
        lines = [f"Case-by-case, primary ensemble: A={ra}  B={rb}"]
        for _, r in m[m.pred_own_mean_a != m.pred_own_mean_b].iterrows():
            ok_a = r.pred_own_mean_a == r.true_label
            lines.append(f"case {int(r.case_id):>3} (true {'HG' if r.true_label else 'benign'}): "
                         f"A p={r.p_own_mean_a:.3f} {'right' if ok_a else 'wrong'} | "
                         f"B p={r.p_own_mean_b:.3f} {'wrong' if ok_a else 'right'}")
        both_wrong = m[(m.pred_own_mean_a != m.true_label) & (m.pred_own_mean_b != m.true_label)]
        lines.append(f"wrong in both: {sorted(both_wrong.case_id.astype(int).tolist())}")
        a_ok, b_ok = m.pred_own_mean_a == m.true_label, m.pred_own_mean_b == m.true_label
        lines.append(f"discordant: A right/B wrong={int((a_ok & ~b_ok).sum())}, A wrong/B right={int((~a_ok & b_ok).sum())}")
        text = "\n".join(lines)
        print("\n" + text)
        with open(os.path.join(os.path.dirname(ra.rstrip('/')), "compare_runs.txt"), "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
