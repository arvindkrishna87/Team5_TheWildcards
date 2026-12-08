#!/usr/bin/env python3
"""P4 vs P3, case by case (D13; EXPLORATORY: P3 used different outer folds and 895 fewer embeddings).
Writes ../runs/p3_diff.txt. Read-only: uses only finished prediction files.
Usage: python p3_diff.py
"""
import os
import pandas as pd
from scipy.stats import binomtest

P = os.path.expanduser("~/STAT390_coder")
OUT = os.path.join(P, "presentation4/runs/p3_diff.txt")
p3 = pd.read_csv(f"{P}/presentation3/runs/full_40trials/results/pooled_predictions.csv").set_index("case_id")
r = {n: pd.read_csv(f"{P}/presentation4/runs/{d}/results/pooled_predictions.csv").set_index("case_id")
     for n, d in [("128", "embed128_40trials"), ("512", "embed512_40trials")]}
lines = ["EXPLORATORY comparison with P3 (different outer folds and 895 fewer embeddings in P3; not a controlled test)",
         f"P3 cases: {len(p3)}  same case set as P4: {set(p3.index) == set(r['128'].index)}"]
p3c = p3.pred == p3.label
lines.append(f"P3 refit (old folds): {p3c.sum()}/99 wrong={sorted(p3.index[~p3c])}")
for n in r:
    for col, lab in [("pred_own_mean", "ensemble"), ("pred_refit", "refit")]:
        c = (r[n][col] == r[n].true_label).reindex(p3.index)
        a, b = int((c & ~p3c).sum()), int((~c & p3c).sum())
        p = binomtest(a, a + b).pvalue if a + b else 1.0
        lines.append(f"{n} {lab}: {c.sum()}/99 wrong={sorted(c.index[~c])}  fixed vs P3={a} newly wrong={b}  exact McNemar p={p:.3f}")
c1 = r["128"].pred_own_mean == r["128"].true_label
c2 = (r["512"].pred_own_mean == r["512"].true_label).reindex(c1.index)
a, b = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
lines.append(f"128 vs 512 ensemble (same folds): {a} vs {b}, exact McNemar p={binomtest(a, a + b).pvalue:.3f}")
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
