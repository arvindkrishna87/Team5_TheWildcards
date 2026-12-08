"""P4 audit (D14): re-derives every saved number from the raw run files. Read-only."""
import json, os, sys, numpy as np, pandas as pd, torch, optuna
from scipy.stats import binomtest
optuna.logging.set_verbosity(optuna.logging.WARNING)
P = os.path.expanduser("~/STAT390_coder/presentation4")
G = np.load(f"{P}/code/nested_groups.npz"); groups = {k[-1]: set(int(c) for c in G[k]) for k in G.files}
lab = pd.read_csv(f"{P}/code/extra_benign_case_grade_match.csv").set_index("Case")["Class"]
binary = lambda c: 0 if lab[c] == 1 else 1
fails = []
def check(ok, msg):
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok: fails.append(msg)
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(accuracy=(y == p).mean(), benign_recall=(p[y == 0] == 0).mean(), high_grade_recall=(p[y == 1] == 1).mean())

for run, dim in [("embed128_40trials", 128), ("embed512_40trials", 512)]:
    R = f"{P}/runs/{run}"; pooled = []
    print(f"\n######## {run}")
    for g in "ABCDE":
        print(f"--- outer {g}")
        o = f"{R}/outer_{g}"; b = json.load(open(f"{o}/best_params.json"))
        sdir = f"{o}/study_widened" if b["widened"] else f"{o}/study"
        name = f"nested_outer_{g}" + ("_widened" if b["widened"] else "")
        st = optuna.load_study(study_name=name, storage=f"sqlite:///{sdir}/optuna.db")
        comp = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        check(len(comp) == 40 and len(st.trials) == 40, f"40 trials complete in chosen study ({len(comp)}/{len(st.trials)})")
        if b["widened"]:
            st0 = optuna.load_study(study_name=f"nested_outer_{g}", storage=f"sqlite:///{o}/study/optuna.db")
            check(len([t for t in st0.trials if t.state.name == "COMPLETE"]) == 40, "original study also has 40 complete trials")
            print(f"       (original best {st0.best_value:.4f}, widened best {st.best_value:.4f}; base code uses widened)")
        best = st.best_trial
        check(b["hparams"] == {k: v for k, v in b["hparams"].items()} and int(b["selected_epochs"]) == best.user_attrs["selected_epochs"], "best_params epoch = Optuna best trial epoch")
        check(abs(b["mean_val_at_selected"] - best.value) < 1e-12, "best_params score = Optuna best value")
        check(b["embed_dim"] == dim, f"embed_dim recorded = {dim}")
        mfiles = os.listdir(f"{sdir}/members")
        check(mfiles == [f"trial_{best.number:04d}.pt"], f"exactly one member file and it is the best trial {best.number} ({mfiles})")
        m = torch.load(f"{sdir}/members/{mfiles[0]}", map_location="cpu")
        check(m["trial_number"] == best.number == b["ensemble"]["trial_number"], "member file / ensemble trial number match")
        check(abs(m["mean_val_at_shared"] - best.value) < 1e-12, "member file score = best value")
        check(m["embed_dim"] == dim, "member file embed_dim")
        check(all(abs(m["hparams"][k] - b["hparams"][k]) < 1e-15 for k in b["hparams"]), "member hparams = selected hparams")
        cur = np.load(f"{sdir}/curves/trial_{best.number:04d}.npz")
        mc = cur["mean_curve"]; se = int(np.argmin(mc)) + 1
        check(se == b["selected_epochs"] == int(cur["selected_epochs"][0]), f"shared epoch {se} = argmin of mean val curve")
        others = set("ABCDE") - {g}
        check({mm["val_group"] for mm in m["members"]} == others, "4 members, one per non-test group")
        for mm in m["members"]:
            v = mm["val_group"]; vc = cur[f"val_epochs_{v}"]
            ok = (set(mm["train_groups"]) == others - {v}) and g not in mm["train_groups"]
            check(ok, f"member val={v}: trained on {''.join(mm['train_groups'])}, test group {g} not used")
            check(int(np.argmin(vc)) + 1 == mm["own_epoch"] and abs(vc.min() - mm["own_val_loss"]) < 1e-12 and mm["own_epoch"] <= len(vc),
                  f"member val={v}: own epoch {mm['own_epoch']} = argmin of its val curve (of {len(vc)} epochs)")
            check(mm["shared_epoch"] == se, f"member val={v}: shared epoch {mm['shared_epoch']}")
            check(mm["own_state"]["patch_projector.0.weight"].shape == (dim, 1536), f"member val={v}: projector is 1536->{dim}")
            if mm["own_epoch"] == mm["shared_epoch"]:
                same = all(torch.equal(mm["own_state"][k], mm["shared_state"][k]) for k in mm["own_state"])
                check(same, f"member val={v}: own==shared epoch so weights identical")
            else:
                diff = any(not torch.equal(mm["own_state"][k], mm["shared_state"][k]) for k in mm["own_state"])
                check(diff, f"member val={v}: own!=shared epoch so weights differ (snapshot is a real copy)")
        e = pd.read_csv(f"{o}/ensemble_predictions.csv"); r = pd.read_csv(f"{o}/predictions.csv")
        check(set(e.case_id) == groups[g] and len(e) == len(groups[g]), f"test cases = group {g} exactly ({len(e)})")
        check(all(e.true_label == [binary(c) for c in e.case_id]), "true labels match CSV (class 1 benign, 3/4 HG)")
        rr = r.set_index("case_id").loc[e.case_id]
        check(np.allclose(e.p_refit, rr.prob_high_grade) and all(e.pred_refit.values == rr.predicted_label.values), "refit columns = predictions.csv")
        for var in ("own", "shared"):
            cols = [f"p_{var}_{x}" for x in sorted(others)]
            mean = e[cols].mean(axis=1)
            check(np.allclose(mean, e[f"p_{var}_mean"]), f"{var}: p_mean = mean of 4 member probs")
            check(all(e[f"pred_{var}_mean"] == (mean > 0.5).astype(int)), f"{var}: pred = mean > 0.5")
            votes = (e[cols] > 0.5).sum(axis=1); exp = np.where(votes > 2, 1, np.where(votes < 2, 0, (mean > 0.5).astype(int)))
            check(all(e[f"pred_{var}_vote"] == exp), f"{var}: vote rule (ties by mean)")
            if var == "shared" and any(mm["own_epoch"] == mm["shared_epoch"] for mm in m["members"]):
                for mm in m["members"]:
                    if mm["own_epoch"] == mm["shared_epoch"]:
                        v = mm["val_group"]; check(np.allclose(e[f"p_own_{v}"], e[f"p_shared_{v}"]), f"member {v}: same epoch -> same test probs")
        for rule in ["refit", "own_mean", "own_vote", "shared_mean", "shared_vote"]:
            mt = metrics(e.true_label, e[f"pred_{rule}"]); sv = b["ensemble"]["metrics"][rule]
            check(all(abs(mt[k] - sv[k]) < 1e-12 for k in mt), f"metrics {rule} recomputed = saved ({mt['accuracy']:.3f})")
        check(abs(b["metrics"]["accuracy"] - metrics(e.true_label, e.pred_refit)["accuracy"]) < 1e-12, "refit metrics in best_params agree")
        check(b["test_group_loaded_after_refit"] == 1, "test group loaded only after refit")
        e["outer_fold"] = g; pooled.append(e)
    pool = pd.concat(pooled)
    check(len(pool) == 99 and pool.case_id.is_unique, "pooled: 99 cases, each once")
    saved = pd.read_csv(f"{R}/results/pooled_predictions.csv")
    check(np.allclose(saved.sort_values("case_id").p_own_mean.values, pool.sort_values("case_id").p_own_mean.values), "results/pooled_predictions.csv = concatenated fold files")
    tab = pd.read_csv(f"{R}/results/results_table.csv"); print("       results_table.csv columns:", list(tab.columns)[:8])
    for rule in ["own_mean", "refit"]:
        mt = metrics(pool.true_label, pool[f"pred_{rule}"]); print(f"       pooled {rule}: acc {mt['accuracy']:.4f} benign {mt['benign_recall']:.4f} HG {mt['high_grade_recall']:.4f} ({int((pool.true_label==pool[f'pred_{rule}']).sum())}/99)")
    for c in ["p_refit", "p_own_mean"]:
        print(f"       {c}: mean|p-0.5| {np.abs(pool[c]-0.5).mean():.4f}  Brier {((pool[c]-pool.true_label)**2).mean():.4f}")
    globals()[run] = pool.set_index("case_id")

a, bb = globals()["embed128_40trials"], globals()["embed512_40trials"].loc[globals()["embed128_40trials"].index]
c1, c2 = a.pred_own_mean == a.true_label, bb.pred_own_mean == bb.true_label
n1, n2 = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
print(f"\n128 vs 512 ensemble discordant {n1} vs {n2}, exact McNemar p = {binomtest(n1, n1+n2).pvalue:.3f}")
print("\nRESULT:", "ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILURES"); [print("  ", f) for f in fails]
