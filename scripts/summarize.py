"""Summarize the Waterbirds experiment and test both hypotheses.
Safe to run at any time (uses whatever runs have finished):   python summarize.py

Model selection (same rule for every arm): for each run, pick the epoch with the best
worst-group VALIDATION accuracy; for each arm and seed, pick the setting (lr/wd, and lambda
for JTT / matched random) whose selected epoch has the best worst-group validation accuracy.
Only then is the TEST accuracy of that model read off.

Average accuracy is weighted by the training group proportions, as in the JTT paper.
The unweighted average (what the repo logs as avg_acc) is kept in all_runs.csv as
test_avg_unweighted.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/CUB/main"
MARGIN = 3.0          # equivalence margin, percentage points (fixed before running)
GROUPS = {0: "landbird/land", 1: "landbird/water", 2: "waterbird/land", 3: "waterbird/water"}
ACC = [f"avg_acc_group:{g}" for g in GROUPS]
NAMES = {"erm": "ERM", "cb": "Class-balanced ERM", "jtt": "JTT", "mr": "Matched random",
         "cbsub": "Class-balanced ERM, subsampled (exploratory)"}
TRAIN_COUNTS = {"landbird/land": 3498, "landbird/water": 184, "waterbird/land": 56, "waterbird/water": 1057}
SAME_SETTING = "lr1e-05_wd1"   # JTT's setting in the paper (lr 1e-5, wd 1); secondary comparison only


def per_epoch(path):
    df = pd.read_csv(path).groupby("epoch").last()
    accs = {GROUPS[g]: 100 * df[c] for g, c in zip(GROUPS, ACC)}
    weighted = sum(accs[g] * n for g, n in TRAIN_COUNTS.items()) / sum(TRAIN_COUNTS.values())
    return pd.DataFrame({"worst": 100 * df[ACC].min(axis=1), "avg": weighted,
                         "avg_unweighted": 100 * df["avg_acc"], **accs})


def load_runs():
    rows = []
    for done in glob.glob(os.path.join(OUT, "runs", "*", "*", "s*", "DONE")):
        d = os.path.dirname(done)
        arm, cfg, seed = d.split(os.sep)[-3:]
        val = per_epoch(os.path.join(d, "model_outputs", "val.csv"))
        test = per_epoch(os.path.join(d, "model_outputs", "test.csv"))
        ep = int(val["worst"].idxmax())
        rows.append(dict(arm=arm, cfg=cfg, seed=int(seed[1:]), epoch=ep, n_epochs=len(val),
                         val_worst=val.loc[ep, "worst"], test_worst=test.loc[ep, "worst"],
                         test_avg=test.loc[ep, "avg"], test_avg_unweighted=test.loc[ep, "avg_unweighted"],
                         **{f"test_{g}": test.loc[ep, g] for g in GROUPS.values()}, dir=d))
    return pd.DataFrame(rows)


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.1f} ± {x.std(ddof=1):.1f}" if len(x) > 1 else (f"{x[0]:.1f}" if len(x) else "n/a")


def paired_ci(d):
    """Mean and two-sided 90% t-interval of paired differences (the TOST interval at alpha = 0.05)."""
    se = d.std(ddof=1) / np.sqrt(len(d))
    tcrit = stats.t.ppf(0.95, len(d) - 1)
    return d.mean(), d.mean() - tcrit * se, d.mean() + tcrit * se


def jtt_vs_mr_table(w):
    """Per-seed rows plus the CI line for a seed x {jtt, mr} table of worst-group accuracy."""
    d = w.jtt - w.mr
    L = ["| seed | JTT | Matched random | JTT − MR |", "|---|---|---|---|"]
    for s in w.index:
        L.append(f"| {s} | {w.jtt[s]:.1f} | {w.mr[s]:.1f} | {d[s]:+.1f} |")
    ci = None
    if len(d) >= 2:
        ci = paired_ci(d)
        L += ["", f"Mean difference {ci[0]:+.1f} points (SD {d.std(ddof=1):.1f}), 90% CI [{ci[1]:+.1f}, {ci[2]:+.1f}] "
              f"(t-interval, {len(d)} paired seeds; a 90% CI inside ±{MARGIN:g} is the TOST equivalence test at α = 0.05)."]
    else:
        L += ["", "Need at least 2 seeds for the interval."]
    return L, ci


def main():
    runs = load_runs()
    if runs.empty:
        print("No finished runs yet."); return
    runs.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)
    main_runs = runs[runs.arm.isin(NAMES)]
    sel = main_runs.loc[main_runs.groupby(["arm", "seed"])["val_worst"].idxmax()]
    sel.to_csv(os.path.join(OUT, "selected_runs.csv"), index=False)
    L = ["# Waterbirds results", "",
         f"Finished runs: {len(runs)}. Selection: best worst-group validation accuracy "
         "(over epochs and settings), then test accuracy of that model.",
         "Average = test accuracy weighted by training group proportions, as in the paper.", "",
         "## Test accuracy of the selected model per arm (mean ± SD over seeds)", "",
         "| Arm | seeds | Worst-group | Average | Per seed (worst-group) | Selected settings |",
         "|---|---|---|---|---|---|"]
    for arm, name in NAMES.items():
        s = sel[sel.arm == arm].sort_values("seed")
        if s.empty:
            if arm != "cbsub":            # the exploratory arm only appears once it has runs
                L.append(f"| {name} | 0 | | | | |")
            continue
        per = ", ".join(f"s{r.seed}: {r.test_worst:.1f}" for r in s.itertuples())
        cfgs = ", ".join(f"s{r.seed}: {r.cfg} @ep{r.epoch}" for r in s.itertuples())
        L.append(f"| {name} | {len(s)} | {ms(s.test_worst)} | {ms(s.test_avg)} | {per} | {cfgs} |")
    L += ["", "Paper (Table 1, 300 epochs): ERM 72.6 worst / 97.3 avg; JTT 86.7 worst / 93.3 avg.", ""]

    W = sel.pivot(index="seed", columns="arm", values="test_worst")

    # ---- main hypothesis
    L += ["## Main hypothesis: does class balancing close more than half of the ERM→JTT gap?", ""]
    if all(a in W for a in ("erm", "cb", "jtt")):
        w = W[["erm", "cb", "jtt"]].dropna()
        gap = w.jtt - w.erm
        frac = (w.cb - w.erm) / gap
        ratio = (w.cb.mean() - w.erm.mean()) / (w.jtt.mean() - w.erm.mean())
        L.append("| seed | ERM | CB | JTT | JTT−ERM gap | fraction closed |")
        L.append("|---|---|---|---|---|---|")
        for s in w.index:
            L.append(f"| {s} | {w.erm[s]:.1f} | {w.cb[s]:.1f} | {w.jtt[s]:.1f} | {gap[s]:.1f} | {frac[s]:.2f} |")
        L += ["", f"Fraction of gap closed, from the means: **{ratio:.2f}**  (per seed: "
              + ", ".join(f"{f:.2f}" for f in frac) + ")"]
        if (gap <= 2).any():
            L.append("Caution: in some seed JTT is ≤ 2 points above ERM, so that seed's fraction is unstable.")
        if len(w) >= 2 and (frac > 0.5).all() and ratio > 0.5:
            v = "supports H1 (class-balanced ERM closes more than half the gap in every seed)"
        elif len(w) >= 2 and (frac <= 0.5).all() and ratio <= 0.5:
            v = "supports H0 (class-balanced ERM closes at most half the gap in every seed)"
        else:
            v = "too noisy to call at this scale (seeds disagree, or too few seeds)"
        L += [f"Verdict: **{v}**.", ""]
    else:
        L += ["Not enough finished runs yet.", ""]

    # ---- exploratory (added after the main results): class balancing by subsampling
    if "cbsub" in W:
        L += ["## Exploratory: does subsampled class balancing close more than half of the ERM→JTT gap?", "",
              "Added after the main results, to check whether the class-balancing result depends on upsampling. "
              "Same fraction-closed rule as the main hypothesis, but not part of the planned analysis.", ""]
        if all(a in W for a in ("erm", "cbsub", "jtt")):
            w = W[["erm", "cbsub", "jtt"]].dropna()
            gap = w.jtt - w.erm
            frac = (w.cbsub - w.erm) / gap
            ratio = (w.cbsub.mean() - w.erm.mean()) / (w.jtt.mean() - w.erm.mean())
            L.append("| seed | ERM | CB subsampled | JTT | JTT−ERM gap | fraction closed |")
            L.append("|---|---|---|---|---|---|")
            for s_ in w.index:
                L.append(f"| {s_} | {w.erm[s_]:.1f} | {w.cbsub[s_]:.1f} | {w.jtt[s_]:.1f} | {gap[s_]:.1f} | {frac[s_]:.2f} |")
            L += ["", f"Fraction of gap closed, from the means: **{ratio:.2f}**  (per seed: "
                  + ", ".join(f"{f:.2f}" for f in frac) + ")"]
            if len(w) >= 2 and (frac > 0.5).all() and ratio > 0.5:
                v = "closes more than half the gap in every seed"
            elif len(w) >= 2 and (frac <= 0.5).all() and ratio <= 0.5:
                v = "closes at most half the gap in every seed"
            else:
                v = "mixed across seeds, or too few seeds"
            L += [f"Result: **{v}**.", ""]
        else:
            L += ["Not enough finished runs yet.", ""]

    # ---- mechanism hypothesis (equivalence test, paired by seed: same error set)
    L += [f"## Mechanism hypothesis: is JTT within ±{MARGIN:g} points of matched random upweighting?", ""]
    if all(a in W for a in ("jtt", "mr")):
        rows, ci = jtt_vs_mr_table(W[["jtt", "mr"]].dropna())
        L += rows
        if ci:
            _, lo, hi = ci
            if -MARGIN < lo and hi < MARGIN:
                v = f"supports H1 (equivalent: the whole CI is within ±{MARGIN:g})"
            elif lo > MARGIN:
                v = f"supports H0 (JTT beats matched random by more than {MARGIN:g} points)"
            elif hi < -MARGIN:
                v = f"neither: matched random beats JTT by more than {MARGIN:g} points"
            else:
                v = "too noisy to call at this scale (the CI crosses the margin)"
            L += [f"Verdict: **{v}**.", ""]
        else:
            L.append("")
    else:
        L += ["Not enough finished runs yet.", ""]

    # ---- secondary: JTT vs matched random at JTT's own setting (lr 1e-5, wd 1)
    same = runs[runs.arm.isin(["jtt", "mr"]) & runs.cfg.str.startswith(SAME_SETTING + "_")]
    if not same.empty:
        ss = same.loc[same.groupby(["arm", "seed"])["val_worst"].idxmax()]
        ss.to_csv(os.path.join(OUT, "same_setting_runs.csv"), index=False)
        Ws = ss.pivot(index="seed", columns="arm", values="test_worst")
        L += [f"## Secondary: JTT vs matched random at JTT's setting ({SAME_SETTING}; λ and epoch still selected on validation)", ""]
        if all(a in Ws for a in ("jtt", "mr")):
            rows, _ = jtt_vs_mr_table(Ws[["jtt", "mr"]].dropna())
            L += rows + [""]
            for a in ("jtt", "mr"):
                s = ss[ss.arm == a].sort_values("seed")
                L.append(f"{NAMES[a]} at this setting: worst-group {ms(s.test_worst)}, average {ms(s.test_avg)}; selected "
                         + ", ".join(f"s{r.seed}: {r.cfg} @ep{r.epoch}" for r in s.itertuples()) + ".")
            L += ["", "Per-group test accuracy at this setting (mean over seeds):", "",
                  "| Group | JTT | Matched random |", "|---|---|---|"]
            g = ss.groupby("arm")[[f"test_{n}" for n in GROUPS.values()]].mean()
            for n in GROUPS.values():
                L.append(f"| {n} | {g.loc['jtt', f'test_{n}']:.1f} | {g.loc['mr', f'test_{n}']:.1f} |")
            L.append("")
        else:
            L += ["Not enough finished runs yet.", ""]

    # ---- error sets
    p = os.path.join(OUT, "errorset_report.csv")
    if os.path.exists(p):
        e = pd.read_csv(p)
        L += ["## Error sets (identification model at epoch T)", "",
              "Paper Table 3 enrichment: waterbird/land 15.9x, landbird/water 7.0x, waterbird/water 2.4x, landbird/land 0.02x.", "",
              "| lr | wd | seed | size | " + " | ".join(GROUPS.values()) + " |", "|---|---|---|---|" + "---|" * 4]
        for _, r in e.sort_values(["lr", "wd", "seed"]).iterrows():
            cells = [f"{int(r['n_' + g])} ({r['enrich_' + g]:.2f}x)" for g in GROUPS.values()]
            L.append(f"| {r['lr']:g} | {r['wd']:g} | {int(r['seed'])} | {int(r['error_set_size'])} | " + " | ".join(cells) + " |")
        L.append("")

    # ---- replication / epoch-cap check
    rep = runs[runs.arm == "repl"]
    if not rep.empty:
        r = rep.iloc[0]
        val = per_epoch(os.path.join(r.dir, "model_outputs", "val.csv"))
        test = per_epoch(os.path.join(r.dir, "model_outputs", "test.csv"))
        cap = len(runs[runs.arm == "jtt"].n_epochs.unique()) and int(runs[runs.arm == "jtt"].n_epochs.max())
        e_all = int(val.worst.idxmax())
        e_cap = int(val.worst.iloc[:cap].idxmax()) if cap else e_all
        L += ["## Replication run (JTT, lr 1e-5, wd 1, λ 100, seed 0, 300 epochs)", "",
              f"Selected epoch {e_all}: test worst-group {test.worst[e_all]:.1f}, average {test.avg[e_all]:.1f} "
              "(paper: 86.7 / 93.3).",
              f"Best epoch within the first {cap} epochs: {e_cap}: test worst-group {test.worst[e_cap]:.1f}, "
              f"average {test.avg[e_cap]:.1f}.",
              ("The epoch cap did not change the selected model." if e_all < cap else
               f"Validation still improved after epoch {cap}; mention this as a limitation."), ""]

    fails = [f for f in glob.glob(os.path.join(OUT, "runs", "*", "*", "s*", "FAILED"))]
    skips = [f for f in glob.glob(os.path.join(OUT, "runs", "*", "*", "s*", "SKIPPED"))]
    if fails or skips:
        L += ["## Missing runs", ""] + [f"- failed: {os.path.dirname(f)}" for f in fails] \
             + [f"- skipped: {os.path.dirname(f)}" for f in skips] + [""]

    text = "\n".join(L)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT}/summary.md, selected_runs.csv, same_setting_runs.csv, all_runs.csv")


if __name__ == "__main__":
    main()