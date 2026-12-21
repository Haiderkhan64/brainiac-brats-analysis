# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# D2 - summary: data-scaling table, pretraining effect per seed, figure
import pandas as pd, matplotlib.pyplot as plt
def rd(tag): return [json.loads(l) for l in open(f"{WORK}/results_{tag}.jsonl")]
runs = rd("final") + rd(FS)
rows = []
for r in runs:
    st = "rand_full_tuned" if r["name"].startswith("rfT_") else r["strategy"]
    sp = r["spec"]; n = {"100%": 876, "10%": 88}.get(sp, None) or int(sp)
    rows.append({"strategy": st, "n": n, "seed": r["seed"], "GLI": r["test"]["dice_mean"], "PEDs": r["ped"]["dice_mean"], "Africa": r["afr"]["dice_mean"],
                 "GLI_hd95": float(np.median(r["test"]["hd95_list"]))})
d = pd.DataFrame(rows)
order = ["frozen", "lora", "full", "rand_frozen", "rand_full", "rand_full_tuned"]
for m in ["GLI", "PEDs", "Africa"]:
    t = d.groupby(["n", "strategy"])[m].agg(["mean", "std"]).round(4).unstack("strategy")
    print(f"\n=== {m} Dice: mean / std over seeds ==="); print(t.reindex(columns=order, level=1))

# pretraining effect per seed (same seed => same training subset): pretrained - random-init
print("\nPretraining effect, per seed (GLI Dice): frozen - rand_frozen | full - rand_full_tuned")
for n in sorted(d.n.unique()):
    for a, b in [("frozen", "rand_frozen"), ("full", "rand_full_tuned")]:
        A = d[(d.n == n) & (d.strategy == a)].set_index("seed")["GLI"]; B = d[(d.n == n) & (d.strategy == b)].set_index("seed")["GLI"]
        diff = (A - B).dropna()
        if len(diff): print(f"n={n:4d} {a:7s}-{b:15s} per-seed {diff.round(4).tolist()} mean {diff.mean():+.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, m in zip(ax, ["GLI", "PEDs", "Africa"]):
    for st in order:
        g = d[d.strategy == st].groupby("n")[m].agg(["mean", "std"]).dropna(subset=["mean"])
        if len(g): a.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=st)
    a.set_xscale("log"); a.set_xlabel("training cases"); a.set_ylabel(f"{m} Dice"); a.set_title(m)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{WORK}/data_scaling.png", dpi=200)
d.to_csv(f"{WORK}/results_fewshot_summary.csv", index=False)


from scipy import stats
def paired_test(a, b, n, m="GLI"):
    A = d[(d.n==n)&(d.strategy==a)].set_index("seed")[m]
    B = d[(d.n==n)&(d.strategy==b)].set_index("seed")[m]
    x = (A-B).dropna().values
    t = stats.ttest_1samp(x, 0)
    ci = stats.t.interval(0.95, len(x)-1, x.mean(), stats.sem(x))
    return round(x.mean(),4), [round(c,4) for c in ci], round(t.pvalue,3), len(x)

for m in ["GLI","PEDs","Africa"]:
    for n in sorted(d.n.unique()):
        for a,b in [("frozen","rand_frozen"),("full","rand_full_tuned")]:
            if ((d.n==n)&(d.strategy==b)).any():
                print(m, n, a, "-", b, paired_test(a,b,n,m))
