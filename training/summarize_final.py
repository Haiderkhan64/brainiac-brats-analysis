# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C6 - summary: mean +- std over seeds, HD95 median, and PAIRED bootstrap vs frozen (same test cases in every run)
import pandas as pd
rs = [json.loads(l) for l in open(f"{WORK}/results_{FT}.jsonl")]
R = {r["name"]: r for r in rs}
rows = []
for r in rs:
    row = {"strategy": r["strategy"], "data": r["spec"], "seed": r["seed"], "val": r["best_val_dice"], "h": r["train_seconds"] / 3600}
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        row[f"{nm}_dice"] = r[k]["dice_mean"]; row[f"{nm}_hd95_med"] = float(np.median(r[k]["hd95_list"]))
        row[f"{nm}_hd95_capped"] = r[k]["hd95_capped"]; row[f"{nm}_ece"] = r[k]["ece"]; row[f"{nm}_brier_fg"] = r[k]["brier_fg"]
    rows.append(row)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
cols = [c for c in df.columns if c.endswith(("_dice", "_hd95_med", "_hd95_capped", "_ece", "_brier_fg"))]
print(df.groupby(["data", "strategy"])[cols].agg(["mean", "std"]).round(4))
print("seeds per condition:\n", df.groupby(["data", "strategy"]).size().unstack())

def paired(st, ref, sp, key, seeds=(0, 1, 2), n=5000):
    ds = [np.array(R[f"{st}_{sp}_s{s}"][key]["dice_list"]) - np.array(R[f"{ref}_{sp}_s{s}"][key]["dice_list"])
          for s in seeds if f"{st}_{sp}_s{s}" in R and f"{ref}_{sp}_s{s}" in R]
    if not ds:
        return None
    d = np.mean(ds, axis=0); rng = np.random.RandomState(0)
    return round(float(d.mean()), 4), np.percentile([rng.choice(d, len(d)).mean() for _ in range(n)], [2.5, 97.5]).round(4).tolist(), len(ds)
print("\npaired Dice difference vs frozen: (mean, 95% CI over cases, n_seeds)")
for sp in ["100%", "10%"]:
    for st in ["lora", "full", "rand_frozen", "rand_full"]:
        for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
            print(f"{sp:5s} {st:12s} {nm:7s}", paired(st, "frozen", sp, k))
df.to_csv(f"{WORK}/results_final.csv", index=False)
