# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B11 - summary: mean +- std over seeds, plus bootstrap 95% CIs over cases for every run
import pandas as pd
rs = [json.loads(l) for l in open(f"{WORK}/results_main.jsonl")]
rows = []
for r in rs:
    row = {"strategy": r["strategy"], "data": r["spec"], "seed": r["seed"], "lr": r["lr"], "iters": r["iters"], "epochs": round(r["epochs"], 1),
           "trainable": r["trainable"], "train_h": round(r["train_seconds"] / 3600, 2), "val_dice": round(r["best_val_dice"], 4)}
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        row[f"{nm}_dice"] = r[k]["dice_mean"]; row[f"{nm}_hd95mm"] = r[k]["hd95_mean"]; row[f"{nm}_hd95capped"] = r[k]["hd95_capped"]
        row[f"{nm}_ece"] = r[k]["ece"]; row[f"{nm}_brier"] = r[k]["brier"]; row[f"{nm}_brier_fg"] = r[k]["brier_fg"]
    rows.append(row)
df = pd.DataFrame(rows)
metrics = [c for c in df.columns if c.endswith(("_dice", "_hd95mm", "_ece", "_brier", "_brier_fg"))]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
print(df.groupby(["data", "strategy"])[metrics + ["trainable", "train_h", "epochs"]].agg(["mean", "std"]).round(4))
print("\nNote: runs with different iteration budgets (e.g. 5 and 1 cases) must not be compared directly with the others.")

def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v); rng = np.random.RandomState(seed)
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(n)], [2.5, 97.5])
ci = []
for r in rs:
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        lo, hi = boot_ci(r[k]["dice_list"])
        ci.append({"run": r["name"], "set": nm, "dice": round(r[k]["dice_mean"], 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "n_cases": r[k]["n"]})
print(pd.DataFrame(ci).to_string(index=False))
df.to_csv(f"{WORK}/results_main.csv", index=False)
