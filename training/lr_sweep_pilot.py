# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B9 - PER-STRATEGY learning-rate sweep on the 10% setting (GLI validation Dice only; same grid and budget for every method)
import pandas as pd
SWEEP_LRS = [1e-5, 3e-5, 1e-4, 3e-4]
for lr in SWEEP_LRS:
    for st in ["frozen", "lora", "full"]:
        train_run(f"sweep_{st}_{lr:g}", st, "10%", seed=0, lr=lr, iters=1000, tag="sweep", final_eval=False, keep_ckpt=False, val_every=250)
sw = pd.DataFrame([json.loads(l) for l in open(f"{WORK}/results_sweep.jsonl")])
tab = sw.pivot(index="lr", columns="strategy", values="best_val_dice")
print(tab.round(4))
LR_BY = {st: float(tab[st].idxmax()) for st in ["frozen", "lora", "full"]}
json.dump(LR_BY, open(f"{WORK}/lr_by.json", "w"))
print("chosen lr per strategy:", LR_BY)
for st, lr in LR_BY.items():
    if lr in (min(SWEEP_LRS), max(SWEEP_LRS)):
        print(f"WARNING: {st} picked an edge of the grid ({lr:g}); extend SWEEP_LRS before trusting it")
