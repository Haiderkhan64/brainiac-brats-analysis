# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B10 - experiment grid (resumable: finished runs are skipped, so re-run this stage after a restart)
GRID_1 = [(f"{st}_{sp}_s0", st, sp, 0) for sp in ["100%", "10%"] for st in ["frozen", "lora", "full"]]
GRID_2 = [(f"{st}_10%_s{s}", st, "10%", s) for s in [1, 2] for st in ["frozen", "lora", "full"]]
GRID_3 = [(f"{st}_{sp}_s0", st, sp, 0) for sp in ["25%", 5, 1] for st in ["frozen", "lora", "full"]]   # optional extras (small budgets: 300 iters)
for (name, st, sp, sd) in GRID_1:        # switch to GRID_1 + GRID_2 once the first stage looks right
    train_run(name, st, sp, sd)
