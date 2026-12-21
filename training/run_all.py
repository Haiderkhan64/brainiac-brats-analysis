# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C5 - final grid: 5 strategies x {10%, 100%} x 3 seeds (resumable; re-run this stage after a restart)
#      about 50 min for the 10% runs, about 2.5 h for the 100% runs; ordered so the cheap, most informative runs come first
if "HEAD_LR" not in globals():
    _v = json.load(open(f"{WORK}/lr_v2.json")); HEAD_LR, ENC_MULT_BY = _v["HEAD_LR"], _v["ENC_MULT_BY"]
FT = "final"
STRATS = ["frozen", "lora", "full", "rand_frozen", "rand_full"]
ORDER = ([(st, "10%", s) for s in (0, 1, 2) for st in STRATS]
         + [(st, "100%", 0) for st in STRATS]
         + [(st, "100%", s) for s in (1, 2) for st in STRATS])
for st, sp, sd in ORDER:
    CUR["mult"] = ENC_MULT_BY.get(st, 1.0)
    train_run(f"{st}_{sp}_s{sd}", st, sp, sd, lr=HEAD_LR, tag=FT, keep_ckpt=st in ("frozen", "lora"))


# D1 - few-shot data-scaling + fair rand_full control (resumable)
if "HEAD_LR" not in globals():
    _v = json.load(open(f"{WORK}/lr_v2.json")); HEAD_LR, ENC_MULT_BY = _v["HEAD_LR"], _v["ENC_MULT_BY"]
FS = "fewshot"
STRATS = ["frozen", "lora", "full", "rand_frozen", "rand_full"]
FEW = [5, 20]                                   # number of training cases (int spec -> make_subset takes that many)

# Part 1: few-shot grid, same 2000-iter budget as the 10% runs
for n in FEW:
    for sd in (0, 1, 2):
        for st in STRATS:
            CUR["mult"] = ENC_MULT_BY["full"] if st == "rand_full" else ENC_MULT_BY.get(st, 1.0)   # rand_full now gets the SAME multiplier as full
            train_run(f"{st}_n{n}_s{sd}", st, n, sd, lr=HEAD_LR, iters=2000, tag=FS, keep_ckpt=False, val_every=250)

# Part 2: corrected rand_full at 10% and 100% (same multiplier as pretrained full)
for sp in ["10%", "100%"]:
    for sd in (0, 1, 2):
        CUR["mult"] = ENC_MULT_BY["full"]
        train_run(f"rfT_{sp}_s{sd}", "rand_full", sp, sd, lr=HEAD_LR, iters=iters_for(sp), tag=FS, keep_ckpt=False, val_every=250 if sp != "100%" else VAL_EVERY)
