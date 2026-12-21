# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C4 - two-stage LR search on the 10% setting (GLI validation only): head LR first, then encoder multiplier  (about 15 min)
SW = "sweep2"
def sw_rows():
    fn = f"{WORK}/results_{SW}.jsonl"
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []

HEAD_LRS = [3e-4, 1e-3, 3e-3]
for lr in HEAD_LRS:                                          # stage 1: frozen = the shared head only
    CUR["mult"] = 1.0
    train_run(f"s1_frozen_{lr:g}", "frozen", "10%", 0, lr=lr, iters=1000, tag=SW, final_eval=False, keep_ckpt=False, val_every=250)
s1 = [r for r in sw_rows() if r["name"].startswith("s1_")]
HEAD_LR = max(s1, key=lambda r: r["best_val_dice"])["lr"]
print("stage 1 ->", {r["lr"]: round(r["best_val_dice"], 4) for r in s1}, "| HEAD_LR =", HEAD_LR)
if HEAD_LR == max(HEAD_LRS):
    print("WARNING: head LR at the top edge of the grid - extend HEAD_LRS")

MULTS = {"lora": [0.3, 1, 3, 10], "full": [0.03, 0.1, 0.3, 1]}   # same number of values for both
for st, ms in MULTS.items():                                 # stage 2: encoder-side multiplier
    for mu in ms:
        CUR["mult"] = mu
        train_run(f"s2_{st}_m{mu:g}", st, "10%", 0, lr=HEAD_LR, iters=1000, tag=SW, final_eval=False, keep_ckpt=False, val_every=250)
ENC_MULT_BY = {}
for st, ms in MULTS.items():
    rr = [r for r in sw_rows() if r["name"].startswith(f"s2_{st}_m")]
    best = max(rr, key=lambda r: r["best_val_dice"])
    ENC_MULT_BY[st] = float(best["name"].split("_m")[1])
    print(st, {r["name"].split("_m")[1]: round(r["best_val_dice"], 4) for r in rr}, "->", ENC_MULT_BY[st])
    if ENC_MULT_BY[st] in (min(ms), max(ms)):
        print(f"WARNING: {st} multiplier at the edge of its grid - extend MULTS")
json.dump({"HEAD_LR": HEAD_LR, "ENC_MULT_BY": ENC_MULT_BY}, open(f"{WORK}/lr_v2.json", "w"))
