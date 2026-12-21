# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B8 - overfit test on 4 real training cases (loss should fall, Dice should approach 1)
set_seed(0)
idx4 = make_subset(split["train"], 4, 0)
m = setup_strategy("lora").to(dev)
val4 = lambda mm: float(np.mean(evaluate(mm, Xg[idx4], Yg[idx4])["dice_list"]))
_, hist, secs, best = fit(m, idx4, Xg, Yg, iters=300, lr=3e-4, seed=0, val_fn=val4, val_every=100)
print("best Dice on the 4 training cases: %.3f  (want > 0.9)" % best)
del m; gc.collect(); torch.cuda.empty_cache()
