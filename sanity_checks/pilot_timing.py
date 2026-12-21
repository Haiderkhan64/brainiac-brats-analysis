# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B6 - pilot: seconds per iteration and peak memory on THIS GPU for each strategy
assert dev.type == "cuda", "switch the accelerator to a GPU first"
idx = make_subset(split["train"], "10%", 0)
rows = []
for st in ["frozen", "lora", "full"]:
    set_seed(0); m = setup_strategy(st).to(dev)
    torch.cuda.reset_peak_memory_stats()
    _, _, secs, _ = fit(m, idx, Xg, Yg, iters=25, lr=LR, seed=0, log_every=25)
    spi = secs / 25
    rows.append((st, spi, torch.cuda.max_memory_allocated() / 1e9))
    print(f"{st:7s} {spi:.3f} s/iter (includes warm-up)  peak {rows[-1][2]:.2f} GB")
    del m; gc.collect(); torch.cuda.empty_cache()
for st, spi, _ in rows:
    print(f"{st:7s} projected: 100% run {spi*ITERS['100%']/3600:.2f} h | 10% run {spi*ITERS['10%']/3600:.2f} h  (+ validation time)")
