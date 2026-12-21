# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C3 - does the encoder move?  does random re-init really differ from the checkpoint?  (about 2 min)
def enc_snapshot(m):
    return {n: p.detach().cpu().clone() for n, p in m.named_parameters() if group(n) == "enc" and "lora_" not in n}

idx_chk = make_subset(split["train"], "10%", 0)
for st in ["frozen", "lora", "full"]:
    set_seed(0); m = setup_strategy(st).to(dev); w0 = enc_snapshot(m); CUR["mult"] = 1.0
    fit(m, idx_chk, Xg, Yg, iters=200, lr=3e-4, seed=0, log_every=200)
    w1 = enc_snapshot(m)
    rel = np.array([float((w1[n] - w0[n]).norm() / (w0[n].norm() + 1e-12)) for n in w0])
    lb = [p.abs().mean().item() for n, p in m.named_parameters() if "lora_B" in n]
    print(f"{st:7s} encoder relative change: mean {rel.mean():.2e}  max {rel.max():.2e}",
          "| mean |lora_B|: %.2e" % np.mean(lb) if lb else "")
    del m; gc.collect(); torch.cuda.empty_cache()
print("expect: frozen = 0 and lora base weights = 0 (lora_B > 0); full clearly > 0 (about 1e-3 or more).")

set_seed(0); _r = setup_strategy("rand_frozen")
match_report(_r, "enc", _sd)                                 # expect ~0 identical tensors
del _r; gc.collect()
