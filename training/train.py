# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B5 - training loop and one full run
from monai.losses import DiceLoss
dice_loss = DiceLoss(sigmoid=True)
bce = torch.nn.BCEWithLogitsLoss()
def loss_fn(lg, y): return dice_loss(lg, y) + bce(lg, y)

def fit(model, idx, X, Y, iters, lr, seed, val_fn=None, val_every=VAL_EVERY, log_every=100):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WD)
    warm = max(1, int(0.05 * iters))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, iters - warm))))
    dt, use_scaler = amp_cfg()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng = np.random.RandomState(seed)
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    for it in range(1, iters + 1):
        model.train()
        b = np.sort(rng.choice(idx, BS, replace=len(idx) < BS))
        x = torch.from_numpy(X[b]).to(dev).float().unsqueeze(1)
        y = torch.from_numpy(Y[b]).to(dev).float().unsqueeze(1)
        x, y = augment(x, y)
        with torch.autocast("cuda", dtype=dt, enabled=dev.type == "cuda"):
            lg = forward_logits(model, x)
        loss = loss_fn(lg.float(), y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at iter {it}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        v = None
        if val_fn is not None and (it % val_every == 0 or it == iters):
            v = val_fn(model)
            if v > best:
                best = v
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        if it % log_every == 0 or v is not None:
            hist.append((it, float(loss), v))
            print(f"  it {it}/{iters}  loss {float(loss):.4f}" + (f"  val dice {v:.4f}" if v is not None else "") + f"  {time.time()-t0:.0f}s", flush=True)
    return best_state, hist, time.time() - t0, best

def load_trainable(model, state):
    """Strict version of load_state_dict(strict=False): nothing unexpected, nothing trainable missing."""
    res = model.load_state_dict(state, strict=False)
    tr = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    assert not (tr & set(res.missing_keys)), sorted(tr & set(res.missing_keys))[:5]
    assert tr == set(state), "saved state and trainable set differ"

def done_names(tag):
    fn = f"{WORK}/results_{tag}.jsonl"
    return {json.loads(l)["name"] for l in open(fn)} if os.path.exists(fn) else set()

def train_run(name, strategy, spec, seed, lr=None, iters=None, rank=8, tag="main", final_eval=True, keep_ckpt=True, val_every=VAL_EVERY):
    if name in done_names(tag):
        print("skip (done):", name); return
    lr, iters = lr or LR_BY.get(strategy, LR), iters or iters_for(spec)
    print(f"=== {name}: {strategy} data={spec} seed={seed} lr={lr:g} iters={iters}")
    set_seed(seed)
    model = setup_strategy(strategy, rank).to(dev)
    c = count_trainable(model)
    idx = make_subset(split["train"], spec, seed)               # subset depends on the run seed
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
    val_fn = lambda m: float(np.mean(evaluate(m, Xva, Yva)["dice_list"]))      # GLI validation only
    best_state, hist, secs, best_val = fit(model, idx, Xg, Yg, iters, lr, seed, val_fn, val_every=val_every)
    load_trainable(model, best_state)
    res = {"name": name, "strategy": strategy, "spec": str(spec), "seed": seed, "lr": lr, "iters": iters, "rank": rank,
           "n_train": int(len(idx)), "epochs": iters * BS / len(idx), "trainable": c["trainable"], "train_seconds": secs,
           "best_val_dice": best_val, "peak_gb": (torch.cuda.max_memory_allocated() / 1e9) if dev.type == "cuda" else None,
           "precision": str(amp_cfg()[0])}
    if final_eval:                                              # reported, never used for selection
        res["test"] = evaluate(model, Xte, Yte, Vte, full=True)
        res["ped"] = evaluate(model, Xp, Yp, Vp, full=True)
        res["afr"] = evaluate(model, Xa, Ya, Va, full=True)
        print(f"  test dice {res['test']['dice_mean']:.4f} | PEDs {res['ped']['dice_mean']:.4f} | Africa {res['afr']['dice_mean']:.4f}")
    if keep_ckpt and strategy != "full":           # trainable weights only; full fine-tuning checkpoints are large
        os.makedirs(f"{WORK}/ckpt", exist_ok=True)
        torch.save(best_state, f"{WORK}/ckpt/{name}.pt")
    with open(f"{WORK}/results_{tag}.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    del model, best_state; gc.collect()
    if dev.type == "cuda": torch.cuda.empty_cache()
