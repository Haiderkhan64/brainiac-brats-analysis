# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C2 - patches: per-group learning rate in fit(), random-init encoder baselines, run counters (run once)
CUR = {"mult": 1.0}                    # encoder LR = head LR * CUR["mult"]

def fit(model, idx, X, Y, iters, lr, seed, val_fn=None, val_every=VAL_EVERY, log_every=100):
    head = [p for n, p in model.named_parameters() if p.requires_grad and group(n) == "head"]
    enc = [p for n, p in model.named_parameters() if p.requires_grad and group(n) != "head"]
    params = head + enc
    groups = [{"params": head, "lr": lr}] + ([{"params": enc, "lr": lr * CUR["mult"]}] if enc else [])
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=WD)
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
            hist.append((it, float(loss.detach()), v))
            print(f"  it {it}/{iters}  loss {float(loss.detach()):.4f}" + (f"  val dice {v:.4f}" if v is not None else "") + f"  {time.time()-t0:.0f}s", flush=True)
    return best_state, hist, time.time() - t0, best

def reinit_encoder(model):
    """Random re-initialisation of the used ViT (unetr.vit): same architecture, no pretraining."""
    vit = model.unetr.vit
    for mod in vit.modules():
        if mod is not vit and hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    for n, p in vit.named_parameters():
        if "position_embeddings" in n or "cls_token" in n:
            torch.nn.init.trunc_normal_(p, std=0.02)

if "_orig_setup" not in globals():     # guard: running this stage twice must not recurse
    _orig_setup = setup_strategy

def setup_strategy(strategy, rank=8, alpha=16):
    if strategy in ("rand_frozen", "rand_full"):
        model = _orig_setup("frozen")                       # head trainable, encoder frozen
        reinit_encoder(model)
        if strategy == "rand_full":                         # UNETR trained from random init
            for n, p in model.named_parameters():
                if group(n) == "enc":
                    p.requires_grad = True
        return model
    return _orig_setup(strategy, rank, alpha)
print("patched: per-group LR, rand_frozen / rand_full strategies")
