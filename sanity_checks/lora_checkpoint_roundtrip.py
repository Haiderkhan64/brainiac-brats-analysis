# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B7 - checkpoint round trip for LoRA (adapters + decoder)
set_seed(0)
m1 = setup_strategy("lora").to(dev)
with torch.no_grad():                                      # make the adapters non-trivial so the test means something
    for n, p in m1.named_parameters():
        if "lora_B" in n: p.add_(0.01 * torch.randn_like(p))
state = {n: p.detach().cpu().clone() for n, p in m1.named_parameters() if p.requires_grad}
x = torch.from_numpy(Xva[:2]).to(dev).float().unsqueeze(1)
m1.eval()
with torch.no_grad(): o1 = forward_logits(m1, x).float()
del m1; gc.collect(); torch.cuda.empty_cache()
m2 = setup_strategy("lora").to(dev); load_trainable(m2, state); m2.eval()
with torch.no_grad(): o2 = forward_logits(m2, x).float()
diff = float((o1 - o2).abs().max())
print("max abs diff after reload:", diff)
assert diff < 1e-3, "reloaded LoRA model differs from the saved one"
del m2; gc.collect(); torch.cuda.empty_cache()
