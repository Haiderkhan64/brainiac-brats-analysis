# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# C1 - are the encoder weights really BrainIAC's?  (about 1 min)
def load_ckpt_sd():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    return ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

def match_report(model, grp, sd):
    keys = list(sd.keys()); n_ok = n_tot = 0; bad = []
    for n, p in model.named_parameters():
        if group(n) != grp or "lora_" in n:
            continue
        short = n.split("vit.", 1)[1]                      # e.g. blocks.0.attn.qkv.weight
        n_tot += 1
        cand = [k for k in keys if k.endswith(short) and tuple(sd[k].shape) == tuple(p.shape)]
        if any(torch.allclose(sd[k].float().cpu(), p.detach().float().cpu(), atol=1e-6) for k in cand):
            n_ok += 1
        else:
            bad.append((n, len(cand)))
    print(f"{grp:10s}: {n_ok}/{n_tot} tensors identical to a checkpoint tensor", "| first mismatches:", bad[:3])
    return n_ok, n_tot

_sd = load_ckpt_sd()
print("checkpoint keys (first 5):", list(_sd.keys())[:5], "| n =", len(_sd))
_m = ViTUNETRSegmentationModel(CKPT)
match_report(_m, "enc", _sd)          # the encoder that is actually used: expect ~all tensors identical
match_report(_m, "unused_vit", _sd)   # the second copy
del _m; gc.collect()
