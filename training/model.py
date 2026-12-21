# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

# B3 - model, strategies, ENFORCED parameter-count and forward-path checks
sys.path.append(f"{S}/BrainIAC/code/src")
from segmentation_model import ViTUNETRSegmentationModel

def forward_logits(model, x):
    out = model(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.shape[1] == 2:                          # 2-channel head -> single binary logit
        out = out[:, 1:] - out[:, :1]
    assert out.shape[1] == 1 and out.shape[2:] == x.shape[2:], out.shape
    return out

def group(name):
    n = name.replace("base_model.model.", "", 1)
    if n.startswith("unetr.vit."): return "enc"          # the encoder that is actually used (verified below)
    if n.startswith("vit."): return "unused_vit"         # the second copy
    return "head"

def setup_strategy(strategy, rank=8, alpha=16):
    model = ViTUNETRSegmentationModel(CKPT)
    for p in model.parameters():
        p.requires_grad = False
    if strategy == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0,
                         target_modules=r".*unetr\.vit\.blocks\.\d+\.attn\.(qkv|out_proj)")
        model = get_peft_model(model, cfg)
        for p in model.parameters():
            p.requires_grad = False
    for n, p in model.named_parameters():
        g = group(n)
        if g == "head": p.requires_grad = True
        elif strategy == "full" and g == "enc": p.requires_grad = True
        elif strategy == "lora" and "lora_" in n: p.requires_grad = True
    return model

def count_trainable(model):
    named = list(model.named_parameters())
    return {"trainable": sum(p.numel() for n, p in named if p.requires_grad),
            "lora": sum(p.numel() for n, p in named if "lora_" in n),
            "encoder_trainable": sum(p.numel() for n, p in named if p.requires_grad and group(n) in ("enc", "unused_vit") and "lora_" not in n),
            "enc_total": sum(p.numel() for n, p in named if group(n) == "enc" and "lora_" not in n),
            "unused_trainable": sum(p.numel() for n, p in named if p.requires_grad and group(n) == "unused_vit"),
            "total": sum(p.numel() for n, p in named)}

def check_forward_path():
    """Confirms which ViT is really called in the forward pass (the whole comparison depends on it)."""
    m = ViTUNETRSegmentationModel(CKPT).eval()
    called = {"top": 0, "unetr": 0}
    if hasattr(m, "vit"):
        m.vit.register_forward_hook(lambda *a: called.__setitem__("top", called["top"] + 1))
    m.unetr.vit.register_forward_hook(lambda *a: called.__setitem__("unetr", called["unetr"] + 1))
    with torch.no_grad():
        forward_logits(m, torch.zeros(1, 1, SIZE, SIZE, SIZE))
    assert called["unetr"] >= 1 and called["top"] == 0, f"forward path differs from assumption: {called}"
    print("forward path OK:", called)
    del m

def check_counts():
    for st in ["frozen", "lora", "full"]:
        m = setup_strategy(st); c = count_trainable(m); print(f"{st:7s}", c)
        assert c["unused_trainable"] == 0, "unused ViT copy must stay frozen"
        if st == "frozen":
            assert c["trainable"] == EXPECTED["frozen"] and c["encoder_trainable"] == 0, c
        if st == "lora":
            assert c["trainable"] == EXPECTED["lora"] and c["lora"] == LORA_PARAMS and c["encoder_trainable"] == 0, c
        if st == "full":
            assert c["encoder_trainable"] == c["enc_total"] and c["trainable"] == EXPECTED["frozen"] + c["enc_total"], c
        del m
    gc.collect(); print("parameter-count assertions passed")

check_forward_path()
check_counts()
