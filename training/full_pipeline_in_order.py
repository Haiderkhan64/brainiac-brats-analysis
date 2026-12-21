# Full training pipeline in execution order (all stages in one file). Stages share global state;
# run top to bottom within one Python process. See training/README.md.


# ======== stage A1 ========
# A1 - setup and config
import os, sys, json, glob, io, gzip, time, math, random, zipfile, tarfile, subprocess, collections, gc

# --- PATCH START: Disable PEFT's torchao check to prevent the ImportError ---
os.environ["PEFT_DISABLE_TORCHAO"] = "1"
# --- PATCH END ---

import numpy as np
import monai
import peft

# --- PATCH START: Force internal PEFT checks to return False ---
try:
    import peft.import_utils
    import peft.tuners.lora.torchao
    peft.import_utils.is_torchao_available = lambda: False
    peft.tuners.lora.torchao.is_torchao_available = lambda: False
except ImportError:
    pass
# --- PATCH END ---

# Paths (override with environment variables)
DATA_ROOT = os.environ.get("DATA_ROOT", "./data")
GLI_PARTS = f"{DATA_ROOT}/brats2023-gli-parts"
S = f"{DATA_ROOT}/brats-peds-africa-brainiac"
CKPT = os.environ.get("BRAINIAC_CKPT", f"{S}/BrainIAC/BrainIAC.ckpt")
CACHE_IN = f"{DATA_ROOT}/brats-flair96-cache"
WORK = os.environ.get("WORK_DIR", "./work")
CACHE = f"{WORK}/cache"
os.makedirs(CACHE, exist_ok=True)

SIZE = 96                      # cube side fed to the model
SPLIT_SEED = 42                # case-level split seed (random permutation of case IDs; NOT grouped by patient)
SPLIT = (0.70, 0.10, 0.20)     # train / val / test           
BS = 2                         # batch size (about 4.6 GB of GPU memory)
LR = 1e-4                      # fallback / pilot lr; real values come from the per-strategy sweep (B9)
LR_BY = {"frozen": LR, "lora": LR, "full": LR}
if os.path.exists(f"{WORK}/lr_by.json"):
    LR_BY.update(json.load(open(f"{WORK}/lr_by.json")))
WD = 1e-2
VAL_EVERY = 500
ITERS = {"100%": 6000, "25%": 3000, "10%": 2000}   # same budget for every strategy 
EXPECTED = {"frozen": 4_443_089, "lora": 4_885_457}  # from the parameter-count checks
LORA_PARAMS = 442_368

print(f"setup ok | MONAI: {monai.__version__} | PEFT: {peft.__version__} | LR per strategy: {LR_BY}")

# ======== stage A2 ========
# A2 - preprocessing helpers
import nibabel as nib
import torch, torch.nn.functional as F

def read_nii_bytes(b):
    return nib.Nifti1Image.from_bytes(gzip.decompress(b))

def to_arr(img):
    img = nib.as_closest_canonical(img)          # RAS orientation for every dataset
    return np.asarray(img.dataobj, dtype=np.float32), np.array(img.header.get_zooms()[:3], dtype=np.float32)

def to_cube96(flair, seg, zooms):
    """Brain-bbox crop -> z-score on brain voxels -> pad to cube -> resize to 96^3.
    Label = whole tumour (seg > 0) for every dataset.  Also returns the physical voxel size (mm) of the 96^3 grid,
    so HD95 can be reported in mm.
    NOTE: simplified stand-in for BrainIAC's template registration."""
    tumour = (seg > 0)
    m = (flair > 0) | tumour
    if m.any():
        idx = np.where(m)
        sl = tuple(slice(i.min(), i.max() + 1) for i in idx)
    else:
        sl = tuple(slice(0, s) for s in flair.shape)
    f, t = flair[sl], tumour[sl].astype(np.float32)
    mk = f > 0
    if mk.sum() > 10:
        mu, sd = f[mk].mean(), f[mk].std() + 1e-8
        f = np.where(mk, (f - mu) / sd, 0.0).astype(np.float32)
    side = max(f.shape)
    pad = [((side - s) // 2, side - s - (side - s) // 2) for s in f.shape]
    f, t = np.pad(f, pad), np.pad(t, pad)
    ft = F.interpolate(torch.from_numpy(f)[None, None], size=(SIZE,) * 3, mode="trilinear", align_corners=False)
    tt = F.interpolate(torch.from_numpy(t)[None, None], size=(SIZE,) * 3, mode="nearest")
    vox_mm = (np.asarray(zooms, dtype=np.float32) * side / SIZE).astype(np.float32)
    return ft[0, 0].numpy().astype(np.float16), (tt[0, 0].numpy() > 0.5).astype(np.uint8), vox_mm

def cache_ok(name):
    """A cache counts as done only if ids, arrays and voxel sizes all exist with consistent shapes."""
    try:
        ids = json.load(open(f"{CACHE}/{name}_ids.json"))
        X = np.load(f"{CACHE}/{name}_x.npy", mmap_mode="r"); Y = np.load(f"{CACHE}/{name}_y.npy", mmap_mode="r")
        V = np.load(f"{CACHE}/{name}_vox.npy")
        return (X.shape == (len(ids),) + (SIZE,) * 3 and Y.shape == X.shape and V.shape == (len(ids), 3)
                and bool(np.isfinite(V).all()) and float(np.abs(X[-1]).max()) > 0)
    except Exception:
        return False

def build_cache(name, items, read):
    """items: list of (case_id, flair_ref, seg_ref); read(ref) -> nibabel image."""
    if cache_ok(name):
        print(name, "already cached and consistent"); return
    N = len(items)
    X = np.lib.format.open_memmap(f"{CACHE}/{name}_x.npy", "w+", np.float16, (N, SIZE, SIZE, SIZE))
    Y = np.lib.format.open_memmap(f"{CACHE}/{name}_y.npy", "w+", np.uint8, (N, SIZE, SIZE, SIZE))
    V = np.zeros((N, 3), np.float32)
    t0 = time.time()
    for i, (cid, fr, sr) in enumerate(items):
        fl, z = to_arr(read(fr)); sg, _ = to_arr(read(sr))
        X[i], Y[i], V[i] = to_cube96(fl, sg, z)
        if i % 100 == 0:
            print(f"{name}: {i}/{N}  {time.time()-t0:.0f}s", flush=True)
    X.flush(); Y.flush(); del X, Y
    np.save(f"{CACHE}/{name}_vox.npy", V)
    json.dump({"dataset": name, "n": N, "size": SIZE, "orientation": "RAS (closest canonical)",
               "norm": "z-score over FLAIR>0 voxels after brain-bbox crop", "label": "seg>0 (whole tumour)",
               "vox_mm_min": V.min(0).tolist(), "vox_mm_max": V.max(0).tolist(), "built": time.strftime("%Y-%m-%d %H:%M")},
              open(f"{CACHE}/{name}_manifest.json", "w"), indent=1)
    json.dump([c for c, _, _ in items], open(f"{CACHE}/{name}_ids.json", "w"))   # written last = completion marker
    print(name, "done:", N, "cases in %.0fs" % (time.time() - t0), "| voxel mm range", V.min(0), V.max(0))

# ======== stage A3 ========
# A3 - GLI cache (FLAIR = -t2f), read straight from the zip parts, nothing extracted to disk
class MultiPart(io.RawIOBase):
    def __init__(self, paths):
        self.f = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.total = sum(self.sizes); self.pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.total + off
        return self.pos
    def readinto(self, b):
        if self.pos >= self.total: return 0
        i, start = 0, 0
        while self.pos >= start + self.sizes[i]:
            start += self.sizes[i]; i += 1
        self.f[i].seek(self.pos - start)
        n = self.f[i].readinto(memoryview(b)[: min(len(b), start + self.sizes[i] - self.pos)])
        self.pos += n
        return n
    def close(self):
        for h in self.f: h.close()
        super().close()

parts = sorted(glob.glob(f"{GLI_PARTS}/TrainingData.part_0*"))
zf = zipfile.ZipFile(io.BufferedReader(MultiPart(parts), 1 << 20))
try:
    names = set(zf.namelist())
    gli_items = []
    for n in sorted(names):
        if n.endswith("-t2f.nii.gz"):
            s = n.replace("-t2f.nii.gz", "-seg.nii.gz")
            if s in names:
                gli_items.append((os.path.basename(n)[:-len("-t2f.nii.gz")], n, s))
    print(len(gli_items), "GLI cases with FLAIR + seg")   # expect 1251
    build_cache("gli", gli_items, lambda n: read_nii_bytes(zf.read(n)))
finally:
    zf.close()                                             # also closes the part files

# ======== stage A4 ========
# A4 - PEDs and Africa caches (only cases that have a seg file)
def file_items(sub):
    items = []
    for s in sorted(glob.glob(f"{S}/{sub}/**/*-seg.nii*", recursive=True)):
        f = s.replace("-seg.nii", "-t2f.nii")
        if os.path.exists(f):
            items.append((os.path.basename(s).split("-seg.nii")[0], f, s))
    return items

ped_items, afr_items = file_items("BraTS_PEDs"), file_items("BraTS_Africa")
print(len(ped_items), "PEDs labelled cases |", len(afr_items), "Africa cases")   # expect 99 and 146
build_cache("ped", ped_items, nib.load)
build_cache("afr", afr_items, nib.load)

# ======== stage A5 ========
# A5 - case-level split (saved once; NOT grouped by patient) and a visual sanity check (5 cases per dataset)
def make_split():
    ids = json.load(open(f"{CACHE}/gli_ids.json"))
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(ids))
    n_te, n_va = int(round(SPLIT[2] * len(ids))), int(round(SPLIT[1] * len(ids)))
    sp = {"test": sorted(perm[:n_te].tolist()), "val": sorted(perm[n_te:n_te + n_va].tolist()),
          "train": sorted(perm[n_te + n_va:].tolist()), "seed": SPLIT_SEED, "ids": ids}
    json.dump(sp, open(f"{CACHE}/split.json", "w"))
    return sp

if not os.path.exists(f"{CACHE}/split.json"):
    make_split()
sp = json.load(open(f"{CACHE}/split.json"))
print({k: len(sp[k]) for k in ("train", "val", "test")})
assert not (set(sp["train"]) & set(sp["test"])) and not (set(sp["train"]) & set(sp["val"])) and not (set(sp["val"]) & set(sp["test"]))

import matplotlib.pyplot as plt
fig, ax = plt.subplots(3, 5, figsize=(15, 9))
for r, nm in enumerate(["gli", "ped", "afr"]):
    X = np.load(f"{CACHE}/{nm}_x.npy", mmap_mode="r"); Y = np.load(f"{CACHE}/{nm}_y.npy", mmap_mode="r"); V = np.load(f"{CACHE}/{nm}_vox.npy")
    for c, i in enumerate(np.linspace(0, X.shape[0] - 1, 5).astype(int)):
        k = int(np.argmax(Y[i].sum((0, 1))))                    # axial-ish slice with the most tumour
        ax[r, c].imshow(X[i][:, :, k].T.astype(np.float32), cmap="gray", origin="lower")
        ax[r, c].contour(Y[i][:, :, k].T, levels=[0.5], colors="r", linewidths=0.8)
        ax[r, c].set_title(f"{nm}[{i}] vox {V[i].mean():.2f}mm", fontsize=9); ax[r, c].axis("off")
    print(nm, X.shape, "| tumour fraction %.4f" % Y[:20].mean(), "| voxel mm mean %.2f" % V.mean())
plt.tight_layout(); plt.show()

# ======== stage B1 ========
# B1 - GPU check, restore cache, load arrays
import torch
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if dev.type == "cuda" else "no GPU")

if not os.path.exists(f"{CACHE}/split.json"):
    binp = glob.glob(f"{CACHE_IN}/*.bin")
    assert binp, f"flair96 cache not found: {CACHE_IN}"
    t0 = time.time(); tarfile.open(binp[0]).extractall(CACHE); print("cache restored in %.0fs" % (time.time() - t0))

split = json.load(open(f"{CACHE}/split.json"))
def load(nm):
    return np.load(f"{CACHE}/{nm}_x.npy"), np.load(f"{CACHE}/{nm}_y.npy"), np.load(f"{CACHE}/{nm}_vox.npy")
Xg, Yg, Vg = load("gli"); Xp, Yp, Vp = load("ped"); Xa, Ya, Va = load("afr")
Xva, Yva = Xg[split["val"]], Yg[split["val"]]
Xte, Yte, Vte = Xg[split["test"]], Yg[split["test"]], Vg[split["test"]]
print("gli", Xg.shape, "| train/val/test", len(split["train"]), len(split["val"]), len(split["test"]), "| ped", Xp.shape[0], "| afr", Xa.shape[0])
for nm, Y in [("gli", Yg), ("ped", Yp), ("afr", Ya)]:
    assert set(np.unique(Y[:50])) <= {0, 1}, nm       # binary labels

# ======== stage B2 ========
# B2 - subsets, augmentation, precision
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def make_subset(train_idx, spec, seed=0):
    """The drawn cases depend on `seed`, so multi-seed runs also vary WHICH cases are used."""
    train_idx = np.array(train_idx)
    if spec == "100%":
        return train_idx
    perm = np.random.RandomState(1000 + seed).permutation(train_idx)
    n = max(1, int(round(len(train_idx) * float(spec[:-1]) / 100))) if isinstance(spec, str) else int(spec)
    return np.sort(perm[:n])

def iters_for(spec):
    return ITERS.get(spec, 300) if isinstance(spec, str) else 300

def augment(x, y):
    if random.random() < 0.5:                       # left-right flip: after RAS reorientation tensor dim 2 is the L-R axis
        x, y = x.flip(2), y.flip(2)
    b = x.shape[0]
    m = (x != 0).float()                            # brain mask: intensity jitter must not touch the zero background
    x = (x * (1 + 0.1 * (torch.rand(b, 1, 1, 1, 1, device=x.device) * 2 - 1))
         + 0.1 * (torch.rand(b, 1, 1, 1, 1, device=x.device) * 2 - 1)) * m
    return x, y

def amp_cfg():
    """bf16 on Ampere or newer, fp16 + GradScaler on older GPUs. Same rule for every run in a process."""
    if dev.type != "cuda":
        return torch.float32, False
    return (torch.bfloat16, False) if torch.cuda.get_device_capability()[0] >= 8 else (torch.float16, True)

print("precision:", amp_cfg()[0])

# ======== stage B3 ========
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

# ======== stage B4 ========
# B4 - metrics: Dice, HD95 (mm), ECE and Brier over BRAIN voxels (Brier also split tumour / non-tumour)
from monai.metrics import compute_hausdorff_distance

@torch.no_grad()
def evaluate(model, X, Y, V=None, bs=4, full=False, nb=15):
    """Dice on the 96^3 grid.  With full=True: HD95 in mm (needs V = per-case voxel size), plus ECE / Brier inside the brain mask."""
    model.eval()
    dt, _ = amp_cfg()
    dices, hds, caps = [], [], []
    cnt = torch.zeros(nb, dtype=torch.float64, device=dev); sp = cnt.clone(); sy = cnt.clone()
    sq = {"all": 0.0, "fg": 0.0, "bg": 0.0}; nn_ = {"all": 0, "fg": 0, "bg": 0}
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(dev).float().unsqueeze(1)
        y = torch.from_numpy(Y[i:i + bs]).to(dev).float().unsqueeze(1)
        with torch.autocast("cuda", dtype=dt, enabled=dev.type == "cuda"):
            lg = forward_logits(model, x)
        p = torch.sigmoid(lg.float()); pb = (p > 0.5).float()
        inter = (pb * y).sum((1, 2, 3, 4)); den = pb.sum((1, 2, 3, 4)) + y.sum((1, 2, 3, 4))
        dices += torch.where(den > 0, 2 * inter / den.clamp(min=1), torch.ones_like(den)).cpu().tolist()
        if full:
            for j in range(x.shape[0]):
                v = [float(a) for a in V[i + j]]
                h = compute_hausdorff_distance(pb[j:j + 1].cpu(), y[j:j + 1].cpu(), include_background=True, percentile=95, spacing=v)
                hds.append(float(h.reshape(-1)[0])); caps.append(float(SIZE * np.linalg.norm(v)))
            m = (x != 0)                                   # brain voxels only
            pm, ym = p[m].double(), y[m].double()
            bi = (pm * nb).clamp(max=nb - 1).long()
            cnt += torch.bincount(bi, minlength=nb).double()
            sp += torch.bincount(bi, weights=pm, minlength=nb); sy += torch.bincount(bi, weights=ym, minlength=nb)
            d = (pm - ym) ** 2; fg = ym > 0.5
            for k, sel in [("all", torch.ones_like(fg)), ("fg", fg), ("bg", ~fg)]:
                sq[k] += float(d[sel].sum()); nn_[k] += int(sel.sum())
    out = {"dice_mean": float(np.mean(dices)), "dice_std": float(np.std(dices)), "dice_list": [float(d) for d in dices], "n": len(dices)}
    if full:
        h = np.array(hds, dtype=float); c = np.array(caps); bad = ~np.isfinite(h); h[bad] = c[bad]   # empty prediction -> image diagonal in mm
        ok = cnt > 0
        out.update({"hd95_mean": float(h.mean()), "hd95_std": float(h.std()), "hd95_list": [float(a) for a in h], "hd95_capped": int(bad.sum()),
                    "ece": float((cnt[ok] * (sp[ok] / cnt[ok] - sy[ok] / cnt[ok]).abs()).sum() / cnt.sum()),
                    "brier": sq["all"] / max(nn_["all"], 1), "brier_fg": sq["fg"] / max(nn_["fg"], 1), "brier_bg": sq["bg"] / max(nn_["bg"], 1),
                    "rel_count": cnt.cpu().tolist(), "rel_mean_p": (sp / cnt.clamp(min=1)).cpu().tolist(), "rel_frac_pos": (sy / cnt.clamp(min=1)).cpu().tolist()})
    return out

# ======== stage B5 ========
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

# ======== stage B6 ========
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

# ======== stage B7 ========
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

# ======== stage B8 ========
# B8 - overfit test on 4 real training cases (loss should fall, Dice should approach 1)
set_seed(0)
idx4 = make_subset(split["train"], 4, 0)
m = setup_strategy("lora").to(dev)
val4 = lambda mm: float(np.mean(evaluate(mm, Xg[idx4], Yg[idx4])["dice_list"]))
_, hist, secs, best = fit(m, idx4, Xg, Yg, iters=300, lr=3e-4, seed=0, val_fn=val4, val_every=100)
print("best Dice on the 4 training cases: %.3f  (want > 0.9)" % best)
del m; gc.collect(); torch.cuda.empty_cache()

# ======== stage B9 ========
# B9 - PER-STRATEGY learning-rate sweep on the 10% setting (GLI validation Dice only; same grid and budget for every method)
import pandas as pd
SWEEP_LRS = [1e-5, 3e-5, 1e-4, 3e-4]
for lr in SWEEP_LRS:
    for st in ["frozen", "lora", "full"]:
        train_run(f"sweep_{st}_{lr:g}", st, "10%", seed=0, lr=lr, iters=1000, tag="sweep", final_eval=False, keep_ckpt=False, val_every=250)
sw = pd.DataFrame([json.loads(l) for l in open(f"{WORK}/results_sweep.jsonl")])
tab = sw.pivot(index="lr", columns="strategy", values="best_val_dice")
print(tab.round(4))
LR_BY = {st: float(tab[st].idxmax()) for st in ["frozen", "lora", "full"]}
json.dump(LR_BY, open(f"{WORK}/lr_by.json", "w"))
print("chosen lr per strategy:", LR_BY)
for st, lr in LR_BY.items():
    if lr in (min(SWEEP_LRS), max(SWEEP_LRS)):
        print(f"WARNING: {st} picked an edge of the grid ({lr:g}); extend SWEEP_LRS before trusting it")

# ======== stage B10 ========
# B10 - experiment grid (resumable: finished runs are skipped, so re-run this stage after a restart)
GRID_1 = [(f"{st}_{sp}_s0", st, sp, 0) for sp in ["100%", "10%"] for st in ["frozen", "lora", "full"]]
GRID_2 = [(f"{st}_10%_s{s}", st, "10%", s) for s in [1, 2] for st in ["frozen", "lora", "full"]]
GRID_3 = [(f"{st}_{sp}_s0", st, sp, 0) for sp in ["25%", 5, 1] for st in ["frozen", "lora", "full"]]   # optional extras (small budgets: 300 iters)
for (name, st, sp, sd) in GRID_1:        # switch to GRID_1 + GRID_2 once the first stage looks right
    train_run(name, st, sp, sd)

# ======== stage B11 ========
# B11 - summary: mean +- std over seeds, plus bootstrap 95% CIs over cases for every run
import pandas as pd
rs = [json.loads(l) for l in open(f"{WORK}/results_main.jsonl")]
rows = []
for r in rs:
    row = {"strategy": r["strategy"], "data": r["spec"], "seed": r["seed"], "lr": r["lr"], "iters": r["iters"], "epochs": round(r["epochs"], 1),
           "trainable": r["trainable"], "train_h": round(r["train_seconds"] / 3600, 2), "val_dice": round(r["best_val_dice"], 4)}
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        row[f"{nm}_dice"] = r[k]["dice_mean"]; row[f"{nm}_hd95mm"] = r[k]["hd95_mean"]; row[f"{nm}_hd95capped"] = r[k]["hd95_capped"]
        row[f"{nm}_ece"] = r[k]["ece"]; row[f"{nm}_brier"] = r[k]["brier"]; row[f"{nm}_brier_fg"] = r[k]["brier_fg"]
    rows.append(row)
df = pd.DataFrame(rows)
metrics = [c for c in df.columns if c.endswith(("_dice", "_hd95mm", "_ece", "_brier", "_brier_fg"))]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
print(df.groupby(["data", "strategy"])[metrics + ["trainable", "train_h", "epochs"]].agg(["mean", "std"]).round(4))
print("\nNote: runs with different iteration budgets (e.g. 5 and 1 cases) must not be compared directly with the others.")

def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v); rng = np.random.RandomState(seed)
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(n)], [2.5, 97.5])
ci = []
for r in rs:
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        lo, hi = boot_ci(r[k]["dice_list"])
        ci.append({"run": r["name"], "set": nm, "dice": round(r[k]["dice_mean"], 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "n_cases": r[k]["n"]})
print(pd.DataFrame(ci).to_string(index=False))
df.to_csv(f"{WORK}/results_main.csv", index=False)

# ======== stage C1 ========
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

# ======== stage C2 ========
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

# ======== stage C3 ========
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

# ======== stage C4 ========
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

# ======== stage C5 ========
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

# ======== stage C6 ========
# C6 - summary: mean +- std over seeds, HD95 median, and PAIRED bootstrap vs frozen (same test cases in every run)
import pandas as pd
rs = [json.loads(l) for l in open(f"{WORK}/results_{FT}.jsonl")]
R = {r["name"]: r for r in rs}
rows = []
for r in rs:
    row = {"strategy": r["strategy"], "data": r["spec"], "seed": r["seed"], "val": r["best_val_dice"], "h": r["train_seconds"] / 3600}
    for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
        row[f"{nm}_dice"] = r[k]["dice_mean"]; row[f"{nm}_hd95_med"] = float(np.median(r[k]["hd95_list"]))
        row[f"{nm}_hd95_capped"] = r[k]["hd95_capped"]; row[f"{nm}_ece"] = r[k]["ece"]; row[f"{nm}_brier_fg"] = r[k]["brier_fg"]
    rows.append(row)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
cols = [c for c in df.columns if c.endswith(("_dice", "_hd95_med", "_hd95_capped", "_ece", "_brier_fg"))]
print(df.groupby(["data", "strategy"])[cols].agg(["mean", "std"]).round(4))
print("seeds per condition:\n", df.groupby(["data", "strategy"]).size().unstack())

def paired(st, ref, sp, key, seeds=(0, 1, 2), n=5000):
    ds = [np.array(R[f"{st}_{sp}_s{s}"][key]["dice_list"]) - np.array(R[f"{ref}_{sp}_s{s}"][key]["dice_list"])
          for s in seeds if f"{st}_{sp}_s{s}" in R and f"{ref}_{sp}_s{s}" in R]
    if not ds:
        return None
    d = np.mean(ds, axis=0); rng = np.random.RandomState(0)
    return round(float(d.mean()), 4), np.percentile([rng.choice(d, len(d)).mean() for _ in range(n)], [2.5, 97.5]).round(4).tolist(), len(ds)
print("\npaired Dice difference vs frozen: (mean, 95% CI over cases, n_seeds)")
for sp in ["100%", "10%"]:
    for st in ["lora", "full", "rand_frozen", "rand_full"]:
        for k, nm in [("test", "GLI"), ("ped", "PEDs"), ("afr", "Africa")]:
            print(f"{sp:5s} {st:12s} {nm:7s}", paired(st, "frozen", sp, k))
df.to_csv(f"{WORK}/results_final.csv", index=False)

# ======== stage D1 ========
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

# ======== stage D2 ========
# D2 - summary: data-scaling table, pretraining effect per seed, figure
import pandas as pd, matplotlib.pyplot as plt
def rd(tag): return [json.loads(l) for l in open(f"{WORK}/results_{tag}.jsonl")]
runs = rd("final") + rd(FS)
rows = []
for r in runs:
    st = "rand_full_tuned" if r["name"].startswith("rfT_") else r["strategy"]
    sp = r["spec"]; n = {"100%": 876, "10%": 88}.get(sp, None) or int(sp)
    rows.append({"strategy": st, "n": n, "seed": r["seed"], "GLI": r["test"]["dice_mean"], "PEDs": r["ped"]["dice_mean"], "Africa": r["afr"]["dice_mean"],
                 "GLI_hd95": float(np.median(r["test"]["hd95_list"]))})
d = pd.DataFrame(rows)
order = ["frozen", "lora", "full", "rand_frozen", "rand_full", "rand_full_tuned"]
for m in ["GLI", "PEDs", "Africa"]:
    t = d.groupby(["n", "strategy"])[m].agg(["mean", "std"]).round(4).unstack("strategy")
    print(f"\n=== {m} Dice: mean / std over seeds ==="); print(t.reindex(columns=order, level=1))

# pretraining effect per seed (same seed => same training subset): pretrained - random-init
print("\nPretraining effect, per seed (GLI Dice): frozen - rand_frozen | full - rand_full_tuned")
for n in sorted(d.n.unique()):
    for a, b in [("frozen", "rand_frozen"), ("full", "rand_full_tuned")]:
        A = d[(d.n == n) & (d.strategy == a)].set_index("seed")["GLI"]; B = d[(d.n == n) & (d.strategy == b)].set_index("seed")["GLI"]
        diff = (A - B).dropna()
        if len(diff): print(f"n={n:4d} {a:7s}-{b:15s} per-seed {diff.round(4).tolist()} mean {diff.mean():+.4f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, m in zip(ax, ["GLI", "PEDs", "Africa"]):
    for st in order:
        g = d[d.strategy == st].groupby("n")[m].agg(["mean", "std"]).dropna(subset=["mean"])
        if len(g): a.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=st)
    a.set_xscale("log"); a.set_xlabel("training cases"); a.set_ylabel(f"{m} Dice"); a.set_title(m)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{WORK}/data_scaling.png", dpi=200)
d.to_csv(f"{WORK}/results_fewshot_summary.csv", index=False)

# ======== stage D3 ========
from scipy import stats
def paired_test(a, b, n, m="GLI"):
    A = d[(d.n==n)&(d.strategy==a)].set_index("seed")[m]
    B = d[(d.n==n)&(d.strategy==b)].set_index("seed")[m]
    x = (A-B).dropna().values
    t = stats.ttest_1samp(x, 0)
    ci = stats.t.interval(0.95, len(x)-1, x.mean(), stats.sem(x))
    return round(x.mean(),4), [round(c,4) for c in ci], round(t.pvalue,3), len(x)

for m in ["GLI","PEDs","Africa"]:
    for n in sorted(d.n.unique()):
        for a,b in [("frozen","rand_frozen"),("full","rand_full_tuned")]:
            if ((d.n==n)&(d.strategy==b)).any():
                print(m, n, a, "-", b, paired_test(a,b,n,m))

