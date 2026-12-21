# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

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
