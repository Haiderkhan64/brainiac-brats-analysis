# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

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
