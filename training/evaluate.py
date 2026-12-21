# Part of the training pipeline. Stages share global state: run them in the order given in
# training/README.md within one Python process.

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
