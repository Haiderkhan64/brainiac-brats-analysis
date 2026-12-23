"""Whole-tumour segmentation from one FLAIR volume (research use only, not for clinical use).

Input must be a BraTS-style FLAIR: co-registered to SRI24, 1 mm, skull-stripped (background = 0).

python inference.py --flair case-t2f.nii.gz --out mask.nii.gz \
    --brainiac-src BrainIAC/code/src --brainiac-ckpt BrainIAC.ckpt --weights frozen_100%_s1.pt
"""
import argparse
import sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

SIZE = 96


def preprocess(img):
    """Same steps as training: RAS, brain crop, z-score, cube pad, resize to 96^3."""
    ras = nib.as_closest_canonical(img)
    vol = np.asarray(ras.dataobj, dtype=np.float32)
    idx = np.where(vol > 0)
    if idx[0].size == 0:
        raise ValueError("No voxels above zero. Is this a skull-stripped FLAIR?")
    crop = tuple(slice(i.min(), i.max() + 1) for i in idx)
    f = vol[crop]
    mask = f > 0
    if mask.sum() > 10:
        f = np.where(mask, (f - f[mask].mean()) / (f[mask].std() + 1e-8), 0.0).astype(np.float32)
    side = max(f.shape)
    pad = [((side - s) // 2, side - s - (side - s) // 2) for s in f.shape]
    cube = F.interpolate(torch.from_numpy(np.pad(f, pad))[None, None], size=(SIZE,) * 3,
                         mode="trilinear", align_corners=False)
    cube = cube[0, 0].numpy().astype(np.float16).astype(np.float32)  # training cache was float16
    return torch.from_numpy(cube)[None, None], (ras.shape, crop, pad, side, f.shape)


def restore(mask96, meta, img):
    """Map the 96^3 mask back to the input image's grid and orientation."""
    ras_shape, crop, pad, side, crop_shape = meta
    cube = F.interpolate(mask96, size=(side,) * 3, mode="nearest")[0, 0].numpy()
    unpad = tuple(slice(p[0], p[0] + s) for p, s in zip(pad, crop_shape))
    full = np.zeros(ras_shape, dtype=np.uint8)
    full[crop] = cube[unpad].astype(np.uint8)
    back = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt("RAS"),
                                           nib.orientations.io_orientation(img.affine))
    return nib.orientations.apply_orientation(full, back).astype(np.uint8)


def load_model(src, ckpt, weights, device):
    sys.path.append(src)
    from segmentation_model import ViTUNETRSegmentationModel

    model = ViTUNETRSegmentationModel(ckpt)
    state = torch.load(weights, map_location="cpu")
    result = model.load_state_dict(state, strict=False)
    expected = {n for n, _ in model.named_parameters() if not n.startswith(("vit.", "unetr.vit."))}
    if result.unexpected_keys or set(state) != expected:
        raise RuntimeError("Decoder weights do not match this BrainIAC code version.")
    return model.float().to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    for name in ("flair", "out", "brainiac-src", "brainiac-ckpt", "weights"):
        ap.add_argument(f"--{name}", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.brainiac_src, a.brainiac_ckpt, a.weights, device)
    img = nib.load(a.flair)
    x, meta = preprocess(img)

    with torch.no_grad():  # float32 on purpose: float16 gave empty masks
        out = model(x.to(device))
        out = out[0] if isinstance(out, (tuple, list)) else out
        if out.shape[1] == 2:
            out = out[:, 1:] - out[:, :1]
        mask96 = (torch.sigmoid(out) > 0.5).float().cpu()

    nib.save(nib.Nifti1Image(restore(mask96, meta, img), img.affine), a.out)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
