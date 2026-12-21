# Using this code with BrainIAC

BrainIAC source code and weights are not redistributed here (research-only licence).

1. Clone https://github.com/AIM-KannLab/BrainIAC and check out commit
   `ba60f45bed832ee0e5683c678caeaeefe2072f0d` into `$DATA_ROOT/brats-peds-africa-brainiac/BrainIAC`.
2. Put `BrainIAC.ckpt` (from the BrainIAC authors) at `$DATA_ROOT/brats-peds-africa-brainiac/BrainIAC/BrainIAC.ckpt`, or set `BRAINIAC_CKPT`.
3. `training/model.py` adds `<clone>/code/src` to `sys.path` and
   imports `ViTUNETRSegmentationModel`; no BrainIAC file is modified or copied.

Note: the released config freezes `model.vit`, but the forward pass uses
`model.unetr.vit`. This code freezes everything first and enables only the
decoder and `unetr.vit` (or its LoRA parameters); `training/model.py` asserts
the trainable-parameter counts and which ViT is called. See paper Section 3.2.
