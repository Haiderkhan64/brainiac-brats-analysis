# BrainIAC frozen-encoder reference model: whole-tumour FLAIR segmentation

**Non-commercial research only. Not for clinical use.**

`frozen_100%_s1.pt` holds the trained **decoder weights only**. The BrainIAC encoder stayed frozen and is not included.

## Training
- Data: BraTS 2023 adult glioma, 876 training cases (case-level split, split seed 42)
- Input: FLAIR only, 96³ grid; label: whole tumour
- 6,000 iterations, batch size 2, head learning rate 3e-3, AdamW, Dice + BCE loss
- Run seed 1, chosen for the highest validation Dice (0.8511) of the three frozen 876-case runs

## Scores (mean Dice on the 96³ grid)
| Test set | Cases | Dice |
|---|---|---|
| Adult, no patient shared with training | 221 | 0.8579 |
| Adult, all test cases | 250 | 0.8541 |
| Paediatric (BraTS-PEDs) | 99 | 0.7321 |
| Sub-Saharan African (BraTS-Africa) | 146 | 0.6988 |

These are one run's scores. The paper reports means over three seeds. They are not comparable with BraTS leaderboard values.

## Use
1. Get the BrainIAC code (commit `ba60f45`) and `BrainIAC.ckpt` from https://github.com/AIM-KannLab/BrainIAC, under their licence.
2. Install: `torch`, `monai==1.3.2`, `nibabel`, `einops`, `numpy`.
3. Run:

```bash
python inference.py --flair case-t2f.nii.gz --out mask.nii.gz \
    --brainiac-src BrainIAC/code/src --brainiac-ckpt BrainIAC.ckpt \
    --weights "frozen_100%_s1.pt"
```

The input must be a BraTS-style FLAIR: SRI24 space, 1 mm, skull-stripped with zero background.

**Do not use float16.** On a Tesla T4 it gave empty masks (Dice 0.0000). The script uses float32.

## Limitations
- Whole tumour from FLAIR only; no tumour sub-regions.
- Lower accuracy on the paediatric and African sets.
- The test split is case-level; use the 221-case adult score.
- During evaluation, the brain crop covered FLAIR > 0 **and** labelled tumour. `inference.py` has no labels and crops on FLAIR > 0 only, so results may differ slightly.
- Training and original evaluation used bfloat16; the float32 script has not been scored on the full test sets.

Weights licence: see WEIGHTS_LICENSE. The MIT licence does not cover the weights.

## Data attribution
Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: syn51156910.
