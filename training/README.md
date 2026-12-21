# Training code

The pipeline is organised in stages (A1-D3) that share global state (`CACHE`, `WORK`, `ITERS`, `train_run`, ...). Run them in the order below within one Python process. `full_pipeline_in_order.py` contains all stages in one file.

## Configuration

Paths are set in `preprocess.py` (stage A1) and can be overridden with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_ROOT` | `./data` | Folder with the BraTS-GLI parts, BraTS-PEDs/Africa data and the BrainIAC clone |
| `BRAINIAC_CKPT` | `$DATA_ROOT/brats-peds-africa-brainiac/BrainIAC/BrainIAC.ckpt` | BrainIAC checkpoint |
| `WORK_DIR` | `./work` | Caches, run outputs, sweep results |

BrainIAC is not included. `model.py` appends `{DATA_ROOT}/brats-peds-africa-brainiac/BrainIAC/code/src` to `sys.path` and imports `ViTUNETRSegmentationModel`, so clone BrainIAC at commit `ba60f45` into that folder (see `../patches/README.md`).

## Run order

| Step | File | Stages |
|---|---|---|
| 1 | `preprocess.py` | A1-A5: setup, resize to 96^3 caches for GLI/PEDs/Africa, case-level split (seed 42) |
| 2 | `dataset.py` | B1-B2: load caches, subsets, augmentation, precision |
| 3 | `model.py` | B3: model, strategies, enforced parameter-count and forward-path checks |
| 4 | `evaluate.py` | B4: Dice, HD95, ECE, Brier |
| 5 | `train.py` | B5: training loop (`train_run`) |
| 6 | `lr_sweep_pilot.py` | B9: pilot per-strategy LR sweep (writes `lr_by.json`, `results_sweep.jsonl`) |
| 7 | `run_pilot_grid.py`, `summarize_pilot.py` | B10, B11: pilot grid (the "pilot LR protocol" of paper Section 4.4) |
| 8 | `patches_per_group_lr.py` | C2: redefines `fit()` with per-group LR; adds `rand_frozen` and `rand_full`; run after step 5 |
| 9 | `lr_sweep_final.py` | C4: head LR, then encoder multiplier (writes `lr_v2.json`, `results_sweep2.jsonl`) |
| 10 | `run_all.py` | C5 (final grid, 10% and 100% data) and D1 (n = 5 and 20, plus the matched `rfT_` random-init control) |
| 11 | `summarize_final.py`, `summarize_fewshot.py` | C6, D2, D3 |

`../sanity_checks/` holds the checks run between steps: `pilot_timing.py` (B6), `lora_checkpoint_roundtrip.py` (B7), `overfit_4case.py` (B8), `checkpoint_identity.py` (C1, 137/137 tensors), `weight_update_diagnostic.py` (C3).

## Naming in the code vs the paper

- `rand_full` in the final grid is the untuned random-init control (encoder multiplier 1.0): paper `rand_full_UNTUNED`.
- Runs named `rfT_*` (D1) are the matched random-init control (same multiplier as `full`): paper `rand_full_matched`; the result CSV also calls them `rand_full_tuned`.
- In the code, 10% means n = 88 and 100% means n = 876.

## Known issues

- The split is case-level (random permutation of case IDs), not patient-level; see paper Section 3.1 and limitation 1.
