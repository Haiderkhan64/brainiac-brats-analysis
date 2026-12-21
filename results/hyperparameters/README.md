# Learning-rate sweep results

| File | Source | Content |
|---|---|---|
| `results_sweep.jsonl`, `lr_by.json` | `training/lr_sweep_pilot.py` | Pilot sweep: per-strategy LR in {1e-5, 3e-5, 1e-4, 3e-4}, n = 88, seed 0, 1,000 iterations, validation Dice; `lr_by.json` holds the chosen values |
| `results_sweep2.jsonl`, `lr_v2.json` | `training/lr_sweep_final.py` | Final two-stage search: head LR in {3e-4, 1e-3, 3e-3}, then encoder multiplier (LoRA {0.3, 1, 3, 10}, full {0.03, 0.1, 0.3, 1}); `lr_v2.json` holds the values used for the final runs |
