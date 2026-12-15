# Pretrained weights

The files in this directory are the checkpoints used for the results reported in the paper. They are inference-only checkpoints; optimizer state is not included.

## Files

| Dataset | File | SHA256 |
|---|---|---|
| NUDT-MIRSDT | `fctunfold_net_nudt_best.pth` | `D4D8B309C49FD4E886C3E524564EDFCA5EB822E49787BDA2EF8E115346DEB0B0` |
| MIST | `fctunfold_net_mist_best.pth` | `7B4AF4241152C74E8A0B2C6EC6CF84DDEB172DCEFC1235C0A94D6F08689B4758` |
| TSIRMT | `fctunfold_net_tsirmt_best.pth` | `797E5204EFAF90725887745BACDD604679E1EEA7B87306E54EBF6DD2C2BC1DAD` |

Each checkpoint is a PyTorch dictionary with:

- `model` — model state dict (new module naming);
- `args` — configuration used for inference (`frames=8`, `stride=4`, `size=256`, `stages=5`, `refine_width=16`);
- `epoch` and `best_epoch`;
- `metrics` — the paper metrics for that checkpoint.

The model uses the five unfoldings `tt1`, `tt12`, `tt123`, `tr13`, `tr23`.

## Evaluation

```bash
python eval.py --dataset nudt --split test \
  --ckpt weights/fctunfold_net_nudt_best.pth \
  --data-root data/NUDT-MIRSDT
```

Reported values (threshold 0.5, match distance 5 px):

| Dataset | mIoU | Pd | Fa (×10⁻⁶) | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| NUDT-MIRSDT | 81.05 | 97.62 | 2.36 | 89.46 | 99.42 |
| MIST | 67.18 | 93.82 | 14.79 | 80.16 | 98.02 |
| TSIRMT | 67.42 | 91.62 | 90.81 | 79.89 | 98.06 |

These weights are released for research use under the repository's MIT License.
