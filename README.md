# FCTUnfold-Net

Official PyTorch implementation of the paper:

> **FCTUnfold-Net: Deep Unfolding Fully-Connected Tensor Network for Moving Infrared Small Target Detection**  
> Yian Huang, Li Xiang, and Zhenming Peng

The model unfolds a fully-connected tensor network objective into five trainable stages for moving infrared small target detection. The implementation follows the module names and notation used in the paper.

## Highlights

- **LBM** — low-rank background module: temporal mean operation (TMO) plus a fully-connected low-rank fusion (FCLF) correction.
- **FCLF** — five tensor unfoldings (`tt1`, `tt12`, `tt123`, `tr13`, `tr23`), each filtered by a learnable residual singular-value-thresholding (LR-SVT) branch and fused with softmax weights.
- **STM** — sparse target module: fixed soft-threshold operation (STO), a target proximal network `P_T`, and a target refinement network `P_R`.
- **NEM** — noise estimation module.
- **SDRM** — sequence data reconstruction module with learned data-consistency feedback.
- **DEPH** — dual-evidence pixel head using image-domain target and background estimates.
- **16,560** learnable parameters in the reported configuration.

## Results reported in the paper

The released checkpoints in [`weights/`](weights/) reproduce the paper results with `eval.py` (threshold 0.5, matching distance 5 px).

| Dataset | Split | mIoU (%) | Pd (%) | Fa (×10⁻⁶) | F1 (%) | AUC (%) |
|---|---:|---:|---:|---:|---:|---:|
| NUDT-MIRSDT | test | 81.05 | 97.62 | 2.36 | 89.46 | 99.42 |
| MIST | val | 67.18 | 93.82 | 14.79 | 80.16 | 98.02 |
| TSIRMT | val | 67.42 | 91.62 | 90.81 | 79.89 | 98.06 |

`mIoU` is the global pixel IoU (`nIoU` in code). `F1` is pixel-level; `AUC` is target-level.

## Installation

```bash
git clone https://github.com/Yian-Huang/FCTUnfold-Net.git
cd FCTUnfold-Net
pip install -r requirements.txt
```

The code was tested with Python 3.8, PyTorch 2.4, and CUDA 11.8. A CUDA-capable GPU is strongly recommended for training and evaluation.

## Data preparation

The datasets are **not redistributed**. Obtain them from their original sources and arrange each dataset as follows.

```text
data/
├── NUDT-MIRSDT/
│   ├── train.txt
│   ├── test.txt
│   └── Sequence.../
│       ├── images/00001.png
│       └── masks/00001.png
├── MIST/
│   ├── train.txt
│   ├── val_all.txt
│   ├── val_hard.txt
│   ├── image/<id>/0000.png
│   └── mask/<id>/0000.png
└── TSIRMT/
    ├── ImageSets/{train_new.txt,val_new.txt,val_snr_smaller_than_10.txt}
    ├── images/<seq>/00001.png
    └── masks/<seq>/00001.png
```

The default dataset root is `data/`. Override it with `--data-root` or set the `FCTUNFOLD_DATA_ROOT` environment variable:

```bash
export FCTUNFOLD_DATA_ROOT=/path/to/infrared_sequence
```

Each sample is an eight-frame clip with stride four, resized to 256×256. Image frames are normalized to [0, 1]; masks are pixel-level binary targets and are never used as model input.

## Evaluation

The pretrained checkpoints are stored in `weights/`.

```bash
# NUDT-MIRSDT test split
python eval.py --dataset nudt --split test \
  --ckpt weights/fctunfold_net_nudt_best.pth \
  --data-root data/NUDT-MIRSDT

# MIST validation split
python eval.py --dataset mist --split val \
  --ckpt weights/fctunfold_net_mist_best.pth \
  --data-root data/MIST

# TSIRMT validation split
python eval.py --dataset tsirmt --split val \
  --ckpt weights/fctunfold_net_tsirmt_best.pth \
  --data-root data/TSIRMT
```

Results are written to `outputs/eval_<dataset>_<split>.json` and `outputs/per_sequence_<dataset>_<split>.csv`. Use `--json-out` to change the JSON path and `--save-dir` to save binary prediction maps.

## Training

The default settings follow the paper:

```bash
python train.py --dataset nudt --data-root data/NUDT-MIRSDT
```

Default configuration: Adam, learning rate `2e-4`, batch size 4, 100 epochs, seed 42, eight-frame clips with stride four, 256×256 inputs, reconstruction weight `eta=0.01`, validation every 5 epochs, early-stopping patience 10, and model selection by mIoU. Training uses gradient-norm clipping with threshold 1.0; set `--clip-grad 0` to disable it.

Checkpoints and logs are written to `outputs/<run_name>/`:

- `<dataset>_latest.pth` — latest epoch
- `<dataset>_best.pth` — best validation mIoU
- `<dataset>_ep<N>.pth` — snapshots
- `final_metrics.json` — final metrics and per-sequence results

Use `--resume <checkpoint>` to continue training.

### Model options

Model hyperparameters are passed with `--model-args` using `key=value;...` syntax:

```bash
python train.py --dataset nudt --data-root data/NUDT-MIRSDT \
  --model-args "stages=5;refine_width=16"
```

The reported configuration is the default: `stages=5`, `refine_width=16`, five unfoldings (`tt1`, `tt12`, `tt123`, `tr13`, `tr23`).

The switches used by the paper's ablations are:

| Component | Option |
|---|---|
| TMO removed | `--model-args "bg_mode=unfold_only"` |
| FCLF removed (TT/TR branches absent) | `--model-args "bg_mode=mean_only"` |
| TT-only / TR-only views | `--model-args "unfoldings=tt1|tt12|tt123"` or `--model-args "unfoldings=tr13|tr23"` |
| STO removed | `--model-args "use_sto=false"` |
| Background context removed | `--model-args "background_context=false"` |
| NEM removed | `--model-args "noise_mode=none"` |
| Target refinement removed | `--model-args "refine_width=0"` |
| Target-only detection head | `--model-args "head_input=t"` |
| Plain reconstruction | `--model-args "feedback_mode=plain"` |
| Reconstruction without previous D | `--model-args "feedback_input=recon"` |

When changing `--model-args`, add `--tag <name>` to keep run directories distinct.

## Repository structure

```text
FCTUnfold-Net/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py                 # training entry point
├── eval.py                  # evaluation entry point
├── datasets.py              # NUDT-MIRSDT / MIST / TSIRMT loaders
├── metrics.py               # mIoU, Pd, Fa, F1, AUC
├── validator.py             # sliding-window inference and evaluation
├── models/
│   ├── __init__.py          # model registry and argument parsing
│   └── fctunfold_net.py     # LBM/FCLF/STM/NEM/SDRM/DEPH and FCTUnfoldNet
└── weights/
    ├── fctunfold_net_nudt_best.pth
    ├── fctunfold_net_mist_best.pth
    ├── fctunfold_net_tsirmt_best.pth
    └── README.md            # checkpoint provenance and checksums
```

## Metrics

- `IoU`: mean per-frame pixel IoU.
- `nIoU` / `mIoU`: global pixel IoU.
- `Pd`: ratio of detected ground-truth components, using connected-component centroid matching with a 5-pixel radius.
- `Fa`: unmatched predicted-component pixels divided by all pixels, reported in units of 10⁻⁶.
- `F1`: pixel-level F1 at threshold 0.5.
- `AUC`: target-level ROC-AUC; each ground-truth component contributes its maximum score as a positive score, and background pixels provide negative scores.

The reported F1 follows the original evaluation protocol (float32 fused probability maps), while mIoU, Pd, Fa, and AUC use float64 accumulation.

## Citation

If you use this code or the pretrained weights, please cite the paper:

```bibtex
@article{huang2026fctunfoldnet,
  title   = {FCTUnfold-Net: Deep Unfolding Fully-Connected Tensor Network for Moving Infrared Small Target Detection},
  author  = {Huang, Yian and Xiang, Li and Peng, Zhenming},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

This implementation builds on the 4D patch-tensor formulation of 4DISDT and is inspired by RPCANet/RPCANet++ and related deep-unfolding work. The evaluation protocol is adapted from the NeurSTT evaluation code. We thank the authors and dataset providers.
