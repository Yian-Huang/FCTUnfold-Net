"""Evaluate FCTUnfold-Net on NUDT-MIRSDT, TSIRMT, or MIST.

The evaluation uses sliding-window inference (T frames, stride 4), averages
overlapping predictions per frame, and computes the metrics reported in the
paper: mIoU, Pd, Fa, F1, and target-level AUC.

Example:
    python eval.py --dataset nudt --ckpt weights/fctunfold_net_nudt_best.pth \
        --data-root /path/to/NUDT-MIRSDT
"""

import argparse
import datetime
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from datasets import get_dataset, resolve_data_root
from models import NET_NAME, build_model, describe, parse_model_args
from validator import save_per_sequence, validate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FCTUnfold-Net")
    parser.add_argument("--dataset", default="tsirmt", choices=["tsirmt", "nudt", "mist"])
    parser.add_argument("--data-root", default=None,
                        help="dataset root (default: data/<DATASET>)")
    parser.add_argument("--split", default=None,
                        help="evaluation split (default: val/tsirmt, test/nudt, val/mist)")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--model-args", default=None,
                        help="model hyperparameters; by default read from the checkpoint")
    parser.add_argument("--frames", type=int, default=None,
                        help="number of frames per clip (default: checkpoint value or 8)")
    parser.add_argument("--stride", type=int, default=None,
                        help="sliding-window stride (default: checkpoint value or 4)")
    parser.add_argument("--size", type=int, default=None,
                        help="spatial size (default: checkpoint value or 256)")
    parser.add_argument("--match-dist", type=float, default=5.0,
                        help="component-centroid matching radius in pixels")
    parser.add_argument("--thresh", type=float, default=0.5,
                        help="binarization threshold")
    parser.add_argument("--save-dir", default=None,
                        help="directory for binary prediction maps")
    parser.add_argument("--max-sequences", type=int, default=0,
                        help="evaluate only the first N sequences (0 = all)")
    parser.add_argument("--json-out", default=None,
                        help="metrics JSON path (default: outputs/eval_<dataset>_<split>.json)")
    parser.add_argument("--device", default="auto",
                        help="cuda, cpu, or auto")
    return parser.parse_args()


def long_path(path):
    text = os.path.abspath(os.fspath(path))
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    if len(text) >= 248:
        return "\\\\?\\" + text
    return text


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.data_root = resolve_data_root(args.dataset, args.data_root)
    ckpt = torch.load(long_path(args.ckpt), map_location=device, weights_only=False)
    saved = ckpt.get("args") or {}
    if args.model_args is None:
        saved_cfg = parse_model_args(saved.get("model_args"))
        args.model_args = json.dumps(saved_cfg, ensure_ascii=False)
    for key, default in (("frames", 8), ("stride", 4), ("size", 256)):
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, default))

    model = build_model(args, device, saved_args=saved)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(
        f"model: {describe()} | frames={args.frames} stride={args.stride} "
        f"size={args.size} | thresh={args.thresh}",
        flush=True,
    )

    default_splits = {"tsirmt": "val", "nudt": "test", "mist": "val"}
    split = args.split or default_splits[args.dataset]
    dataset = get_dataset(
        args.dataset,
        args.data_root,
        split,
        frames=args.frames,
        stride=args.stride,
        size=args.size,
    )

    if args.save_dir:
        save_dir = os.path.join(args.save_dir, split)
    else:
        save_dir = None
    print(
        f"checkpoint: {args.ckpt}\nsplit: {split} | sequences: "
        f"{len({s for s, _ in dataset.samples})} | windows: {len(dataset)}",
        flush=True,
    )

    result = validate(
        model,
        dataset,
        device,
        match_dist=args.match_dist,
        save_dir=save_dir,
        verbose=True,
        max_sequences=args.max_sequences,
        thresh=args.thresh,
    )

    fps = result["frames"] / result["seconds"] if result["seconds"] > 0 else 0
    summary = result["summary"]
    auc_text = "n/a" if summary["AUC"] is None else f"{summary['AUC']:.2f}"
    print(
        f"[{args.dataset}] split={split} | mIoU {summary['mIoU']:.2f} | "
        f"Pd {summary['Pd']:.2f} | Fa {summary['Fa']:.2e} | "
        f"F1 {summary['F1']:.2f} | AUC {auc_text} | FPS {fps:.2f}",
        flush=True,
    )

    json_path = args.json_out or os.path.join(
        "outputs", f"eval_{args.dataset}_{split}.json"
    )
    parent = os.path.dirname(os.path.abspath(json_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "net": NET_NAME,
        "split": split,
        "checkpoint": os.path.basename(args.ckpt),
        "config": {
            "frames": args.frames,
            "stride": args.stride,
            "size": args.size,
            "match_dist": args.match_dist,
            "thresh": args.thresh,
            "model_args": args.model_args,
        },
        "metrics": {
            **summary,
            "loss_seg": result["loss_seg"],
            "loss_rec": result["loss_rec"],
            "FPS": fps,
            "frames": result["frames"],
            "seconds": result["seconds"],
        },
        "per_sequence": result.get("per_sequence", []),
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(long_path(json_path), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"metrics JSON: {json_path}", flush=True)

    csv_path = os.path.join(os.path.dirname(json_path),
                            f"per_sequence_{args.dataset}_{split}.csv")
    if save_per_sequence(result, csv_path):
        print(f"per-sequence CSV: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
