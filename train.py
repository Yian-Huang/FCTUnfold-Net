"""Train FCTUnfold-Net on NUDT-MIRSDT, TSIRMT, or MIST.

The default settings follow the paper: Adam, learning rate 2e-4, batch size 4,
100 epochs, 8-frame clips with stride 4, 256 x 256 inputs, eta = 0.01, seed 42,
and model selection by validation mIoU.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import get_dataset, resolve_data_root
from models import NET_NAME, build_model, describe
from validator import save_per_sequence, soft_iou_loss, validate, run_model

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_ROOT = os.path.join(HERE, "outputs")

CSV_HEADER = [
    "epoch", "time_min", "lr",
    "train_loss_seg", "train_loss_rec", "train_loss_total",
    "val_loss_seg", "val_loss_rec", "val_loss_total",
    "iou", "niou", "pd", "fa", "f1", "auc",
]


def make_state(model, opt, args, epoch, best_metric, best_epoch, bad_rounds):
    return {
        "model": model.state_dict(),
        "args": vars(args),
        "optimizer": opt.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "bad_rounds": bad_rounds,
    }


def compact_model_slug(raw, max_len=72):
    text = re.sub(r"[^0-9A-Za-z]+", "-", raw).strip("-")
    if len(text) <= max_len:
        return text
    digest = hashlib.md5(raw.encode("utf-8")).hexdigest()[:8]
    return f"{text[:max_len].rstrip('-')}-{digest}"


def fit_run_name_to_windows_path(run_name, save_root, max_dir_chars=210):
    """Shorten a run directory name on Windows to stay under MAX_PATH."""
    if os.name != "nt":
        return run_name
    candidate = os.path.abspath(os.path.join(save_root, run_name))
    if len(candidate) <= max_dir_chars:
        return run_name
    digest = hashlib.md5(run_name.encode("utf-8")).hexdigest()[:8]
    budget = max_dir_chars - len(os.path.abspath(save_root)) - 1
    if budget < 40:
        raise ValueError(
            f"--save-root is too long for Windows path handling: {save_root!r}"
        )
    suffix = run_name[-min(40, max(16, budget // 3)):]
    prefix_budget = budget - len(suffix) - len(digest) - 2
    prefix = run_name[:max(16, prefix_budget)].rstrip("-_. ")
    return f"{prefix}-{digest}-{suffix.lstrip('-_. ')}"


def save_ckpt(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seeds(seed=42):
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_curves(csv_path, out_png, best_epoch=0, monitor="niou"):
    """Optionally refresh training curves; never abort training on failure."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    try:
        rows = {}
        with open(csv_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("epoch"):
                    rows[int(row["epoch"])] = row
        epochs = sorted(rows)
        if not epochs:
            return False
        tr_tot = [float(rows[e]["train_loss_total"]) for e in epochs]
        tr_seg = [float(rows[e]["train_loss_seg"]) for e in epochs]
        tr_rec = [float(rows[e]["train_loss_rec"]) for e in epochs]
        val_epochs = [e for e in epochs if rows[e].get("val_loss_total")]
        v_tot = [float(rows[e]["val_loss_total"]) for e in val_epochs]
        v_seg = [float(rows[e]["val_loss_seg"]) for e in val_epochs]
        v_rec = [float(rows[e]["val_loss_rec"]) for e in val_epochs]
        v_iou = [float(rows[e]["iou"]) for e in val_epochs]
        v_niou = [float(rows[e]["niou"]) for e in val_epochs]
        v_fa = [float(rows[e]["fa"]) for e in val_epochs]

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
        ax = axes[0]
        ax.plot(epochs, tr_tot, "-", lw=2, label="total")
        ax.plot(epochs, tr_seg, "-", lw=1.2, label="seg (SoftIoU)")
        ax.plot(epochs, tr_rec, "-", lw=1.2, label="rec (MSE)")
        ax.set_yscale("log")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss (log)")
        ax.set_title("Train loss"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1]
        ax.plot(val_epochs, v_tot, "o-", lw=2, ms=3, label="total")
        ax.plot(val_epochs, v_seg, "s-", lw=1.2, ms=3, label="seg (SoftIoU)")
        ax.plot(val_epochs, v_rec, "^-", lw=1.2, ms=3, label="rec (MSE)")
        ax.set_yscale("log")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss (log)")
        ax.set_title("Validation loss"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[2]
        ax.plot(val_epochs, v_iou, "o-", lw=1.4, ms=3, label="IoU")
        ax.plot(val_epochs, v_niou, "s-", lw=1.4, ms=3, label="mIoU")
        if best_epoch:
            ax.axvline(best_epoch, color="gray", ls="--", lw=1,
                       label=f"best {monitor} @{best_epoch}")
        ax.set_xlabel("epoch"); ax.set_ylabel("IoU / mIoU (%)")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        if v_fa:
            ax2.plot(val_epochs, v_fa, "d--", lw=1.2, ms=3, color="tab:red", label="Fa")
            ax2.set_ylabel("Fa", color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
        ax.set_title("Validation metrics")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")

        fig.suptitle(
            f"{NET_NAME} training curves ({len(epochs)} epochs, "
            f"{len(val_epochs)} evaluations)",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_png, dpi=110)
        plt.close(fig)
        return True
    except Exception:
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Train FCTUnfold-Net")
    parser.add_argument("--dataset", default="tsirmt", choices=["tsirmt", "nudt", "mist"])
    parser.add_argument("--data-root", default=None,
                        help="dataset root (default: data/<DATASET>)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--eta", type=float, default=0.01,
                        help="weight of the reconstruction MSE term")
    parser.add_argument("--model-args", default=None,
                        help="model hyperparameters, e.g. 'stages=5;refine_width=16'")
    parser.add_argument("--tag", default="",
                        help="optional suffix for the run directory name")
    parser.add_argument("--thresh", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--clip-grad", type=float, default=1.0,
                        help="gradient-norm clipping threshold (0 disables clipping)")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--plot-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        help="cuda, cpu, or auto")
    parser.add_argument("--save-root", default=None,
                        help="output root (default: outputs/)")
    parser.add_argument("--save-dir", default=None,
                        help="explicit run directory")
    parser.add_argument("--snap-every", type=int, default=10,
                        help="save a snapshot every N epochs (0 disables snapshots)")
    parser.add_argument("--resume", default=None,
                        help="resume from a checkpoint")
    parser.add_argument("--eval-every", type=int, default=5,
                        help="validate every N epochs (0 disables periodic validation)")
    parser.add_argument("--patience", type=int, default=10,
                        help="early-stopping patience (0 disables early stopping)")
    parser.add_argument("--monitor", default="niou", choices=["iou", "niou", "pd"])
    parser.add_argument("--eval-split", default=None)
    parser.add_argument("--final-save-dir", default=None,
                        help="directory for final binary maps; empty string disables saving")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seeds(args.seed)
    args.data_root = resolve_data_root(args.dataset, args.data_root)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_set = get_dataset(
        args.dataset, args.data_root, "train",
        frames=args.frames, stride=args.stride, size=args.size,
    )
    loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    print(f"train samples: {len(train_set)}")

    model = build_model(args, device)
    print(
        f"model: {describe()} | params: {sum(p.numel() for p in model.parameters()):,} | "
        f"model_args: {args.model_args or '{}'}",
        flush=True,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_name = (
        f"{args.dataset}_{NET_NAME}_T{args.frames}_s{args.size}"
        f"_bs{args.batch_size}_lr{args.lr:g}_eta{args.eta:g}"
        f"_eval{args.eval_every}_pat{args.patience}_mon{args.monitor}"
    )
    if args.model_args:
        run_name += "_" + compact_model_slug(args.model_args)
    if args.tag:
        run_name += f"_{args.tag}"
    save_root = os.path.abspath(os.path.expanduser(args.save_root or DEFAULT_SAVE_ROOT))
    run_name = fit_run_name_to_windows_path(run_name, save_root)
    save_dir = (
        os.path.abspath(os.path.expanduser(args.save_dir))
        if args.save_dir else os.path.join(save_root, run_name)
    )
    os.makedirs(save_dir, exist_ok=True)
    print(f"run directory: {save_dir}", flush=True)

    eval_split = args.eval_split or {
        "tsirmt": "val", "nudt": "test", "mist": "val"
    }[args.dataset]
    log_path = os.path.join(save_dir, f"train_{args.dataset}.log")
    if not os.path.exists(log_path):
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(
                f"# {time.strftime('%Y-%m-%d %H:%M:%S')} net={NET_NAME} "
                f"model_args={args.model_args or '{}'} dataset={args.dataset} "
                f"epochs={args.epochs} batch={args.batch_size} lr={args.lr:g} "
                f"frames={args.frames} stride={args.stride} size={args.size} "
                f"eta={args.eta} seed={args.seed} thresh={args.thresh} "
                f"eval_every={args.eval_every} patience={args.patience} "
                f"monitor={args.monitor} eval_split={eval_split} "
                f"save_dir={save_dir}\n"
            )

    csv_path = os.path.join(save_dir, "train_log.csv")
    curve_path = os.path.join(save_dir, "loss_curve.png")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(CSV_HEADER)

    start_epoch = 1
    best_metric, best_epoch, bad_rounds = -1.0, 0, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        bad_rounds = int(ckpt.get("bad_rounds", 0))

    val_ds = None
    if args.eval_every > 0:
        val_ds = get_dataset(
            args.dataset, args.data_root, eval_split,
            frames=args.frames, stride=args.stride, size=args.size,
        )
    if args.final_save_dir is None:
        final_dir = os.path.join(save_dir, f"final_{eval_split}")
    elif args.final_save_dir == "":
        final_dir = None
    else:
        final_dir = args.final_save_dir

    last_res = None
    early_stopped = False
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        epoch_seg, epoch_rec, epoch_total, epoch_gn, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for it, (img, mask) in enumerate(loader, 1):
            img = img.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            t_k, d_k = run_model(model, img)
            loss_seg = soft_iou_loss(torch.sigmoid(t_k), mask)
            loss_rec = (
                F.mse_loss(d_k, img)
                if d_k is not None and args.eta > 0
                else torch.zeros((), device=device)
            )
            loss = loss_seg + args.eta * loss_rec
            optimizer.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.clip_grad if args.clip_grad > 0 else float("inf"),
            )
            optimizer.step()
            epoch_seg += loss_seg.item()
            epoch_rec += loss_rec.item()
            epoch_total += loss.item()
            epoch_gn += float(gn)
            n_batches += 1
            if args.log_every > 0 and (it % args.log_every == 0 or it == len(loader)):
                elapsed = time.time() - t0
                remain = elapsed / it * (len(loader) - it)
                print(
                    f"  epoch {epoch} iter {it}/{len(loader)} | lr {args.lr:g} | "
                    f"seg {epoch_seg/n_batches:.4f} rec {epoch_rec/n_batches:.4f} | "
                    f"gn {gn:.2e} | {elapsed/60:.1f} min elapsed, "
                    f"~{remain/60:.1f} min left in epoch",
                    flush=True,
                )

        epoch_seg /= n_batches
        epoch_rec /= n_batches
        epoch_total /= n_batches
        train_min = (time.time() - t0) / 60
        msg = (
            f"epoch {epoch:3d}/{args.epochs} | seg {epoch_seg:.4f} | "
            f"rec {epoch_rec:.4f} | total {epoch_total:.4f} | "
            f"gn {epoch_gn/n_batches:.2e} | {time.time()-t0:.1f}s"
        )
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(msg + "\n")

        save_ckpt(
            make_state(model, optimizer, args, epoch, best_metric, best_epoch, bad_rounds),
            os.path.join(save_dir, f"{args.dataset}_latest.pth"),
        )
        if args.snap_every > 0 and (epoch % args.snap_every == 0 or epoch == args.epochs):
            save_ckpt(
                make_state(model, optimizer, args, epoch, best_metric, best_epoch, bad_rounds),
                os.path.join(save_dir, f"{args.dataset}_ep{epoch}.pth"),
            )

        result_this_epoch = None
        will_stop = False
        if val_ds is not None and (epoch % args.eval_every == 0 or epoch == args.epochs):
            last_res = validate(
                model, val_ds, device, verbose=False, thresh=args.thresh
            )
            result_this_epoch = last_res
            metric_value = last_res[args.monitor]
            if metric_value > best_metric:
                best_metric, best_epoch, bad_rounds = metric_value, epoch, 0
                save_ckpt(
                    make_state(model, optimizer, args, epoch, best_metric, best_epoch, bad_rounds),
                    os.path.join(save_dir, f"{args.dataset}_best.pth"),
                )
            else:
                bad_rounds += 1
            summary = last_res["summary"]
            auc_text = "n/a" if summary["AUC"] is None else f"{summary['AUC']:.2f}"
            print(
                f"  [val@{epoch}] mIoU {summary['mIoU']:.2f} | "
                f"Pd {summary['Pd']:.2f} | Fa {summary['Fa']:.2e} | "
                f"F1 {summary['F1']:.2f} | AUC {auc_text} | "
                f"best {args.monitor} {best_metric:.2f} @epoch {best_epoch} | "
                f"no improvement {bad_rounds}/{args.patience}",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(
                    f"[val@{epoch}] mIoU {summary['mIoU']:.2f} "
                    f"Pd {summary['Pd']:.2f} Fa {summary['Fa']:.2e} "
                    f"F1 {summary['F1']:.2f} AUC {auc_text}\n"
                )
            if args.patience > 0 and bad_rounds >= args.patience and epoch < args.epochs:
                print(
                    f"early stop at epoch {epoch} (best epoch {best_epoch})",
                    flush=True,
                )
                early_stopped = True
                will_stop = True

        row = [
            epoch, f"{train_min:.2f}", f"{args.lr:g}",
            f"{epoch_seg:.6f}", f"{epoch_rec:.6f}", f"{epoch_total:.6f}",
        ]
        if result_this_epoch is not None:
            summary = result_this_epoch["summary"]
            row += [
                f"{result_this_epoch['loss_seg']:.6f}",
                f"{result_this_epoch['loss_rec']:.6f}",
                f"{result_this_epoch['loss_seg'] + args.eta * result_this_epoch['loss_rec']:.6f}",
                f"{summary['IoU']:.4f}",
                f"{summary['mIoU']:.4f}",
                f"{summary['Pd']:.4f}",
                f"{summary['Fa']:.6e}",
                f"{summary['F1']:.4f}",
                "" if summary["AUC"] is None else f"{summary['AUC']:.4f}",
            ]
        else:
            row += [""] * (len(CSV_HEADER) - 6)
        with open(csv_path, "a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(row)

        if args.plot_every > 0 and (
            epoch % args.plot_every == 0 or epoch == args.epochs or will_stop
        ):
            plot_curves(csv_path, curve_path, best_epoch=best_epoch, monitor=args.monitor)

        if will_stop:
            break

    if val_ds is None:
        val_ds = get_dataset(
            args.dataset, args.data_root, eval_split,
            frames=args.frames, stride=args.stride, size=args.size,
        )

    best_ckpt = os.path.join(save_dir, f"{args.dataset}_best.pth")
    if best_epoch and os.path.exists(best_ckpt):
        model.load_state_dict(
            torch.load(best_ckpt, map_location=device, weights_only=False)["model"]
        )
        print(f"final evaluation uses best checkpoint (epoch {best_epoch})", flush=True)
    else:
        print("final evaluation uses the last epoch (no best checkpoint)", flush=True)

    if last_res is None or final_dir:
        result = validate(
            model, val_ds, device, save_dir=final_dir, verbose=False,
            thresh=args.thresh,
        )
    else:
        result = last_res
    print(
        f"======== final evaluation ========\n"
        f"[{args.dataset}] mIoU {result['summary']['mIoU']:.2f} | "
        f"Pd {result['summary']['Pd']:.2f} | "
        f"Fa {result['summary']['Fa']:.2e} | "
        f"F1 {result['summary']['F1']:.2f} | "
        f"AUC {'n/a' if result['summary']['AUC'] is None else format(result['summary']['AUC'], '.2f')}",
        flush=True,
    )
    if final_dir:
        print(f"binary maps saved to: {final_dir}", flush=True)

    metrics_path = os.path.join(save_dir, "final_metrics.json")
    payload = {
        "dataset": args.dataset,
        "net": NET_NAME,
        "split": eval_split,
        "source": "train_final_eval",
        "checkpoint": "best" if best_epoch else "last",
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "monitor": args.monitor,
        "early_stopped": early_stopped,
        "epochs_planned": args.epochs,
        "config": {
            "frames": args.frames,
            "stride": args.stride,
            "size": args.size,
            "eta": args.eta,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "thresh": args.thresh,
            "model_args": args.model_args,
            "clip_grad": args.clip_grad,
        },
        "metrics": {
            **result["summary"],
            "loss_seg": result["loss_seg"],
            "loss_rec": result["loss_rec"],
            "frames": result["frames"],
            "seconds": result["seconds"],
        },
        "per_sequence": result.get("per_sequence", []),
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"metrics JSON: {metrics_path}", flush=True)
    csv_out = os.path.join(save_dir, f"per_sequence_{args.dataset}_{eval_split}.csv")
    if save_per_sequence(result, csv_out):
        print(f"per-sequence CSV: {csv_out}", flush=True)

    with open(log_path, "a", encoding="utf-8") as handle:
        used = "best" if best_epoch else "last"
        handle.write(
            f"[final] checkpoint={used} early_stopped={early_stopped} "
            f"mIoU {result['summary']['mIoU']:.2f} "
            f"Pd {result['summary']['Pd']:.2f} "
            f"Fa {result['summary']['Fa']:.2e} "
            f"F1 {result['summary']['F1']:.2f}\n"
        )


if __name__ == "__main__":
    main()
