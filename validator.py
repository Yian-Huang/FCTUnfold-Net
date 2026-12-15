"""Shared validation utilities: sliding-window inference and metrics."""

import csv
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metrics import FrameMetric, PixelF1Metric


def _long_path(path):
    text = os.path.abspath(os.fspath(path))
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    if len(text) >= 248:
        return "\\\\?\\" + text
    return text


def soft_iou_loss(pred, gt, eps=1e-7):
    """SoftIoU loss for sigmoid probabilities and binary masks."""
    dims = (1, 2, 3, 4)
    inter = (pred * gt).sum(dim=dims)
    union = (pred + gt - pred * gt).sum(dim=dims)
    return (1 - (inter + eps) / (union + eps)).mean()


def run_model(model, x):
    """Normalize the model output contract.

    The model may return ``t_k`` or ``(t_k, d_k)``; the latter enables the
    reconstruction MSE term of the training objective.
    """
    out = model(x)
    if isinstance(out, dict):
        return out["t_k"], out.get("d_k")
    if isinstance(out, (tuple, list)):
        if len(out) != 2:
            raise ValueError(
                f"Model returned {len(out)} values; expected 1 or 2"
            )
        return out[0], out[1]
    return out, None


@torch.no_grad()
def validate(model, ds, device, match_dist=5, save_dir=None, verbose=True,
             max_sequences=0, thresh=0.5):
    """Run sliding-window inference and compute all reported metrics."""
    model.eval()
    metric = FrameMetric(match_dist=match_dist, thresh=thresh)
    f1_metric = PixelF1Metric(thresh=thresh)

    by_seq = defaultdict(list)
    for si, st in ds.samples:
        by_seq[si].append(st)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    t0 = time.time()
    frames_total = 0
    seg_sum, rec_sum, n_win, n_rec = 0.0, 0.0, 0, 0
    per_seq = []
    for rank, (si, starts) in enumerate(sorted(by_seq.items())):
        if max_sequences and rank >= max_sequences:
            break
        seq = ds.seqs[si]
        nfr = ds.seq_length(seq)
        seq_metric = FrameMetric(match_dist=match_dist, thresh=thresh)
        acc = np.zeros((nfr, ds.size, ds.size), dtype=np.float64)
        cnt = np.zeros(nfr, dtype=np.float64)
        for st in starts:
            imgs, masks_clip = ds.get_clip(si, st)
            imgs = imgs.unsqueeze(0).to(device)
            masks_clip = masks_clip.unsqueeze(0).to(device)
            t_k, d_k = run_model(model, imgs)
            seg_sum += float(soft_iou_loss(torch.sigmoid(t_k), masks_clip))
            if d_k is not None:
                rec_sum += float(F.mse_loss(d_k, imgs))
                n_rec += 1
            n_win += 1
            prob = torch.sigmoid(t_k)[0, 0].cpu().numpy()
            for t in range(ds.frames):
                acc[st + t] += prob[t]
                cnt[st + t] += 1
        pred = torch.from_numpy(acc / np.maximum(cnt, 1)[..., None, None])

        masks = [ds.load_frame(seq, t)[1] for t in range(nfr)]
        gt = torch.from_numpy(np.stack(masks, 0)).float()
        metric.update(pred, gt)
        # The reported F1 uses float32 probability maps, while IoU/nIoU/Pd/Fa
        # follow the float64 accumulation of the reference evaluator.
        f1_metric.update(pred.float(), gt)
        seq_metric.update(pred, gt)
        frames_total += nfr
        s_iou, s_niou, s_pd, s_fa = seq_metric.get()
        per_seq.append({"seq": str(seq), "frames": int(nfr),
                        "IoU": float(s_iou), "nIoU": float(s_niou),
                        "Pd": float(s_pd), "Fa": float(s_fa)})

        if save_dir:
            out_dir = os.path.join(save_dir, str(seq))
            os.makedirs(out_dir, exist_ok=True)
            for t in range(nfr):
                cv2.imwrite(
                    os.path.join(out_dir, f"{t+1:05d}.png"),
                    ((pred[t].numpy() > thresh) * 255).astype(np.uint8),
                )
        if verbose:
            ciou, cniou, cpd, cfa = metric.get()
            print(f"  {seq}: IoU {s_iou:.2f} nIoU {s_niou:.2f} Pd {s_pd:.2f} "
                  f"Fa {s_fa:.2e} | cumulative IoU {ciou:.2f} nIoU {cniou:.2f} "
                  f"Pd {cpd:.2f} Fa {cfa:.2e}", flush=True)

    summary = metric.summary()
    summary.update(f1_metric.summary())
    return {
        "iou": summary["IoU"],
        "niou": summary["nIoU"],
        "miou": summary["mIoU"],
        "pd": summary["Pd"],
        "fa": summary["Fa"],
        "f1": summary["F1"],
        "auc": summary["AUC"],
        "summary": summary,
        "loss_seg": seg_sum / max(n_win, 1),
        "loss_rec": rec_sum / max(n_rec, 1),
        "has_rec": n_rec > 0,
        "per_sequence": per_seq,
        "frames": frames_total,
        "seconds": time.time() - t0,
    }


def save_per_sequence(res, path):
    """Write per-sequence metrics to CSV; return whether a file was written."""
    rows = (res or {}).get("per_sequence") or []
    if not rows or not path:
        return False
    os.makedirs(_long_path(os.path.dirname(os.path.abspath(path))), exist_ok=True)
    with open(_long_path(path), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "frames", "IoU", "nIoU", "Pd", "Fa"])
        for row in rows:
            writer.writerow([
                row["seq"], row["frames"],
                f"{row['IoU']:.4f}", f"{row['nIoU']:.4f}",
                f"{row['Pd']:.4f}", f"{row['Fa']:.6e}",
            ])
    return True
