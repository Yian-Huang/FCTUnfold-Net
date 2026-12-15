"""Dataset loaders for NUDT-MIRSDT, TSIRMT, and MIST.

Each sample is a T-frame clip (default 8 frames, stride 4) resized to
256 x 256.  Images are returned as ``(1, T, H, W)`` floats in [0, 1] and
masks as ``(1, T, H, W)`` binary floats.  The mask is a supervision target
only and is never used as a model input.

Expected directory layouts:

* TSIRMT      : images/<seq>/XXXXX.png and masks/<seq>/XXXXX.png
                splits in ImageSets/train_new.txt, val_new.txt,
                val_snr_smaller_than_10.txt
* NUDT-MIRSDT : <seq>/images/XXXXX.png and <seq>/masks/XXXXX.png
                splits in train.txt and test.txt
* MIST        : image/<id>/XXXX.png and mask/<id>/XXXX.png
                splits in train.txt, val_all.txt, val_hard.txt

The dataset root defaults to ``<repo>/data/<DATASET>`` and can be overridden
with ``--data-root`` or the ``FCTUNFOLD_DATA_ROOT`` environment variable.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = os.path.join(REPO_ROOT, "data")
DATASET_DIRS = {
    "tsirmt": "TSIRMT",
    "nudt": "NUDT-MIRSDT",
    "mist": "MIST",
}


def resolve_data_root(dataset, data_root=None):
    """Resolve the dataset root.

    Priority: explicit ``--data-root`` > ``FCTUNFOLD_DATA_ROOT`` >
    ``<repo>/data/<DATASET>``.
    """
    if data_root:
        return data_root
    root = os.environ.get("FCTUNFOLD_DATA_ROOT", DEFAULT_DATA_ROOT)
    key = dataset.lower().split("-")[0]
    return os.path.join(root, DATASET_DIRS[key])


class _WindowedSequenceDataset(Dataset):
    """Base class: build sliding windows over a list of sequences."""

    def __init__(self, seq_dirs, frames=8, stride=4, size=256):
        self.frames = frames
        self.stride = stride
        self.size = size
        self.samples = []  # (seq_idx, start)
        for si, n in enumerate(seq_dirs):
            nfr = self.seq_length(n)
            if nfr < frames:
                continue
            for st in range(0, nfr - frames + 1, stride):
                self.samples.append((si, st))

    def seq_length(self, seq):
        raise NotImplementedError

    def load_frame(self, seq, idx):
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)

    def get_clip(self, si, st):
        """Load a specific window directly (used by eval for fusion)."""
        seq = self.seqs[si]
        imgs, masks = [], []
        for t in range(self.frames):
            img, msk = self.load_frame(seq, st + t)
            imgs.append(img)
            masks.append(msk)
        img = np.stack(imgs, 0)[None]   # (1, T, H, W)
        msk = np.stack(masks, 0)[None]
        return (torch.from_numpy(img).float(),
                torch.from_numpy(msk).float())

    def __getitem__(self, idx):
        si, st = self.samples[idx]
        return self.get_clip(si, st)


class TSIRMTDataset(_WindowedSequenceDataset):
    """TSIRMT dataset. 划分文件位于 <root>/ImageSets/ 下（文件里是序列号）。"""

    LIST_FILES = {"train": "train_new.txt",
                  "val": "val_new.txt",
                  "val_snr10": "val_snr_smaller_than_10.txt"}

    def __init__(self, root, split="train", **kw):
        list_file = os.path.join(root, "ImageSets", self.LIST_FILES[split])
        with open(list_file) as f:
            ids = [l.strip() for l in f if l.strip()]
        self.root = root
        self.seqs = ids
        super().__init__(ids, **kw)

    def seq_dir(self, seq):
        return os.path.join(self.root, "images", seq)

    def seq_length(self, seq):
        return len(os.listdir(self.seq_dir(seq)))

    def load_frame(self, seq, idx):
        ip = os.path.join(self.root, "images", seq, f"{idx+1:05d}.png")
        mp = os.path.join(self.root, "masks", seq, f"{idx+1:05d}.png")
        img = cv2.imread(ip, 0)
        msk = cv2.imread(mp, 0)
        img = cv2.resize(img, (self.size, self.size), cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.size, self.size), cv2.INTER_NEAREST)
        return img / 255.0, (msk > 127).astype(np.float32)


class NUDTMIRSDTDataset(_WindowedSequenceDataset):
    """NUDT-MIRSDT dataset. split: 'train' (train.txt) or 'test' (test.txt).
    Split files list per-frame .mat paths like 'Sequence1/Mix/00001.mat';
    we group them by sequence and read the png images/masks folders."""

    LIST_FILES = {"train": "train.txt", "test": "test.txt"}

    def __init__(self, root, split="train", **kw):
        list_file = os.path.join(root, self.LIST_FILES[split])
        seqs = []
        with open(list_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    s = line.split("/")[0]
                    if s not in seqs:
                        seqs.append(s)
        self.root = root
        self.seqs = seqs
        super().__init__(seqs, **kw)

    def seq_length(self, seq):
        return len(os.listdir(os.path.join(self.root, seq, "images")))

    def load_frame(self, seq, idx):
        ip = os.path.join(self.root, seq, "images", f"{idx+1:05d}.png")
        mp = os.path.join(self.root, seq, "masks", f"{idx+1:05d}.png")
        img = cv2.imread(ip, 0)
        msk = cv2.imread(mp, 0)
        img = cv2.resize(img, (self.size, self.size), cv2.INTER_LINEAR)
        msk = cv2.resize(msk, (self.size, self.size), cv2.INTER_NEAREST)
        return img / 255.0, (msk > 127).astype(np.float32)


class MISTDataset(_WindowedSequenceDataset):
    """MIST dataset. split: 'train' (train.txt), 'val' (val_all.txt) or
    'val_hard' (val_hard.txt). Files: image/<id>/XXXX.png, mask/<id>/XXXX.png
    (4-digit names, sequence length varies)."""

    LIST_FILES = {"train": "train.txt", "val": "val_all.txt",
                  "val_hard": "val_hard.txt"}

    def __init__(self, root, split="train", **kw):
        list_file = os.path.join(root, self.LIST_FILES[split])
        with open(list_file) as f:
            ids = [l.strip() for l in f if l.strip()]
        self.root = root
        self.seqs = ids
        super().__init__(ids, **kw)

    def seq_length(self, seq):
        return len(os.listdir(os.path.join(self.root, "image", seq)))

    def load_frame(self, seq, idx):
        ip = os.path.join(self.root, "image", seq, f"{idx:04d}.png")
        mp = os.path.join(self.root, "mask", seq, f"{idx:04d}.png")
        img = cv2.imread(ip, 0)
        msk = cv2.imread(mp, 0)
        img = cv2.resize(img, (self.size, self.size), cv2.INTER_LINEAR)
        if msk is None:
            msk = np.zeros((self.size, self.size), np.uint8)
        else:
            msk = cv2.resize(msk, (self.size, self.size), cv2.INTER_NEAREST)
        return img / 255.0, (msk > 127).astype(np.float32)


def get_dataset(name, root, split, frames=8, stride=4, size=256):
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"Dataset root not found: {root}\n"
            "Pass --data-root <path> or set FCTUNFOLD_DATA_ROOT.")
    if name.lower() == "tsirmt":
        return TSIRMTDataset(root, split, frames=frames, stride=stride, size=size)
    if name.lower() in ("nudt", "nudt-mirsdt"):
        return NUDTMIRSDTDataset(root, split, frames=frames, stride=stride, size=size)
    if name.lower() == "mist":
        return MISTDataset(root, split, frames=frames, stride=stride, size=size)
    raise ValueError(name)
