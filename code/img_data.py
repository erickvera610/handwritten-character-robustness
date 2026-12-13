"""Data and controlled corruptions for Paper B (robustness of classical and
neural classifiers for handwritten character recognition).

Datasets (neither is Fashion-MNIST):
  * KMNIST: Kuzushiji-MNIST, 10 classes of cursive Japanese (hiragana)
    characters, 60,000 train / 10,000 test (Clanuwat et al., 2018)
  * EMNIST-Balanced: 47 classes of handwritten digits and letters,
    112,800 train / 18,800 test (Cohen et al., 2017)
Images are 28 x 28 grey levels scaled to [0, 1] (ink is bright on a dark
background). Three sets are cut from each official training split (stratified,
fixed seed) and the official test split is used whole:
  * training set: 5,400 images per class for KMNIST (54,000) and 1,200 per
    class for EMNIST-Balanced (56,400), so that both datasets have about
    55,000 training images (a compute-matched design);
  * validation set (model selection and early stopping): 300 images per class
    for KMNIST and 120 per class for EMNIST;
  * in-distribution test set: 300 images per class for KMNIST and 100 per
    class for EMNIST, taken from the official training split and used for
    nothing but evaluation. It has the distribution of the training data,
    which the official test split of KMNIST does not.
"""
from __future__ import annotations

import gzip
import io
import os

import numpy as np
import pandas as pd
from PIL import Image

DATA_SEED = 2026
DATASETS = ["kmnist", "emnist"]


def _idx(path):
    with gzip.open(path, "rb") as fh:
        data = fh.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def _decode_parquet(path):
    df = pd.read_parquet(path)
    imgs = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("L")) for d in df["image"]])
    return imgs, df["label"].to_numpy()


def load(name: str, data_dir: str) -> dict:
    if name == "kmnist":
        d = os.path.join(data_dir, "tanganke__kmnist")
        xtr, ytr = _decode_parquet(os.path.join(d, "kmnist__train-00000-of-00001.parquet"))
        xte, yte = _decode_parquet(os.path.join(d, "kmnist__test-00000-of-00001.parquet"))
        classes = [str(i) for i in range(10)]
    elif name == "emnist":
        d = os.path.join(data_dir, "Royc30ne__emnist-balanced")
        # EMNIST images are stored transposed relative to MNIST orientation
        xtr = _idx(os.path.join(d, "emnist-balanced-train-images-idx3-ubyte.gz")).transpose(0, 2, 1)
        ytr = _idx(os.path.join(d, "emnist-balanced-train-labels-idx1-ubyte.gz"))
        xte = _idx(os.path.join(d, "emnist-balanced-test-images-idx3-ubyte.gz")).transpose(0, 2, 1)
        yte = _idx(os.path.join(d, "emnist-balanced-test-labels-idx1-ubyte.gz"))
        mapping = np.loadtxt(os.path.join(d, "emnist-balanced-mapping.txt"), dtype=int)
        classes = [chr(c) for _, c in sorted(mapping.tolist())]
    else:
        raise ValueError(name)
    rng = np.random.default_rng(DATA_SEED)
    val, idt, keep = [], [], []
    for c in np.unique(ytr):
        idx = rng.permutation(np.flatnonzero(ytr == c))
        if name == "kmnist":      # 300 validation, 300 in-distribution test and 5,400 training images per class
            val.append(idx[:300]); idt.append(idx[300:600]); keep.append(idx[600:6000])
        else:                     # EMNIST: 120 validation, 1,200 training and 100 in-distribution test images per class
            val.append(idx[:120]); keep.append(idx[120:1320]); idt.append(idx[1320:1420])
    val, idt, keep = (np.sort(np.concatenate(v)) for v in (val, idt, keep))
    f = lambda x: (x.reshape(len(x), -1).astype(np.float32) / 255.0)
    return {"xtr": f(xtr[keep]), "ytr": ytr[keep].astype(np.int64),
            "xva": f(xtr[val]), "yva": ytr[val].astype(np.int64),
            "xid": f(xtr[idt]), "yid": ytr[idt].astype(np.int64),
            "xte": f(xte), "yte": yte.astype(np.int64), "classes": classes}


def val_subset(yva, frac: float, seed: int, min_per_class: int = 5) -> np.ndarray:
    """Validation images of a run that trains on a fraction of the training set: the same fraction of every class,
    at least five images per class (all of them at the full training set)."""
    if frac >= 1.0:
        return np.arange(len(yva))
    rng = np.random.default_rng(60_000 + seed)
    out = []
    for c in np.unique(yva):
        idx = np.flatnonzero(yva == c)
        out.append(rng.choice(idx, min(len(idx), max(min_per_class, int(round(frac * len(idx))))), replace=False))
    return np.sort(np.concatenate(out))


def train_subset(y, frac: float, seed: int) -> np.ndarray:
    """Stratified subset with the given fraction of every class."""
    if frac >= 1.0:
        return np.arange(len(y))
    rng = np.random.default_rng(30_000 + seed)
    out = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        out.append(rng.choice(idx, max(1, int(round(frac * len(idx)))), replace=False))
    out = np.concatenate(out)
    rng.shuffle(out)
    return out


def stratified_subset(y, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(40_000 + seed)
    classes = np.unique(y)
    per = n // len(classes)
    out = np.concatenate([rng.choice(np.flatnonzero(y == c), per, replace=False) for c in classes])
    return np.sort(out)


# ----------------------------------------------------------------------------
# Corruptions: x is (n, 784) float32 in [0, 1]; every function returns a copy
# ----------------------------------------------------------------------------
def gaussian_noise(x, sigma, rng):
    return np.clip(x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32), 0.0, 1.0)


def salt_pepper(x, p, rng):
    out = x.copy()
    u = rng.random(x.shape)
    out[u < p / 2] = 0.0
    out[(u >= p / 2) & (u < p)] = 1.0
    return out


def patch_occlusion(x, size, rng):
    """Erase one random size x size square (fully inside the image) per image."""
    if size == 0:
        return x.copy()
    out = x.reshape(-1, 28, 28).copy()
    r = rng.integers(0, 28 - size + 1, size=len(out))
    c = rng.integers(0, 28 - size + 1, size=len(out))
    for i in range(len(out)):
        out[i, r[i]:r[i] + size, c[i]:c[i] + size] = 0.0
    return out.reshape(len(out), -1)


def pixel_mask(x, frac, rng):
    """Random feature masking: set a random fraction of pixels to zero."""
    out = x.copy()
    out[rng.random(x.shape) < frac] = 0.0
    return out


CORRUPTIONS = {
    "gaussian": (gaussian_noise, [0.1, 0.2, 0.3, 0.5]),
    "saltpepper": (salt_pepper, [0.05, 0.1, 0.2, 0.3]),
    "patch": (patch_occlusion, [4, 8, 12, 16]),
    "pixelmask": (pixel_mask, [0.1, 0.25, 0.5, 0.75]),
}
TRAINTEST = [("gaussian", 0.5), ("patch", 16), ("pixelmask", 0.5)]


def corrupt(x, kind, level, seed, split: int = 0):
    """Deterministic corruption; `split` separates the draws: 0 training, 1 validation, 2 stress images of the
    official test split, 3 stress images of the in-distribution test set."""
    fn, _ = CORRUPTIONS[kind]
    rng = np.random.default_rng([50_000, seed, split, int(1000 * float(level)),
                                 list(CORRUPTIONS).index(kind)])
    return fn(x, level, rng)


# ----------------------------------------------------------------------------
# Cross-split experiment (E5): folds of the official test split and matched samples of the training set
# ----------------------------------------------------------------------------
SPLIT_FOLDS = 5
SPLIT_PER_CLASS = {"kmnist": {"train": 750, "val": 50}, "emnist": {"train": 300, "val": 20}}


def test_folds(yte, n_folds: int = SPLIT_FOLDS) -> np.ndarray:
    """Stratified folds of the official test split: the fold (0 .. n_folds - 1) of every image."""
    rng = np.random.default_rng(DATA_SEED + 1)
    fold = np.empty(len(yte), dtype=np.int8)
    for c in np.unique(yte):
        idx = rng.permutation(np.flatnonzero(yte == c))
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


def per_class_sample(y, n_per_class: int, seed: int, among=None) -> np.ndarray:
    """n_per_class images of every class, drawn without replacement (from the indices `among` if given)."""
    rng = np.random.default_rng(seed)
    pool = np.arange(len(y)) if among is None else np.asarray(among)
    out = [rng.choice(pool[y[pool] == c], n_per_class, replace=False) for c in np.unique(y)]
    return np.sort(np.concatenate(out))
