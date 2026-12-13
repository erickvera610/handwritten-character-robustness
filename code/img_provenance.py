"""Provenance check of the two dataset copies used in Paper B.

    python code/img_provenance.py

The study reads Kuzushiji-MNIST and EMNIST-Balanced from copies on the Hugging Face Hub (shared/hf_manifest.json
gives their revisions and SHA-256 sums). This script checks that the copies carry the official splits:
  * the number of images per class in the official training and test splits;
  * KMNIST: the nearest-neighbour baseline of the dataset's repository (benchmarks/kuzushiji_mnist_knn.py:
    KNeighborsClassifier(n_neighbors=4, weights='distance') trained on the 60,000 official training images),
    whose script reports about 92.10 % on the official test split;
  * EMNIST-Balanced: a least-squares linear classifier on one-hot targets, trained on the 112,800 official
    training images, next to the 50.93 % that Cohen et al. (2017) report for their linear classifier (the two
    need not agree exactly, because the details of that classifier are not given).
Writes results/provenance.json.
"""
import json
import os
import sys
import time

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_data as ID  # noqa: E402

DATA = os.path.join(os.environ["CS_WORKDIR"], ".cache", "data")
out = {}
t0 = time.time()
sklearn.set_config(working_memory=256)
# ---- KMNIST: official splits and the 4-nearest-neighbour baseline of the dataset's repository
d = os.path.join(DATA, "tanganke__kmnist")
xtr, ytr = ID._decode_parquet(os.path.join(d, "kmnist__train-00000-of-00001.parquet"))
xte, yte = ID._decode_parquet(os.path.join(d, "kmnist__test-00000-of-00001.parquet"))
clf = KNeighborsClassifier(n_neighbors=4, weights="distance", n_jobs=1).fit(xtr.reshape(-1, 784), ytr)
acc = float(clf.score(xte.reshape(-1, 784), yte))
out["kmnist"] = {"train_images": int(len(ytr)), "test_images": int(len(yte)), "train_per_class": sorted(set(np.bincount(ytr).tolist())),
                 "test_per_class": sorted(set(np.bincount(yte).tolist())), "knn4_distance_weighted_test_accuracy": 100 * acc,
                 "repository_script_reports": 92.10, "pixel_range": [int(xtr.min()), int(xtr.max())]}
print("KMNIST", out["kmnist"], round(time.time() - t0), "s", flush=True)
# ---- EMNIST-Balanced: official splits and a least-squares linear classifier
d = os.path.join(DATA, "Royc30ne__emnist-balanced")
xtr = ID._idx(os.path.join(d, "emnist-balanced-train-images-idx3-ubyte.gz")).reshape(-1, 784)
ytr = ID._idx(os.path.join(d, "emnist-balanced-train-labels-idx1-ubyte.gz")).astype(int)
xte = ID._idx(os.path.join(d, "emnist-balanced-test-images-idx3-ubyte.gz")).reshape(-1, 784)
yte = ID._idx(os.path.join(d, "emnist-balanced-test-labels-idx1-ubyte.gz")).astype(int)


def design(x):
    return np.hstack([x.astype(np.float64) / 255.0, np.ones((len(x), 1))])


G, H = np.zeros((785, 785)), np.zeros((785, 47))
for s_ in range(0, len(xtr), 8000):  # normal equations in chunks, to keep the memory small
    A = design(xtr[s_:s_ + 8000])
    G += A.T @ A
    H += A.T @ np.eye(47)[ytr[s_:s_ + 8000]]
Wt = np.linalg.solve(G + 1e-8 * np.eye(785), H)
acc_ls = float(np.mean(np.concatenate([(design(xte[s_:s_ + 8000]) @ Wt).argmax(1) for s_ in range(0, len(xte), 8000)]) == yte))
mapping = np.loadtxt(os.path.join(d, "emnist-balanced-mapping.txt"), dtype=int)
out["emnist"] = {"train_images": int(len(ytr)), "test_images": int(len(yte)), "train_per_class": sorted(set(np.bincount(ytr).tolist())),
                 "test_per_class": sorted(set(np.bincount(yte).tolist())), "classes": "".join(chr(c) for _, c in sorted(mapping.tolist())),
                 "least_squares_linear_test_accuracy": 100 * acc_ls, "cohen_2017_linear_classifier": 50.93}
print("EMNIST", out["emnist"], round(time.time() - t0), "s", flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "provenance.json"), "w"), indent=1)
