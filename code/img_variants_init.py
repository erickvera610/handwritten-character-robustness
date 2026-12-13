"""Sensitivity of the glyph-variant standardisation to the initialisation of k-means (Paper B, one dataset per process).

    DATASET=kmnist python code/img_variants_init.py        (after code/run_images.py)

code/img_variants.py groups half of the training images of every class into K variants with one k-means
initialisation (random_state = K, best of three starts) and reports the part of the gap between the two test sets
that the mixture of the variants accounts for, with a percentile interval over the official test images. This script
repeats the clustering and the standardisation with ten further initialisations (random_state = 1000 * K + r,
r = 0..9, best of three starts each), with the same halves of the training images, and reports for every K and model
the part explained under each initialisation. Output: results/variants_init.csv (one row per dataset, K, model and
initialisation; r = -1 is the initialisation of code/img_variants.py).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_data as ID  # noqa: E402
import img_experiments as IX  # noqa: E402

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
B_RES = os.path.join(ROOT, "results")
B_CACHE = os.path.join(W, ".cache", "paperB")
ds = os.environ["DATASET"]
MODELS = IX.MODELS
KS = [4, 8, 16, 32]
INITS = [-1] + list(range(10))
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
correct = {(m_, es): np.mean([np.load(IX.pred_path(B_CACHE, ds, "curve", s, "f1"))[f"{m_}__{es}"] == y for s in IX.SEEDS], axis=0)
           for m_ in MODELS for es, y in (("id", d["yid"]), ("test", d["yte"]))}
rows = []
for K in KS:
    for r in INITS:
        p_ref = np.zeros((nc, K))
        assign = np.empty(len(d["yte"]), dtype=int)
        for c in range(nc):
            tr = np.flatnonzero(d["ytr"] == c)
            perm = np.random.default_rng([7, c]).permutation(tr)  # the same halves as code/img_variants.py
            fit_half, ref_half = perm[:len(perm) // 2], perm[len(perm) // 2:]
            km = KMeans(n_clusters=K, n_init=3, random_state=K if r < 0 else 1000 * K + r).fit(d["xtr"][fit_half])
            p_ref[c] = np.bincount(km.predict(d["xtr"][ref_half]), minlength=K) / len(ref_half)
            m_ = np.flatnonzero(d["yte"] == c)
            assign[m_] = km.predict(d["xte"][m_])
        cell = d["yte"] * K + assign
        den = np.bincount(cell, minlength=nc * K).astype(float)
        pi = (p_ref / nc).ravel()
        ok = den > 0
        for m2 in MODELS:
            cr = correct[(m2, "test")]
            num = np.bincount(cell, weights=cr, minlength=nc * K)
            std = float((pi[ok] * num[ok] / den[ok]).sum() / pi[ok].sum())
            plain, a_id = float(cr.mean()), float(correct[(m2, "id")].mean())
            rows.append({"dataset": ds, "K": K, "init": r, "model": m2, "gap": 100 * (a_id - plain), "gap_explained_by_variants": 100 * (std - plain),
                         "empty_cells": int((~ok).sum())})
    print(ds, "K", K, "done", round(time.time() - t0), "s", flush=True)
out = os.path.join(B_RES, "variants_init.csv")
new = pd.DataFrame(rows)
if os.path.exists(out):
    old = pd.read_csv(out)
    new = pd.concat([old[old.dataset != ds], new], ignore_index=True)
new.to_csv(out, index=False)
s = new[new.dataset == ds].groupby(["K", "model"]).gap_explained_by_variants.agg(["min", "median", "max"]).round(2)
print(s.to_string(), flush=True)
print(ds, "VARIANTS INIT DONE", round(time.time() - t0), "s", flush=True)
