"""What differs between the official test split and the training split? Two descriptive analyses that use the
images and, for the second, the saved predictions of the reference models (Paper B, one dataset per process).

    DATASET=kmnist python code/img_variants.py        (after code/run_images.py)

1. Simple image descriptors. Eight scalar descriptors of every image: mean intensity; share of bright pixels
   (above 0.5); share of the non-background pixels (above 0.05) that are not bright, a measure of soft strokes;
   mean intensity of the two-pixel frame of the image; height and width of the bounding box of the bright pixels;
   mean absolute difference between neighbouring pixels; number of connected components of the bright pixels.
   For every descriptor, the area under the ROC curve for telling official test images from training images
   (as many training images per class as the official test split has), over all images and as the mean of the
   within-class areas, with a percentile interval from 1,000 resamples of the images; the same for the
   in-distribution test set against other training images, as a control. A logistic regression on the eight
   standardised descriptors, with five-fold cross-validation, gives the area that the descriptors reach together.
2. Glyph variants. Within every class, half of the training images are grouped by k-means into K variants
   (K = 4, 8, 16, 32; three initialisations; the centroids use no test image). The other half of the training images,
   the in-distribution test images and the official test images are assigned to the nearest centroid. Compared are
   (a) the shares of the variants in the three sets (total variation distance to the second half of the training
   images, mean over classes; for the official test split also at the size of the in-distribution test set, mean
   over 200 random subsets); (b) the accuracy of the reference models (full training set, mean over seeds) on the
   official test split when its images are weighted so that every class has the variant shares of the training
   images. The difference between that standardised accuracy and the plain accuracy is the part of the gap that
   the mixture of the variants explains; a percentile interval comes from 2,000 resamples of the official test
   images with the variants held fixed. (c) Are the variants that the official test split holds more of the
   harder ones? Over the variants, the Spearman correlation between the logarithm of the ratio of the shares
   (official test split over training images) and the accuracy of every model on the in-distribution test images
   of the variant, and the accuracy on the in-distribution test images of the variants with a ratio above and
   below one.
Writes results/descriptors.csv, results/variants_tv.csv, results/variants_gap.csv, results/variants_clusters.csv,
results/variants_difficulty.csv
and $CS_WORKDIR/.cache/paperB/variants_<dataset>.npz (centroids, for a figure). Rows of the other dataset are kept.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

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
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
n_id_c, n_te_c = len(d["yid"]) // nc, len(d["yte"]) // nc


def merge_write(rows, name):
    path = os.path.join(B_RES, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old.dataset != ds], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def auc(score, label):
    """Area under the ROC curve from ranks (ties get the mean rank): P(score of source 1 > score of source 0)."""
    r = rankdata(score)
    n1 = int(label.sum())
    n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def auc_ci(score, label, cls, reps=1000, seed=0):
    rng = np.random.default_rng([20261212, 77, seed])
    i1, i0 = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
    b = np.empty(reps)
    for r_ in range(reps):
        ix = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        b[r_] = auc(score[ix], label[ix])
    within = float(np.mean([auc(score[cls == c], label[cls == c]) for c in np.unique(cls)]))
    return auc(score, label), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), within


# ---------------------------------------------------------------- 1. simple image descriptors
NAMES = ["mean intensity", "share of bright pixels", "share of soft pixels", "intensity of the frame", "height of the bounding box",
         "width of the bounding box", "mean difference between neighbouring pixels", "connected components"]


def descriptors(x):
    im = x.reshape(-1, 28, 28)
    bright = im > 0.5
    nonbg = im > 0.05
    frame = np.ones((28, 28), bool)
    frame[2:-2, 2:-2] = False
    rows_, cols_ = bright.any(axis=2), bright.any(axis=1)
    first = lambda a: np.where(a.any(axis=1), a.argmax(axis=1), 0)                      # noqa: E731
    last = lambda a: np.where(a.any(axis=1), a.shape[1] - 1 - a[:, ::-1].argmax(axis=1), -1)  # noqa: E731
    grad = 0.5 * (np.abs(np.diff(im, axis=1)).mean(axis=(1, 2)) + np.abs(np.diff(im, axis=2)).mean(axis=(1, 2)))
    comp = np.array([ndimage.label(b_)[1] for b_ in bright], dtype=float)
    return np.column_stack([im.mean(axis=(1, 2)), bright.mean(axis=(1, 2)),
                            (nonbg & ~bright).sum(axis=(1, 2)) / np.maximum(nonbg.sum(axis=(1, 2)), 1),
                            im[:, frame].mean(axis=1), (last(rows_) - first(rows_) + 1) / 28.0, (last(cols_) - first(cols_) + 1) / 28.0,
                            grad, comp])


p_te = ID.per_class_sample(d["ytr"], n_te_c, 140_000)                       # training images, as many per class as the official test split
p_id = ID.per_class_sample(d["ytr"], n_id_c, 140_001)                       # training images, as many per class as the in-distribution test set
F = {"test": descriptors(d["xte"]), "id": descriptors(d["xid"]), "p_te": descriptors(d["xtr"][p_te]), "p_id": descriptors(d["xtr"][p_id])}
Y = {"test": d["yte"], "id": d["yid"], "p_te": d["ytr"][p_te], "p_id": d["ytr"][p_id]}
print(ds, "descriptors computed", round(time.time() - t0), "s", flush=True)
rows = []


def cv_lr_scores(x, lab, strat, seed, folds=5):
    rng = np.random.default_rng([9, seed])
    fold = np.empty(len(x), dtype=int)
    for s_ in np.unique(strat):
        ix = rng.permutation(np.flatnonzero(strat == s_))
        fold[ix] = np.arange(len(ix)) % folds
    out = np.empty(len(x))
    for f_ in range(folds):
        tr, te = fold != f_, fold == f_
        mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0) + 1e-9
        clf = LogisticRegression(C=1.0, max_iter=500).fit((x[tr] - mu) / sd, lab[tr])
        out[te] = clf.decision_function((x[te] - mu) / sd)
    return out


for task, a, b in (("official test split vs training set", "test", "p_te"), ("in-distribution test set vs training set", "id", "p_id")):
    lab = np.r_[np.ones(len(F[a]), int), np.zeros(len(F[b]), int)]
    cls = np.r_[Y[a], Y[b]]
    sd_pool = np.vstack([F[a], F[b]]).std(axis=0) + 1e-12
    for j, name in enumerate(NAMES):
        sc = np.r_[F[a][:, j], F[b][:, j]]
        est, lo, hi, within = auc_ci(sc, lab, cls, seed=j)
        rows.append({"dataset": ds, "task": task, "descriptor": name, "mean_source": float(F[a][:, j].mean()), "mean_training": float(F[b][:, j].mean()),
                     "standardised_difference": float((F[a][:, j].mean() - F[b][:, j].mean()) / sd_pool[j]), "auc": est, "ci95_lo": lo, "ci95_hi": hi,
                     "auc_within_class_mean": within, "n_per_source": len(F[a])})
    sc = cv_lr_scores(np.vstack([F[a], F[b]]), lab, 2 * cls + lab, 0)
    est, lo, hi, within = auc_ci(sc, lab, cls, seed=99)
    rows.append({"dataset": ds, "task": task, "descriptor": "all eight (logistic regression, cross-validated)", "mean_source": np.nan, "mean_training": np.nan,
                 "standardised_difference": np.nan, "auc": est, "ci95_lo": lo, "ci95_hi": hi, "auc_within_class_mean": within, "n_per_source": len(F[a])})
de = merge_write(rows, "descriptors.csv")
print(de[de.dataset == ds][["task", "descriptor", "standardised_difference", "auc", "ci95_lo", "ci95_hi", "auc_within_class_mean"]].round(3).to_string(), flush=True)

# ---------------------------------------------------------------- 2. glyph variants
correct = {(m_, es): np.mean([np.load(IX.pred_path(B_CACHE, ds, "curve", s, "f1"))[f"{m_}__{es}"] == y for s in IX.SEEDS], axis=0)
           for m_ in MODELS for es, y in (("id", d["yid"]), ("test", d["yte"]))}
tv_rows, gap_rows, cl_rows, cent = [], [], [], {}
rng = np.random.default_rng([20261212, 78])
R = 2000
for K in KS:
    assign = {es: np.empty(len(y), dtype=int) for es, y in (("id", d["yid"]), ("test", d["yte"]))}
    p_ref = np.zeros((nc, K))
    tv = {"id": [], "test": [], "test_at_id_size": []}
    for c in range(nc):
        tr = np.flatnonzero(d["ytr"] == c)
        perm = np.random.default_rng([7, c]).permutation(tr)
        fit_half, ref_half = perm[:len(perm) // 2], perm[len(perm) // 2:]
        km = KMeans(n_clusters=K, n_init=3, random_state=K).fit(d["xtr"][fit_half])
        cent[f"K{K}_c{c}"] = km.cluster_centers_.astype(np.float32)
        p_ref[c] = np.bincount(km.predict(d["xtr"][ref_half]), minlength=K) / len(ref_half)
        sh = {}
        for es, x, y in (("id", d["xid"], d["yid"]), ("test", d["xte"], d["yte"])):
            m_ = np.flatnonzero(y == c)
            a_ = km.predict(x[m_])
            assign[es][m_] = a_
            sh[es] = np.bincount(a_, minlength=K) / len(a_)
            tv[es].append(0.5 * np.abs(sh[es] - p_ref[c]).sum())
        a_te = assign["test"][d["yte"] == c]
        tv["test_at_id_size"].append(np.mean([0.5 * np.abs(np.bincount(rng.choice(a_te, n_id_c, replace=False), minlength=K) / n_id_c - p_ref[c]).sum()
                                              for _ in range(200)]))
        for k_ in range(K):
            mt = (d["yte"] == c) & (assign["test"] == k_)
            mi = (d["yid"] == c) & (assign["id"] == k_)
            cl_rows.append({"dataset": ds, "K": K, "class": d["classes"][c], "variant": k_, "share_training": p_ref[c, k_], "share_id": sh["id"][k_],
                            "share_test": sh["test"][k_], "n_test": int(mt.sum()), "n_id": int(mi.sum()),
                            **{f"acc_test_{m2}": (100 * float(correct[(m2, "test")][mt].mean()) if mt.any() else np.nan) for m2 in MODELS},
                            **{f"acc_id_{m2}": (100 * float(correct[(m2, "id")][mi].mean()) if mi.any() else np.nan) for m2 in MODELS}})
    tv_rows.append({"dataset": ds, "K": K, "tv_id": float(np.mean(tv["id"])), "tv_test": float(np.mean(tv["test"])),
                    "tv_test_at_id_size": float(np.mean(tv["test_at_id_size"])), "n_id_per_class": n_id_c, "n_test_per_class": n_te_c})
    # standardisation: the official test images weighted to the variant shares of the training images
    cell = d["yte"] * K + assign["test"]
    M = np.zeros((len(cell), nc * K), dtype=np.float32)
    M[np.arange(len(cell)), cell] = 1.0
    pi = (p_ref / nc).ravel()
    Wt = rng.multinomial(len(cell), np.full(len(cell), 1.0 / len(cell)), size=R).astype(np.float32)
    den_b = Wt @ M
    den = M.sum(axis=0)
    empty = int((den == 0).sum())
    for m2 in MODELS:
        cr = correct[(m2, "test")].astype(np.float32)
        num, num_b = cr @ M, Wt @ (M * cr[:, None])
        ok = den > 0
        std = float((pi[ok] * num[ok] / den[ok]).sum() / pi[ok].sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            okb = den_b > 0
            std_b = np.where(okb, pi[None, :] * num_b / np.where(okb, den_b, 1), 0).sum(axis=1) / (okb * pi[None, :]).sum(axis=1)
        plain, plain_b = float(cr.mean()), (Wt @ cr) / len(cr)
        a_id = float(correct[(m2, "id")].mean())
        ex_b = 100 * (std_b - plain_b)
        gap_rows.append({"dataset": ds, "K": K, "model": m2, "acc_id": 100 * a_id, "acc_test": 100 * plain, "acc_test_standardised": 100 * std,
                         "gap": 100 * (a_id - plain), "gap_explained_by_variants": 100 * (std - plain), "explained_lo": float(np.percentile(ex_b, 2.5)),
                         "explained_hi": float(np.percentile(ex_b, 97.5)), "gap_within_variants": 100 * (a_id - std), "empty_cells": empty})
    print(ds, "K", K, "done", round(time.time() - t0), "s", flush=True)
np.savez_compressed(os.path.join(B_CACHE, f"variants_{ds}.npz"), **cent)
tvd = merge_write(tv_rows, "variants_tv.csv")
gp = merge_write(gap_rows, "variants_gap.csv")
cl = merge_write(cl_rows, "variants_clusters.csv")
# (c) are the variants that the official test split holds more of the harder ones?
from scipy.stats import spearmanr  # noqa: E402

hard_rows = []
cl = cl[cl.dataset == ds]
for K in KS:
    t = cl[(cl.K == K) & (cl.n_id > 0) & (cl.share_test > 0) & (cl.share_training > 0)]
    lr_ = np.log(t.share_test / t.share_training)
    over = lr_ > 0
    for m2 in MODELS:
        rho, p_ = spearmanr(lr_, t[f"acc_id_{m2}"])
        w = t.n_id.to_numpy(float)
        a = t[f"acc_id_{m2}"].to_numpy(float)
        hard_rows.append({"dataset": ds, "K": K, "model": m2, "variants": len(t), "variants_over": int(over.sum()), "spearman": float(rho), "p": float(p_),
                          "share_test_in_over": float(t.share_test[over].sum() / nc), "share_training_in_over": float(t.share_training[over].sum() / nc),
                          "acc_id_over": float((w[over] * a[over]).sum() / w[over].sum()), "acc_id_under": float((w[~over] * a[~over]).sum() / w[~over].sum())})
hd = merge_write(hard_rows, "variants_difficulty.csv")
print(hd[hd.dataset == ds].round(3).to_string(), flush=True)
print(tvd[tvd.dataset == ds].round(4).to_string(), flush=True)
print(gp[gp.dataset == ds].round(2).to_string(), flush=True)
print(ds, "VARIANTS DONE", round(time.time() - t0), "s", flush=True)
