"""How does the official test split differ from the official training split? (Paper B, one dataset per process)

    DATASET=kmnist python code/img_shift.py        (after code/run_images.py)

Three diagnostics that use the images and no trained model of the study, and one that uses the saved predictions.
1. Domain classifier. A small CNN (the architecture of the study, two outputs) is trained to tell images of
   the official test split (source T) from images of the training set (source P), with the same number of
   images per class from both sources and five-fold cross-validation; the out-of-fold scores give the area
   under the ROC curve, over all images and within each class. Control: the in-distribution test set against
   other images of the training set, with the same sizes. A logistic regression on the pixels is run as a
   linear check. An AUC of 0.5 means that the two sources cannot be told apart.
2. Novelty by nearest neighbour. For every image, the Euclidean distance to the nearest image of its class in
   a reference set. With the training set as reference, the 95th percentile of the distances of the
   in-distribution test images (per class) is the threshold beyond which an image counts as far from the
   training set; under exchangeability 5 % of the official test images would lie beyond it. The reverse
   direction uses the folds of the cross-split experiment: the reference is the official test split without one
   fold, the threshold comes from the held-out fold, and the in-distribution test images are the queries; the
   forward direction is repeated with a reference of the same size drawn from the training set.
3. Accuracy by distance. The official test images and the in-distribution test images are placed in the same
   bins of distance to the nearest training image of their class (deciles of the in-distribution distances, and
   one bin beyond the 95th percentile), and the accuracy of the reference models (full training set, mean over
   seeds, saved predictions) is given per bin and source. If the two sources have the same accuracy at the same
   distance, the gap between them is a matter of how far the official test images lie from the training set.
4. Accuracy by domain score. The domain classifier of point 1 is trained again on the whole official test split
   against as many images of the training set (five folds, a budget of twelve passes over the training folds).
   Every official test image gets its out-of-fold score; the in-distribution test images, which take no part in
   that training, get the mean score of the five fold models. Both sets are placed in the same bins of the score
   (deciles of the in-distribution scores, and one bin beyond their 95th percentile), and the accuracy of the
   reference models is given per bin and source. This asks whether the official test images that look like
   training images are classified as well as held-out training images.
5. For a figure: per class, the official test images with the lowest and the highest domain score.
Writes results/shift_domain.csv, results/shift_novelty.csv, results/shift_distance_accuracy.csv,
results/shift_distance_summary.csv, results/shift_score_accuracy.csv, results/shift_score_summary.csv and
$CS_WORKDIR/.cache/paperB/shift_examples_<dataset>.npz. Rows of the other dataset in the CSV files are kept.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_data as ID  # noqa: E402
import img_experiments as IX  # noqa: E402
import img_models as IM  # noqa: E402

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
B_RES = os.path.join(ROOT, "results")
B_CACHE = os.path.join(W, ".cache", "paperB")
ds = os.environ["DATASET"]
MODELS = IX.MODELS
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
n_id = len(d["yid"]) // nc  # images per class of the in-distribution test set
torch.set_num_threads(1)


def merge_write(rows, name):
    path = os.path.join(B_RES, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old.dataset != ds], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def auc(score, label):
    """Area under the ROC curve from ranks (ties get the mean rank)."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s_sorted = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    n1 = int(label.sum())
    n0 = len(label) - n1
    return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def boot_auc(score, label, cls, reps=2000, seed=0):
    """Estimate, percentile interval over images (resampled within source) and the mean of the within-class AUCs."""
    rng = np.random.default_rng([20261212, seed])
    i1, i0 = np.flatnonzero(label == 1), np.flatnonzero(label == 0)
    b = np.empty(reps)
    for r in range(reps):
        ix = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        b[r] = auc(score[ix], label[ix])
    within = [auc(score[cls == c], label[cls == c]) for c in np.unique(cls)]
    return auc(score, label), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float(np.mean(within)), float(np.min(within)), float(np.max(within))


def cnn_scores(x, lab, strat, seed, updates=400, batch=128, folds=5, extra=None):
    """Out-of-fold scores (logit of source 1 minus logit of source 0) of a CNN domain classifier. With `extra`
    (images outside the cross-validation), also their scores, averaged over the fold models."""
    rng = np.random.default_rng([7, seed])
    fold = np.empty(len(x), dtype=int)
    for s_ in np.unique(strat):
        ix = rng.permutation(np.flatnonzero(strat == s_))
        fold[ix] = np.arange(len(ix)) % folds
    out = np.empty(len(x))
    ext = np.zeros(len(extra)) if extra is not None else None
    for f in range(folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        torch.manual_seed(1000 * seed + f)
        net = IM.CNNNet(2)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt, yt = torch.from_numpy(x[tr]), torch.from_numpy(lab[tr].astype(np.int64))
        net.train()
        for _ in range(updates):
            b_ = torch.from_numpy(rng.choice(len(tr), batch, replace=False))
            opt.zero_grad()
            nn.functional.cross_entropy(net(xt[b_]), yt[b_]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z = net(torch.from_numpy(x[te])).numpy()
            if extra is not None:
                ze = np.vstack([net(torch.from_numpy(extra[i_:i_ + 4096])).numpy() for i_ in range(0, len(extra), 4096)])
                ext += (ze[:, 1] - ze[:, 0]) / folds
        out[te] = z[:, 1] - z[:, 0]
    return out if extra is None else (out, ext)


def lr_scores(x, lab, strat, seed, folds=5):
    rng = np.random.default_rng([8, seed])
    fold = np.empty(len(x), dtype=int)
    for s_ in np.unique(strat):
        ix = rng.permutation(np.flatnonzero(strat == s_))
        fold[ix] = np.arange(len(ix)) % folds
    out = np.empty(len(x))
    for f in range(folds):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        m = LogisticRegression(C=0.01, max_iter=500).fit(x[tr], lab[tr])
        out[te] = m.decision_function(x[te])
    return out


# ---------------------------------------------------------------- 1. domain classifier
t_s = ID.per_class_sample(d["yte"], n_id, 110_000)              # official test images, as many per class as the ID test set
p_a = ID.per_class_sample(d["ytr"], n_id, 110_001)              # training images compared with the official test images
p_b = ID.per_class_sample(d["ytr"], n_id, 110_002, among=np.setdiff1d(np.arange(len(d["ytr"])), p_a))  # control
tasks = {"official test split vs training set": (d["xte"][t_s], d["yte"][t_s], d["xtr"][p_a], d["ytr"][p_a]),
         "in-distribution test set vs training set": (d["xid"], d["yid"], d["xtr"][p_b], d["ytr"][p_b])}
dom_rows = []
for task, (x1, c1, x0, c0) in tasks.items():
    x = np.vstack([x1, x0]).astype(np.float32)
    lab = np.r_[np.ones(len(x1), int), np.zeros(len(x0), int)]
    cls = np.r_[c1, c0]
    strat = 2 * cls + lab
    for name, fn in (("CNN", cnn_scores), ("LR", lr_scores)):
        sc = fn(x, lab, strat, 0)
        a, lo, hi, wm, wmin, wmax = boot_auc(sc, lab, cls)
        dom_rows.append({"dataset": ds, "task": task, "classifier": name, "n_per_source": len(x1), "auc": a, "ci95_lo": lo, "ci95_hi": hi,
                         "auc_within_class_mean": wm, "auc_within_class_min": wmin, "auc_within_class_max": wmax})
        print(ds, "domain", task, name, "AUC", round(a, 4), [round(lo, 4), round(hi, 4)], "within class", round(wm, 4), round(time.time() - t0), "s", flush=True)
merge_write(dom_rows, "shift_domain.csv")


# ---------------------------------------------------------------- 2. novelty by nearest neighbour
def nn_dist(ref_x, ref_y, q_x, q_y):
    """Distance of every query image to the nearest reference image of its class."""
    out = np.empty(len(q_x))
    for c in range(nc):
        m = q_y == c
        if m.any():
            out[m] = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(ref_x[ref_y == c]).kneighbors(q_x[m])[0][:, 0]
    return out


def thresholds(dist, y, q=95):
    return np.array([np.percentile(dist[y == c], q) for c in range(nc)])


d_id = nn_dist(d["xtr"], d["ytr"], d["xid"], d["yid"])      # full training set as reference
d_te = nn_dist(d["xtr"], d["ytr"], d["xte"], d["yte"])
thr = thresholds(d_id, d["yid"])
far_te = d_te > thr[d["yte"]]
far_id = d_id > thr[d["yid"]]
nov_rows = [{"dataset": ds, "reference": "training set (full)", "n_ref_per_class": int(len(d["ytr"]) / nc), "query": "official test split",
             "threshold_from": "in-distribution test set", "share_far": float(far_te.mean()), "median_distance": float(np.median(d_te)),
             "median_distance_threshold_set": float(np.median(d_id)), "fold": -1}]
fold = ID.test_folds(d["yte"])
n_ref = ID.SPLIT_PER_CLASS[ds]["train"] + ID.SPLIT_PER_CLASS[ds]["val"]   # images per class of the official test split outside a fold
for j in range(ID.SPLIT_FOLDS):
    ev, rest = np.flatnonzero(fold == j), np.flatnonzero(fold != j)
    # reverse: the official test split (without fold j) as reference; held-out fold sets the threshold; ID images are queries
    dt_own = nn_dist(d["xte"][rest], d["yte"][rest], d["xte"][ev], d["yte"][ev])
    dt_id = nn_dist(d["xte"][rest], d["yte"][rest], d["xid"], d["yid"])
    th = thresholds(dt_own, d["yte"][ev])
    nov_rows.append({"dataset": ds, "reference": "official test split (four folds)", "n_ref_per_class": n_ref, "query": "in-distribution test set",
                     "threshold_from": "held-out fold of the official test split", "share_far": float((dt_id > th[d["yid"]]).mean()),
                     "median_distance": float(np.median(dt_id)), "median_distance_threshold_set": float(np.median(dt_own)), "fold": j})
    # forward at the same reference size: a sample of the training set as reference
    pr = ID.per_class_sample(d["ytr"], n_ref, 120_000 + j)
    dp_own = nn_dist(d["xtr"][pr], d["ytr"][pr], d["xid"], d["yid"])
    dp_te = nn_dist(d["xtr"][pr], d["ytr"][pr], d["xte"][ev], d["yte"][ev])
    th = thresholds(dp_own, d["yid"])
    nov_rows.append({"dataset": ds, "reference": "training set (sample)", "n_ref_per_class": n_ref, "query": "official test split (one fold)",
                     "threshold_from": "in-distribution test set", "share_far": float((dp_te > th[d["yte"][ev]]).mean()),
                     "median_distance": float(np.median(dp_te)), "median_distance_threshold_set": float(np.median(dp_own)), "fold": j})
nov = merge_write(nov_rows, "shift_novelty.csv")
print(nov[nov.dataset == ds].groupby(["reference", "query"])[["share_far", "median_distance", "median_distance_threshold_set"]].mean().round(3).to_string(), flush=True)

# ---------------------------------------------------------------- 3. accuracy of the reference models by distance
edges = np.array([np.percentile(d_id, q) for q in range(10, 100, 10)])  # deciles of the ID distances (all classes pooled)
p95 = float(np.percentile(d_id, 95))


def dbin(dist):
    b = np.searchsorted(edges, dist, side="right")   # 0 .. 9
    return np.where(dist > p95, 10, b)                # 10: beyond the 95th percentile of the ID distances


bins = {"id": dbin(d_id), "test": dbin(d_te)}
ys = {"id": d["yid"], "test": d["yte"]}
acc_rows = []
correct = {}
for model in MODELS:
    for es in ("id", "test"):
        c = np.mean([np.load(IX.pred_path(B_CACHE, ds, "curve", s, "f1"))[f"{model}__{es}"] == ys[es] for s in IX.SEEDS], axis=0)
        correct[(model, es)] = c
        for b in range(11):
            m = bins[es] == b
            acc_rows.append({"dataset": ds, "model": model, "source": es, "bin": b, "n": int(m.sum()), "share": float(m.mean()),
                             "accuracy": float(c[m].mean()) if m.any() else np.nan})
da = merge_write(acc_rows, "shift_distance_accuracy.csv")
# how much of the gap is a matter of distance: the official test images re-weighted to the distance bins of the ID images
sum_rows = []
for model in MODELS:
    a_id, a_te = correct[(model, "id")].mean(), correct[(model, "test")].mean()
    w_id = np.bincount(bins["id"], minlength=11) / len(bins["id"])
    te_bin_acc = np.array([correct[(model, "test")][bins["test"] == b].mean() if (bins["test"] == b).any() else np.nan for b in range(11)])
    id_bin_acc = np.array([correct[(model, "id")][bins["id"] == b].mean() if (bins["id"] == b).any() else np.nan for b in range(11)])
    w_te = np.bincount(bins["test"], minlength=11) / len(bins["test"])
    a_te_as_id = float(np.nansum(w_id * te_bin_acc))    # official test images, with the distance profile of the ID images
    a_id_as_te = float(np.nansum(w_te * id_bin_acc))    # ID images, with the distance profile of the official test images
    sum_rows.append({"dataset": ds, "model": model, "acc_id": 100 * a_id, "acc_test": 100 * a_te, "gap": 100 * (a_id - a_te),
                     "acc_test_with_id_distances": 100 * a_te_as_id, "acc_id_with_test_distances": 100 * a_id_as_te,
                     "gap_explained_by_distance": 100 * (a_id - a_id_as_te), "gap_at_equal_distance": 100 * (a_id_as_te - a_te),
                     "share_test_beyond_p95": float((bins["test"] == 10).mean()), "acc_test_beyond_p95": 100 * float(correct[(model, "test")][bins["test"] == 10].mean()),
                     "acc_test_within_p95": 100 * float(correct[(model, "test")][bins["test"] < 10].mean())})
sm = merge_write(sum_rows, "shift_distance_summary.csv")
print(sm[sm.dataset == ds].round(2).to_string(), flush=True)

# ---------------------------------------------------------------- 4. accuracy of the reference models by domain score
n_te_c = len(d["yte"]) // nc
p_all = ID.per_class_sample(d["ytr"], n_te_c, 130_000)        # as many training images per class as the official test split has
x = np.vstack([d["xte"], d["xtr"][p_all]]).astype(np.float32)
lab = np.r_[np.ones(len(d["xte"]), int), np.zeros(len(p_all), int)]
cls = np.r_[d["yte"], d["ytr"][p_all]]
upd = int(np.ceil(12 * 0.8 * len(x) / 128))                    # twelve passes over the training folds
sc_all, sc_id = cnn_scores(x, lab, 2 * cls + lab, 1, updates=upd, extra=d["xid"].astype(np.float32))
sc_te, sc_p = sc_all[:len(d["xte"])], sc_all[len(d["xte"]):]
a_, lo_, hi_, wm_, wmin_, wmax_ = boot_auc(sc_all, lab, cls, reps=1000, seed=1)
dom_rows.append({"dataset": ds, "task": "official test split (whole) vs training set", "classifier": "CNN", "n_per_source": len(d["xte"]), "auc": a_,
                 "ci95_lo": lo_, "ci95_hi": hi_, "auc_within_class_mean": wm_, "auc_within_class_min": wmin_, "auc_within_class_max": wmax_})
lab_c = np.r_[np.ones(len(sc_id), int), np.zeros(len(sc_p), int)]  # control: ID images against the out-of-fold scores of the training images
a_, lo_, hi_, wm_, wmin_, wmax_ = boot_auc(np.r_[sc_id, sc_p], lab_c, np.r_[d["yid"], d["ytr"][p_all]], reps=1000, seed=2)
dom_rows.append({"dataset": ds, "task": "in-distribution test set vs training set (scores of the same classifier)", "classifier": "CNN", "n_per_source": len(sc_id),
                 "auc": a_, "ci95_lo": lo_, "ci95_hi": hi_, "auc_within_class_mean": wm_, "auc_within_class_min": wmin_, "auc_within_class_max": wmax_})
merge_write(dom_rows, "shift_domain.csv")
s_edges = np.array([np.percentile(sc_id, q) for q in range(10, 100, 10)])
s95 = float(np.percentile(sc_id, 95))


def sbin(sc):
    return np.where(sc > s95, 10, np.searchsorted(s_edges, sc, side="right"))


sbins = {"id": sbin(sc_id), "test": sbin(sc_te)}
sa_rows, ss_rows = [], []
for model in MODELS:
    for es in ("id", "test"):
        for b in range(11):
            m = sbins[es] == b
            sa_rows.append({"dataset": ds, "model": model, "source": es, "bin": b, "n": int(m.sum()), "share": float(m.mean()),
                            "accuracy": float(correct[(model, es)][m].mean()) if m.any() else np.nan})
    a_id, a_te = correct[(model, "id")].mean(), correct[(model, "test")].mean()
    w_te = np.bincount(sbins["test"], minlength=11) / len(sbins["test"])
    id_bin = np.array([correct[(model, "id")][sbins["id"] == b].mean() if (sbins["id"] == b).any() else np.nan for b in range(11)])
    a_id_as_te = float(np.nansum(w_te * id_bin))             # ID images, with the score profile of the official test images
    low = sbins["test"] <= 4                                 # official test images below the median score of the ID images
    ss_rows.append({"dataset": ds, "model": model, "acc_id": 100 * a_id, "acc_test": 100 * a_te, "gap": 100 * (a_id - a_te),
                    "acc_id_with_test_scores": 100 * a_id_as_te, "gap_explained_by_score": 100 * (a_id - a_id_as_te),
                    "gap_at_equal_score": 100 * (a_id_as_te - a_te), "share_test_beyond_p95": float((sbins["test"] == 10).mean()),
                    "acc_test_beyond_p95": 100 * float(correct[(model, "test")][sbins["test"] == 10].mean()),
                    "acc_test_within_p95": 100 * float(correct[(model, "test")][sbins["test"] < 10].mean()),
                    "share_test_below_id_median": float(low.mean()), "acc_test_below_id_median": 100 * float(correct[(model, "test")][low].mean()),
                    "acc_id_below_id_median": 100 * float(correct[(model, "id")][sbins["id"] <= 4].mean())})
merge_write(sa_rows, "shift_score_accuracy.csv")
ssm = merge_write(ss_rows, "shift_score_summary.csv")
print(ssm[ssm.dataset == ds].round(2).to_string(), flush=True)
print(ds, "domain score: AUC", [round(r_["auc"], 4) for r_ in dom_rows[-2:]], "share of official test images beyond the ID p95:", round(float((sbins["test"] == 10).mean()), 3),
      round(time.time() - t0), "s", flush=True)

# ---------------------------------------------------------------- 5. examples for a figure
ex = {}
nn_all = {}
for c in range(nc):
    m = np.flatnonzero(d["yte"] == c)
    order = m[np.argsort(sc_te[m])]
    ex[f"lowscore_{c}"], ex[f"highscore_{c}"] = d["xte"][order[:8]], d["xte"][order[-8:][::-1]]
ex["sc_te"], ex["sc_id"], ex["sc_p"] = sc_te, sc_id, sc_p
for c in range(nc):
    m = np.flatnonzero(d["yte"] == c)
    ref = np.flatnonzero(d["ytr"] == c)
    order = m[np.argsort(d_te[m])]
    near, far = order[:6], order[-6:][::-1]
    k = NearestNeighbors(n_neighbors=1, algorithm="brute").fit(d["xtr"][ref])
    ex[f"near_{c}"], ex[f"far_{c}"] = d["xte"][near], d["xte"][far]
    ex[f"far_nn_{c}"] = d["xtr"][ref[k.kneighbors(d["xte"][far])[1][:, 0]]]
    ex[f"near_nn_{c}"] = d["xtr"][ref[k.kneighbors(d["xte"][near])[1][:, 0]]]
    ex[f"far_dist_{c}"], ex[f"near_dist_{c}"] = d_te[far], d_te[near]
np.savez_compressed(os.path.join(B_CACHE, f"shift_examples_{ds}.npz"), d_id=d_id, d_te=d_te, thr=thr, far_te=far_te, **ex)
print(ds, "SHIFT DONE", round(time.time() - t0), "s", flush=True)
