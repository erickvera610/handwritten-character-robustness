"""Why the models react as they do: analyses behind the results of Paper B (one dataset per process).

    DATASET=kmnist python code/img_mechanisms.py        (after code/run_images.py and code/run_images_e3.py)

1. Recall of every class on the in-distribution test set and on the official test split (reference models, full
   training set, mean over seeds, from the saved predictions).
2. Concentration of the predictions. For every model, corruption and severity: the share of the stress images
   that receive the most frequent predicted class, and the entropy of the distribution of predicted classes
   relative to its maximum (1 = all classes predicted equally often), test-only and after retraining on corrupted
   images (saved predictions, mean over seeds). A model that breaks down under a corruption sends most images to
   a few classes.
3. The neighbours of kNN under corruption (stress subset of the official test split, corruption of seed 0).
   For the clean queries and for every corruption and severity: accuracy with the selected k; the share of the
   clean query's three nearest training images that are still among the three nearest of the corrupted query;
   the Spearman correlation between the distances of the clean and of the corrupted query to a probe of 2,000
   training images (mean over 300 queries); the share of the three nearest neighbours that carry the true label;
   the mean intensity (ink) of the query and of its nearest neighbour; and the correlation, over classes, between
   the mean ink of a class and the share of the queries assigned to it. The same is computed with the training
   images corrupted as well (the settings of E3), where the reference neighbours are those of the clean query
   among the clean training images.
4. Occlusion and erased ink. For every patch size and seed, the share of the ink of each stress image that the
   patch erased; accuracy of every model (test-only, saved predictions) by that share.
Writes results/per_class.csv, results/pred_concentration.csv, results/knn_neighbours.csv and
results/occlusion_ink.csv. Rows of the other dataset are kept.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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
KMNIST_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
names = KMNIST_NAMES if ds == "kmnist" else d["classes"]
import json  # noqa: E402
best = json.load(open(os.path.join(B_RES, f"selected_{ds}.json")))


def merge_write(rows, name):
    path = os.path.join(B_RES, name)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old.dataset != ds], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def P(exp, seed, tag):
    return np.load(IX.pred_path(B_CACHE, ds, exp, seed, tag))


# ---------------------------------------------------------------- 1. recall per class on both test sets
rows = []
for model in MODELS:
    for c in range(nc):
        r = {}
        for es, y in (("id", d["yid"]), ("test", d["yte"])):
            m = y == c
            r[es] = float(np.mean([np.mean(P("curve", s, "f1")[f"{model}__{es}"][m] == c) for s in IX.SEEDS]))
        rows.append({"dataset": ds, "model": model, "class": names[c], "recall_id": 100 * r["id"], "recall_test": 100 * r["test"],
                     "gap": 100 * (r["id"] - r["test"])})
pc = merge_write(rows, "per_class.csv")
print(pc[pc.dataset == ds].pivot_table(index="class", columns="model", values="gap")[MODELS].round(1).to_string(), flush=True)

# ---------------------------------------------------------------- 2. concentration of the predictions
stress_idx = {es: ID.stratified_subset(y, IX.STRESS_PER_CLASS[ds] * nc, seed=0) for es, y in (("test", d["yte"]), ("id", d["yid"]))}
conds = [("clean", "0")] + [(k, f"{lev:g}") for k, (_, levs) in ID.CORRUPTIONS.items() for lev in levs]


def concentration(p):
    sh = np.bincount(p, minlength=nc) / len(p)
    nz = sh[sh > 0]
    return float(sh.max()), float(-(nz * np.log(nz)).sum() / np.log(nc))


rows = []
for model in MODELS:
    for kind, lev in conds:
        es = "stress_test_clean" if kind == "clean" else f"stress_test_{kind}_{lev}"
        v = [concentration(P("curve", s, "f1")[f"{model}__{es}"]) for s in IX.SEEDS]
        rows.append({"dataset": ds, "setting": "test-only", "model": model, "corruption": kind, "level": lev,
                     "top_share": float(np.mean([a for a, _ in v])), "entropy": float(np.mean([b for _, b in v]))})
    for kind, lev in ID.TRAINTEST:
        es, tag = f"stress_test_{kind}_{lev:g}", f"{kind}_{lev:g}"
        fs = [IX.pred_path(B_CACHE, ds, "traintest", s, tag) for s in IX.SEEDS]
        if all(os.path.exists(f) for f in fs):
            v = [concentration(np.load(f)[f"{model}__{es}"]) for f in fs]
            rows.append({"dataset": ds, "setting": "train-and-test", "model": model, "corruption": kind, "level": f"{lev:g}",
                         "top_share": float(np.mean([a for a, _ in v])), "entropy": float(np.mean([b for _, b in v]))})
cn = merge_write(rows, "pred_concentration.csv")
t = cn[(cn.dataset == ds) & (cn.setting == "test-only")]
print(t.pivot_table(index=["corruption", "level"], columns="model", values="top_share")[MODELS].round(2).to_string(), flush=True)

# ---------------------------------------------------------------- 3. the neighbours of kNN under corruption
from sklearn.neighbors import NearestNeighbors  # noqa: E402

k_sel = best["kNN"]["k"]
xs, ys = d["xte"][stress_idx["test"]], d["yte"][stress_idx["test"]]
ink_class = np.array([d["xtr"][d["ytr"] == c].mean() for c in range(nc)])
rng = np.random.default_rng(5)
probe_q = np.sort(rng.choice(len(xs), min(300, len(xs)), replace=False))
probe_t = np.sort(rng.choice(len(d["xtr"]), 2000, replace=False))


def dists(xq, xt):
    return np.sqrt(np.maximum((xq ** 2).sum(1)[:, None] + (xt ** 2).sum(1)[None, :] - 2 * xq @ xt.T, 0))


def vote(nlab, k):
    votes = np.zeros((len(nlab), nc), dtype=np.int32)
    np.add.at(votes, (np.repeat(np.arange(len(nlab)), k), nlab[:, :k].ravel()), 1)
    return votes.argmax(axis=1)


nn_clean = NearestNeighbors(n_neighbors=IM.K_MAX, algorithm="brute").fit(d["xtr"])
idx_clean = nn_clean.kneighbors(xs, return_distance=False)
d_clean_probe = dists(xs[probe_q], d["xtr"][probe_t])
rows = []


def neighbour_row(setting, kind, lev, index, xtr_used, xq):
    dist, idx = index.kneighbors(xq, n_neighbors=IM.K_MAX, return_distance=True)
    nlab = d["ytr"][idx]
    pred = vote(nlab, k_sel)
    share = np.bincount(pred, minlength=nc) / len(pred)
    rho = float(np.mean([spearmanr(d_clean_probe[i], row)[0] for i, row in enumerate(dists(xq[probe_q], xtr_used[probe_t]))]))
    keep3 = float(np.mean([len(set(idx_clean[i, :3]) & set(idx[i, :3])) / 3 for i in range(len(xq))]))
    rows.append({"dataset": ds, "setting": setting, "corruption": kind, "level": lev, "k": k_sel, "accuracy": 100 * float(np.mean(pred == ys)),
                 "nn3_kept": keep3, "rank_correlation": rho, "nn3_true_label": float(np.mean(nlab[:, :3] == ys[:, None])),
                 "nn_distance": float(dist[:, 0].mean()), "query_ink": float(xq.mean()), "nn_ink": float(xtr_used[idx[:, 0]].mean()),
                 "top_share": float(share.max()), "top_class": names[int(share.argmax())],
                 "ink_share_correlation": float(np.corrcoef(ink_class, share)[0, 1])})
    print(ds, setting, kind, lev, {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in rows[-1].items() if k_ not in ("dataset", "setting", "corruption", "level")},
          round(time.time() - t0), "s", flush=True)


neighbour_row("test-only", "clean", "0", nn_clean, d["xtr"], xs)
for kind, (_, levs) in ID.CORRUPTIONS.items():
    for lev in levs:
        neighbour_row("test-only", kind, f"{lev:g}", nn_clean, d["xtr"], ID.corrupt(xs, kind, lev, 0, split=2))
for kind, lev in ID.TRAINTEST:
    xtr_c = ID.corrupt(d["xtr"], kind, lev, 0, split=0)
    index = NearestNeighbors(n_neighbors=IM.K_MAX, algorithm="brute").fit(xtr_c)
    neighbour_row("train-and-test", kind, f"{lev:g}", index, xtr_c, ID.corrupt(xs, kind, lev, 0, split=2))
    neighbour_row("corrupted training set, clean queries", kind, f"{lev:g}", index, xtr_c, xs)
    del xtr_c, index
merge_write(rows, "knn_neighbours.csv")

# ---------------------------------------------------------------- 4. occlusion and erased ink
BINS = [-0.001, 0.05, 0.25, 0.5, 1.0]
LABELS = ["<5%", "5-25%", "25-50%", ">50%"]
rows = []
ink = xs.sum(axis=1)
for size in ID.CORRUPTIONS["patch"][1]:
    for seed in IX.SEEDS:
        erased = 1.0 - ID.corrupt(xs, "patch", size, seed, split=2).sum(axis=1) / np.maximum(ink, 1e-9)
        b = pd.cut(erased, BINS, labels=LABELS)
        z = P("curve", seed, "f1")
        for model in MODELS:
            ok = z[f"{model}__stress_test_patch_{size:g}"] == ys
            for lab in LABELS:
                m = np.asarray(b == lab)
                rows.append({"dataset": ds, "model": model, "size": size, "seed": seed, "bin": lab, "n": int(m.sum()), "correct": int(ok[m].sum()),
                             "erased_mean": float(erased.mean())})
oc = pd.DataFrame(rows)
oc = oc.groupby(["dataset", "model", "size", "bin"], observed=True, as_index=False).agg(n=("n", "sum"), correct=("correct", "sum"), erased_mean=("erased_mean", "mean"))
oc["accuracy"] = 100 * oc.correct / oc.n.where(oc.n > 0)
merge_write(oc.to_dict("records"), "occlusion_ink.csv")
pooled = oc.groupby(["model", "bin"], observed=True)[["n", "correct"]].sum()
pooled["accuracy"] = 100 * pooled.correct / pooled.n
print(pooled.accuracy.unstack("bin")[LABELS].reindex(MODELS).round(1).to_string(), flush=True)
print(oc.groupby("size").erased_mean.mean().round(3).to_string())
print(ds, "MECHANISMS DONE", round(time.time() - t0), "s", flush=True)
