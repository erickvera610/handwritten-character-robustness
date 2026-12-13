"""E5 (cross-split experiment) of Paper B, one dataset per process.

    DATASET=kmnist python code/run_images_split.py        (after code/run_images.py)

Question: are the official test split and the official training split exchangeable? Every model is trained
twice with its selected configuration and the same number of images per class: once on images of the official
training split (source P) and once on images of the official test split (source T). Both models are evaluated
on held-out images of both sources.
  * The official test split is cut into five stratified folds (img_data.test_folds). For fold j, the images of
    the fold are the evaluation images of source T; of the other four folds, a fixed number per class is the
    validation set and the rest is the training set (KMNIST: 50 and 750 per class; EMNIST-Balanced: 20 and 300).
  * Source P for fold j: the same numbers per class drawn from the training set and from the validation set of
    the study (seed j). Its evaluation images are the in-distribution test set, which no model sees in training.
  * Over the five folds every image of the official test split is predicted once by a model trained on source T
    that has not seen it, and once by the model trained on source P of the same fold.
Rows go to results/runs_<dataset>.csv (experiments split_trainP and split_trainT, seed = fold) and the
predicted labels to $CS_WORKDIR/.cache/paperB/preds/<dataset>__split__s<fold>__cv.npz with the names
<model>@P__splitT<fold>, <model>@T__splitT<fold>, <model>@P__id and <model>@T__id. Finished folds are skipped.
"""
import json
import os
import sys
import time

import numpy as np
import sklearn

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
sklearn.set_config(working_memory=int(os.environ.get("B_SK_WORKMEM", "512")))
ds = os.environ["DATASET"]
RUNS = os.path.join(B_RES, f"runs_{ds}.csv")
best = {k: (dict(v, hidden=tuple(v["hidden"])) if "hidden" in v else v)
        for k, v in json.load(open(os.path.join(B_RES, f"selected_{ds}.json"))).items()}
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
n_tr, n_va = ID.SPLIT_PER_CLASS[ds]["train"], ID.SPLIT_PER_CLASS[ds]["val"]
fold = ID.test_folds(d["yte"])
for j in range(ID.SPLIT_FOLDS):
    out = IX.pred_path(B_CACHE, ds, "split", j, "cv")
    if os.path.exists(out):
        continue
    ev = np.flatnonzero(fold == j)
    rest = np.flatnonzero(fold != j)
    va_t = ID.per_class_sample(d["yte"], n_va, 70_000 + j, among=rest)
    tr_t = np.setdiff1d(rest, va_t)
    tr_p = ID.per_class_sample(d["ytr"], n_tr, 80_000 + j)
    va_p = ID.per_class_sample(d["yva"], n_va, 90_000 + j)
    assert len(tr_t) == len(tr_p) == n_tr * nc and len(va_t) == len(va_p) == n_va * nc, (len(tr_t), len(tr_p), len(va_t), len(va_p))
    assert not set(tr_t) & set(ev) and not set(va_t) & set(ev) and not set(tr_t) & set(va_t)
    sources = {"P": (d["xtr"][tr_p], d["ytr"][tr_p], d["xva"][va_p], d["yva"][va_p]),
               "T": (d["xte"][tr_t], d["yte"][tr_t], d["xte"][va_t], d["yte"][va_t])}
    rows, preds = [], {}
    for src, (xtr, ytr, xva, yva) in sources.items():
        for model in IX.MODELS:
            cfg = best.get(model, {})
            pred, secs, info = IM.fit(model, cfg, j, xtr, ytr, xva, yva, nc)
            rows.append(IX.run_row(ds, f"split_train{src}", len(xtr) / len(d["xtr"]), j, model, cfg, secs, info, len(xtr), len(xva)))
            preds[f"{model}@{src}__splitT{j}"] = pred(d["xte"][ev])
            preds[f"{model}@{src}__id"] = pred(d["xid"])
    IX.save_preds(preds, out)
    IX.append(rows, RUNS)
    print(ds, "fold", j, "done", round(time.time() - t0), "s",
          {f"{m}@{s}": (round(IX.acc(d["yte"][ev], preds[f"{m}@{s}__splitT{j}"]), 3), round(IX.acc(d["yid"], preds[f"{m}@{s}__id"]), 3))
           for s in "PT" for m in IX.MODELS}, flush=True)
print(ds, "SPLIT DONE", round(time.time() - t0), "s", flush=True)
