"""Metrics of every run of Paper B, computed from the saved predictions.

    python code/img_analysis.py

Reads the labels predicted for every evaluation image (written by code/run_images.py and
code/run_images_e3.py to $CS_WORKDIR/.cache/paperB/preds, or predictions/preds in the package)
and the true labels (labels.npz, written on first use from the datasets and shipped with the
predictions, so that every number can be recomputed without the images), and writes
  results/metrics.csv   one row per dataset, experiment, training fraction, seed, model, tag
                        and evaluation set: number of images, accuracy and macro-F1
  results/summary.csv   mean, standard deviation and number of seeds of both metrics
Model names: NC, LR, kNN, MLP, CNN with the selected configuration; "kNN@k=<k>" for another
k from the same neighbour search; "LR@retuned" and "kNN@retuned" for the control that re-tunes
C and k on the validation images of each run.
"MLP@retuned" is the same control for the MLP architecture (code/run_images_retune.py). In the
cross-split experiment (E5) "<model>@P" was trained on images of the official training split and
"<model>@T" on images of the official test split.
Evaluation sets: test (official test split), id (in-distribution test set, held out from the
official training split), val (validation set, reference runs only), stress_<set>_clean and
stress_<set>_<corruption>_<level> (the fixed stress subsets of test and id), and splitT<j> (fold j
of the official test split in E5).
Experiments: curve (E1; at the full training set also E2 and the k ablation), traintest (E3:
models retrained on corrupted images; tag = corruption and level), depth (MLP depth; tag d<n>),
retune (the re-tuned MLP), split (E5; seed = fold), strong (the residual network of code/run_strong.py,
model name ResNet, evaluated on the same sets as the reference runs).
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

B_RES = os.path.join(ROOT, "results")
_local = os.path.join(ROOT, "predictions")
B_CACHE = _local if os.path.isdir(os.path.join(_local, "preds")) else os.path.join(os.environ.get("CS_WORKDIR", ""), ".cache", "paperB")
PREDS = os.path.join(B_CACHE, "preds")
DATASETS = ["kmnist", "emnist"]
STRESS_PER_CLASS = {"kmnist": 200, "emnist": 43}
KEYS = ["dataset", "experiment", "fraction", "seed", "model", "tag", "evalset"]


def load_labels():
    """True labels of every evaluation set and the indices of the stress subsets (labels.npz)."""
    f = os.path.join(B_CACHE, "labels.npz")
    if os.path.exists(f):
        z = np.load(f)
        if any(k.endswith("__splitfold") for k in z.files) or not os.environ.get("CS_WORKDIR"):
            return {k: z[k] for k in z.files}
    import img_data as ID
    out = {}
    data = os.path.join(os.environ["CS_WORKDIR"], ".cache", "data")
    for ds in DATASETS:
        try:
            d = ID.load(ds, data)
        except (FileNotFoundError, OSError):
            continue
        nc = len(d["classes"])
        out[f"{ds}__classes"] = np.array(d["classes"])
        for es, key in (("test", "yte"), ("id", "yid"), ("val", "yva"), ("train", "ytr")):
            out[f"{ds}__y__{es}"] = d[key].astype(np.int16)
        for es, key in (("test", "yte"), ("id", "yid")):
            out[f"{ds}__stress__{es}"] = ID.stratified_subset(d[key], STRESS_PER_CLASS[ds] * nc, seed=0)
        out[f"{ds}__splitfold"] = ID.test_folds(d["yte"])  # fold of every image of the official test split (E5)
    np.savez_compressed(f, **out)
    return out


LAB = load_labels()


def labels_for(ds, es):
    m = re.match(r"stress_(test|id)_", es)
    if m:
        return LAB[f"{ds}__y__{m.group(1)}"][LAB[f"{ds}__stress__{m.group(1)}"]]
    m = re.match(r"splitT(\d+)$", es)
    if m:
        return LAB[f"{ds}__y__test"][LAB[f"{ds}__splitfold"] == int(m.group(1))]
    return LAB[f"{ds}__y__{es}"]


def parse(path):
    """dataset, experiment, seed and tag of a prediction file; the training fraction for the learning curves."""
    ds, exp, seed, tag = os.path.basename(path)[:-4].split("__")
    return {"dataset": ds, "experiment": exp, "seed": int(seed[1:]), "tag": tag,
            "fraction": float(tag[1:]) if exp in ("curve", "retune") else 1.0}


def pred_files():
    return sorted(os.path.join(PREDS, f) for f in os.listdir(PREDS) if f.endswith(".npz"))


def macro_f1(y, p, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def compute():
    rows = []
    for path in pred_files():
        info = parse(path)
        ds = info["dataset"]
        if f"{ds}__y__test" not in LAB:
            continue
        nc = len(LAB[f"{ds}__classes"])
        z = np.load(path)
        for key in z.files:
            model, es = key.split("__", 1)
            y = labels_for(ds, es).astype(np.int64)
            p = z[key].astype(np.int64)
            assert len(p) == len(y), (path, key, len(p), len(y))
            rows.append(dict(info, model=model, evalset=es, n=len(y), accuracy=float((p == y).mean()), macro_f1=macro_f1(y, p, nc)))
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(B_RES, "metrics.csv"), index=False)
    ms = met.assign(evalset=met.evalset.str.replace(r"^splitT\d+$", "splitT", regex=True))  # the folds of E5 are pooled
    g = ms.groupby([k for k in KEYS if k != "seed"])[["accuracy", "macro_f1"]].agg(["mean", "std", "count"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g.to_csv(os.path.join(B_RES, "summary.csv"), index=False)
    return met, g


def load_summary():
    return pd.read_csv(os.path.join(B_RES, "summary.csv"), dtype={"tag": str})


if __name__ == "__main__":
    met, summ = compute()
    print("prediction files:", len(pred_files()), "| metric rows:", len(met), "| summary rows:", len(summ))
    ref = summ[(summ.experiment == "curve") & (summ.fraction == 1.0) & summ.evalset.isin(["test", "id"]) & ~summ.model.str.contains("@")]
    print((100 * ref.pivot_table(index=["dataset", "model"], columns="evalset", values="accuracy_mean")).round(2).to_string())
