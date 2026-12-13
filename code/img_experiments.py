"""Experiment design of Paper B (second version of the protocol).

Reference setting: the full training set, clean images.
One factor changes at a time from the reference:
  E1  training-set size: fractions 1, 5, 10, 25 and 100 % (stratified, a new subset per seed);
      a run on a fraction uses the same fraction of the validation images for early stopping
  E2  test-only corruption (deployment robustness) of models trained on clean data: Gaussian
      noise, salt-and-pepper noise, patch occlusion and random pixel masking, four severities
      each, on two fixed stratified stress subsets of about 2,000 images: one of the official
      test split and one of the in-distribution test set
  E3  train-and-test corruption (learnability): Gaussian noise (sigma = 0.5), patch occlusion
      (16 x 16) and pixel masking (m = 0.5); every model retrained on corrupted training and
      validation images, three seeds
  E4  ablations: k in kNN (all six values, free from the single neighbour search) and MLP depth
      (1, 2, 3 hidden layers at the selected width)
  control: LR and kNN re-tuned at every training fraction on the validation images of the run
Hyperparameters: six configurations each for LR, kNN and MLP, selected once on clean validation
images (seed 0, full training set) and reused everywhere; if the selected value of C or the
selected architecture lies at the upper edge of its grid, the grid is extended. The CNN has one
fixed architecture and serves as a reference. The labels predicted for every evaluation image
of every run are saved, so that every statistic can be recomputed and bootstrapped.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

import img_data as ID
import img_models as IM

FRACTIONS = [0.01, 0.05, 0.1, 0.25, 1.0]
SEEDS = [0, 1, 2]
MODELS = ["NC", "LR", "kNN", "MLP", "CNN"]
STRESS_PER_CLASS = {"kmnist": 200, "emnist": 43}
ROW_COLS = ["dataset", "experiment", "fraction", "seed", "model", "config", "corruption", "level", "n_train", "n_val",
            "fit_seconds", "fit_cpu", "n_iter", "epochs", "updates", "evals", "best_eval", "period", "hit_cap", "val_acc"]


def acc(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def run_row(ds, exp, frac, seed, model, cfg, secs, info, n_train, n_val, kind="none", level=0):
    r = {"dataset": ds, "experiment": exp, "fraction": frac, "seed": seed, "model": model,
         "config": json.dumps(cfg, default=list), "corruption": kind, "level": level, "n_train": n_train, "n_val": n_val,
         "fit_seconds": secs}
    r.update({k: v for k, v in (info or {}).items() if k != "voter"})
    return r


def append(rows, path, cols=None):
    """Append rows with a fixed list of columns, so that the file always parses."""
    if rows:
        pd.DataFrame(rows).reindex(columns=cols or ROW_COLS).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def pred_path(cache, ds, exp, seed, tag):
    return os.path.join(cache, "preds", f"{ds}__{exp}__s{seed}__{tag}.npz")


def save_preds(preds, path):
    """preds: dict '<model>[@k=..]__<evaluation set>' -> predicted labels (uint8)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.uint8) for k, v in preds.items()})


def stress_sets(d, ds, seed):
    """The clean and corrupted stress images of both test sets for one seed: name -> (images, labels).

    The subsets are fixed; the seed draws the corruption. Names: stress_<set>_clean and
    stress_<set>_<corruption>_<level>, with <set> = test (official test split) or id (in-distribution test set).
    """
    nc = len(d["classes"])
    out = {}
    for name, x, y, split in (("test", d["xte"], d["yte"], 2), ("id", d["xid"], d["yid"], 3)):
        idx = ID.stratified_subset(y, STRESS_PER_CLASS[ds] * nc, seed=0)
        xs, ys = x[idx], y[idx]
        out[f"stress_{name}_clean"] = (xs, ys)
        for kind, (_, levels) in ID.CORRUPTIONS.items():
            for lev in levels:
                out[f"stress_{name}_{kind}_{lev:g}"] = (ID.corrupt(xs, kind, lev, seed, split=split), ys)
    return out


def tune(d, name, out_csv):
    """Validation accuracy of every configuration (seed 0, full training set), one row per configuration.

    Configurations of this dataset that are already in the file are not run again. If the selected C of LR is the
    largest of the grid, larger values are added (factor of about 3, at most three) and take part in the selection.
    If the largest architecture of the MLP grid is selected, one larger architecture is scored as a check of how
    much accuracy the grid leaves unused; it is marked extended = 1 and is not selected (see select).
    """
    nc = len(d["classes"])
    done = {}
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done = {(r.model, r.config): r.val_acc for r in prev[prev.dataset == name].itertuples()}

    def save(model, cfg, a, secs, info=None, ext=0):
        done[(model, json.dumps(cfg, default=list))] = a
        pd.DataFrame([{"dataset": name, "model": model, "config": json.dumps(cfg, default=list), "val_acc": a, "seconds": secs,
                       "extended": ext, "info": json.dumps({k: v for k, v in (info or {}).items() if k != "voter"})}]
                     ).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        print(name, "tune", model, cfg, round(a, 4), round(secs, 1), flush=True)

    def run(model, cfg, ext=0):
        if (model, json.dumps(cfg, default=list)) in done:
            return done[(model, json.dumps(cfg, default=list))]
        pred, secs, info = IM.fit(model, cfg, 0, d["xtr"], d["ytr"], d["xva"], d["yva"], nc)
        a = acc(d["yva"], pred(d["xva"]))
        save(model, cfg, a, secs, info, ext)
        return a

    if any(("kNN", json.dumps(cfg)) not in done for cfg in IM.GRIDS["kNN"]):  # one neighbour search serves every k
        voter = IM.KNNVoter(d["xtr"], d["ytr"], nc)
        t0 = time.time()
        nlab = voter.neighbours(d["xva"])
        for cfg in IM.GRIDS["kNN"]:
            if ("kNN", json.dumps(cfg)) not in done:
                save("kNN", cfg, acc(d["yva"], voter.vote(nlab, cfg["k"])), time.time() - t0)
    lr = {cfg["C"]: run("LR", cfg) for cfg in IM.GRIDS["LR"]}
    for _ in range(3):
        cmax = max(lr)
        if max(lr, key=lambda c: (lr[c], -c)) != cmax:
            break
        new = float(f"{cmax * (10 / 3 if f'{cmax:.0e}'.startswith('3') else 3):.3g}")
        lr[new] = run("LR", {"C": new}, ext=1)
    mlp = {tuple(cfg["hidden"]): run("MLP", cfg) for cfg in IM.GRIDS["MLP"]}
    if max(mlp, key=lambda h: mlp[h]) == tuple(IM.GRIDS["MLP"][-1]["hidden"]):
        run("MLP", IM.MLP_EXTENSION, ext=1)
    df = pd.read_csv(out_csv)
    return df[df.dataset == name].reset_index(drop=True)


def select(tune_df):
    """The configuration with the highest validation accuracy of each model (ties: the first row). The larger MLP
    scored as a check (extended = 1) is not eligible: the MLP family of the study ends at two layers of 512 units."""
    best = {"NC": {}, "CNN": {}}
    if "extended" in tune_df.columns:
        tune_df = tune_df[~((tune_df.model == "MLP") & (tune_df.extended == 1))]
    for model, g in tune_df.groupby("model", sort=False):
        cfg = json.loads(g.iloc[int(np.argmax(g["val_acc"].values))]["config"])
        if "hidden" in cfg:
            cfg["hidden"] = tuple(cfg["hidden"])
        best[model] = cfg
    return best
