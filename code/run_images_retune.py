"""Control of Paper B: the MLP architecture re-tuned at every training fraction, one dataset per process.

    DATASET=kmnist python code/run_images_retune.py       (after code/run_images.py)

The study selects the configuration of every model once, on the full training set, and reuses it at every
training fraction. code/run_images.py re-tunes C of LR and k of kNN on the validation images of each run as a
control; this script does the same for the MLP: for every seed and every fraction below 100 %, the six
architectures of the grid are trained on the training subset of the run (the one of code/run_images.py) with
early stopping on its validation images, and the architecture with the highest validation accuracy is kept
(ties: the first of the grid, which is the smaller one). Its predictions on both test sets are saved as
MLP@retuned in $CS_WORKDIR/.cache/paperB/preds/<dataset>__retune__s<seed>__f<fraction>.npz, and one row per
architecture goes to results/retune_<dataset>.csv. Finished (seed, fraction) cells are skipped.
"""
import json
import os
import sys
import time

import numpy as np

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
RETUNE = os.path.join(B_RES, f"retune_{ds}.csv")
best = json.load(open(os.path.join(B_RES, f"selected_{ds}.json")))
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
for seed in IX.SEEDS:
    for frac in [f for f in IX.FRACTIONS if f < 1.0]:
        out = IX.pred_path(B_CACHE, ds, "retune", seed, f"f{frac:g}")
        if os.path.exists(out):
            continue
        idx = ID.train_subset(d["ytr"], frac, seed)
        vix = ID.val_subset(d["yva"], frac, seed)
        xtr, ytr, xva, yva = d["xtr"][idx], d["ytr"][idx], d["xva"][vix], d["yva"][vix]
        cand = []
        for cfg in IM.GRIDS["MLP"]:
            pred, secs, info = IM.fit("MLP", {"hidden": tuple(cfg["hidden"])}, seed, xtr, ytr, xva, yva, nc)
            cand.append((info["val_acc"], cfg, pred(d["xte"]), pred(d["xid"]), secs))
        ibest = int(np.argmax([c[0] for c in cand]))  # ties: the first of the grid
        preds = {"MLP@retuned__test": cand[ibest][2], "MLP@retuned__id": cand[ibest][3]}
        main = np.load(IX.pred_path(B_CACHE, ds, "curve", seed, f"f{frac:g}"))
        isel = [list(c[1]["hidden"]) for c in cand].index(list(best["MLP"]["hidden"]))
        agree = float(np.mean(cand[isel][2] == main["MLP__test"]))  # the selected architecture reproduces the main run
        IX.save_preds(preds, out)
        IX.append([{"dataset": ds, "fraction": frac, "seed": seed, "model": "MLP", "config": json.dumps({"hidden": list(c[1]["hidden"])}),
                    "val_acc": c[0], "selected": int(i == ibest), "n_val": len(vix)} for i, c in enumerate(cand)],
                  RETUNE, cols=["dataset", "fraction", "seed", "model", "config", "val_acc", "selected", "n_val"])
        print(ds, "seed", seed, "frac", frac, "selected", cand[ibest][1], "val", round(cand[ibest][0], 4),
              "test", round(IX.acc(d["yte"], cand[ibest][2]), 4), "fixed", round(IX.acc(d["yte"], cand[isel][2]), 4),
              "agreement of the fixed architecture with the main run", round(agree, 4), round(time.time() - t0), "s", flush=True)
print(ds, "RETUNE DONE", round(time.time() - t0), "s", flush=True)
