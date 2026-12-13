"""Tuning, learning curves (E1), test-only stress tests (E2), the k ablation (E4a) and the re-tuned control
of Paper B, one dataset per process.

    DATASET=kmnist python code/run_images.py

Outputs: results/tuning_<dataset>.csv, results/selected_<dataset>.json, results/runs_<dataset>.csv (one row per
fitted model with its cost and training log) and the predicted labels of every evaluation image in
$CS_WORKDIR/.cache/paperB/preds (accuracies are computed from them by code/img_analysis.py). Finished
(seed, fraction) cells are skipped, so the script can be stopped and started again. E3 and the MLP depth
ablation are run by code/run_images_e3.py. Every library uses one thread.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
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
os.makedirs(B_RES, exist_ok=True)
ds = os.environ["DATASET"]
RUNS = os.path.join(B_RES, f"runs_{ds}.csv")
TUNE = os.path.join(B_RES, f"tuning_{ds}.csv")
SEL = os.path.join(B_RES, f"selected_{ds}.json")
RETUNE = os.path.join(B_RES, f"retune_{ds}.csv")
sklearn.set_config(working_memory=int(os.environ.get("B_SK_WORKMEM", "512")))  # chunks of the exact neighbour search
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
print(ds, {k: v.shape for k, v in d.items() if k != "classes"}, flush=True)

# ---------------- tuning (seed 0, full training set)
if not os.path.exists(SEL):
    best = IX.select(IX.tune(d, ds, TUNE))
    json.dump({k: (dict(v, hidden=list(v["hidden"])) if "hidden" in v else v) for k, v in best.items()}, open(SEL, "w"), indent=1)
best = {k: (dict(v, hidden=tuple(v["hidden"])) if "hidden" in v else v) for k, v in json.load(open(SEL)).items()}
print(ds, "selected", best, round(time.time() - t0), "s", flush=True)

# ---------------- E1 learning curve; at the full training set also E2 (test-only stress) and the k ablation
for seed in IX.SEEDS:
    for frac in IX.FRACTIONS:
        out = IX.pred_path(B_CACHE, ds, "curve", seed, f"f{frac:g}")
        if os.path.exists(out):
            continue
        idx = ID.train_subset(d["ytr"], frac, seed)
        vix = ID.val_subset(d["yva"], frac, seed)
        xtr, ytr, xva, yva = d["xtr"][idx], d["ytr"][idx], d["xva"][vix], d["yva"][vix]
        ref = frac == 1.0
        evals = {"test": d["xte"], "id": d["xid"]}
        if ref:
            evals["val"] = d["xva"]
            evals.update({k: v[0] for k, v in IX.stress_sets(d, ds, seed).items()})
        rows, preds, rrows = [], {}, []
        for model in IX.MODELS:
            cfg = best.get(model, {})
            pred, secs, info = IM.fit(model, cfg, seed, xtr, ytr, xva, yva, nc)
            rows.append(IX.run_row(ds, "curve", frac, seed, model, cfg, secs, info, len(idx), len(vix)))
            if model == "kNN":  # one neighbour search per evaluation set serves every k
                voter = info["voter"]
                nl_val = voter.neighbours(xva) if not ref else None
                for es, x in evals.items():
                    nl = voter.neighbours(x)
                    for kcfg in IM.GRIDS["kNN"]:
                        key = "kNN" if kcfg == cfg else f"kNN@k={kcfg['k']}"
                        preds[f"{key}__{es}"] = voter.vote(nl, kcfg["k"])
                if not ref:  # control: k re-tuned on the validation images of the run
                    va = {kcfg["k"]: IX.acc(yva, voter.vote(nl_val, kcfg["k"])) for kcfg in IM.GRIDS["kNN"]}
                    kbest = max(va, key=lambda k: (va[k], -k))
                    for es in evals:
                        preds[f"kNN@retuned__{es}"] = preds[f"kNN__{es}" if kbest == cfg["k"] else f"kNN@k={kbest}__{es}"]
                    rrows += [{"dataset": ds, "fraction": frac, "seed": seed, "model": "kNN", "config": json.dumps({"k": k}),
                               "val_acc": a, "selected": int(k == kbest), "n_val": len(vix)} for k, a in va.items()]
                continue
            for es, x in evals.items():
                preds[f"{model}__{es}"] = pred(x)
            if model == "LR" and not ref:  # control: C re-tuned on the validation images of the run
                cand = {}
                for c2 in sorted({g["C"] for g in IM.GRIDS["LR"]} | {cfg["C"]}):
                    if c2 == cfg["C"]:
                        cand[c2] = (IX.acc(yva, pred(xva)), pred)
                    else:
                        p2, _, _ = IM.fit("LR", {"C": c2}, seed, xtr, ytr, xva, yva, nc)
                        cand[c2] = (IX.acc(yva, p2(xva)), p2)
                cbest = max(cand, key=lambda c: (cand[c][0], -c))
                for es, x in evals.items():
                    preds[f"LR@retuned__{es}"] = cand[cbest][1](x)
                rrows += [{"dataset": ds, "fraction": frac, "seed": seed, "model": "LR", "config": json.dumps({"C": c}),
                           "val_acc": a, "selected": int(c == cbest), "n_val": len(vix)} for c, (a, _) in cand.items()]
        IX.save_preds(preds, out)
        IX.append(rows, RUNS)
        IX.append(rrows, RETUNE, cols=["dataset", "fraction", "seed", "model", "config", "val_acc", "selected", "n_val"])
        print(ds, "seed", seed, "frac", frac, "done", round(time.time() - t0), "s",
              {m: round(IX.acc(d["yte"], preds[f"{m}__test"]), 4) for m in IX.MODELS}, flush=True)
print(ds, "ALL DONE", round(time.time() - t0), "s", flush=True)
