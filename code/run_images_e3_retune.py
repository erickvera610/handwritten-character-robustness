"""Control of E3 (train-and-test corruption) of Paper B: every value of k and C, and re-tuning on corrupted
validation images, one dataset per process.

    DATASET=kmnist python code/run_images_e3_retune.py        (after code/run_images_e3.py)

E3 keeps the configuration selected on clean images. This script repeats, for the same seeds and the same corrupted
training, validation and stress images as code/run_images_e3.py (same corruption generators and seeds):
  * kNN: one neighbour search per evaluation set serves all six values of k of the grid (kNN@k=<k>), and the k with the
    highest accuracy on the corrupted validation images is kept (kNN@retuned; ties: the smaller k);
  * LR: the six values of C of the grid (LR@C=<C>), and the C with the highest corrupted validation accuracy (LR@retuned;
    ties: the smaller C);
  * MLP: the six architectures of the grid, trained on the corrupted training images with early stopping on the corrupted
    validation images; the one with the highest corrupted validation accuracy is kept (MLP@retuned; ties: the first of
    the grid). The CNN has one fixed architecture and NC no hyperparameter, so neither is re-tuned.
Predictions on the corrupted stress subsets of both test sets go to $CS_WORKDIR/.cache/paperB/preds/
<dataset>__ttretune__s<seed>__<corruption>_<level>.npz; one row per candidate goes to results/retune_traintest_<dataset>.csv.
Finished cells are skipped.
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
OUT = os.path.join(B_RES, f"retune_traintest_{ds}.csv")
COLS = ["dataset", "corruption", "level", "seed", "model", "config", "val_acc", "selected", "n_val"]
best = {k: (dict(v, hidden=tuple(v["hidden"])) if "hidden" in v else v)
        for k, v in json.load(open(os.path.join(B_RES, f"selected_{ds}.json"))).items()}
t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
for seed in IX.SEEDS:
    sets = IX.stress_sets(d, ds, seed)
    for kind, lev in ID.TRAINTEST:
        out = IX.pred_path(B_CACHE, ds, "ttretune", seed, f"{kind}_{lev:g}")
        if os.path.exists(out):
            continue
        xtr_c = ID.corrupt(d["xtr"], kind, lev, seed, split=0)
        xva_c = ID.corrupt(d["xva"], kind, lev, seed, split=1)
        evals = {f"stress_{n}_{kind}_{lev:g}": sets[f"stress_{n}_{kind}_{lev:g}"][0] for n in ("test", "id")}
        preds, rows = {}, []
        row = lambda model, cfg, acc, sel: {"dataset": ds, "corruption": kind, "level": lev, "seed": seed, "model": model,  # noqa: E731
                                            "config": json.dumps(cfg), "val_acc": acc, "selected": int(sel), "n_val": len(xva_c)}
        # kNN: one neighbour search per set
        _, _, info = IM.fit("kNN", best["kNN"], seed, xtr_c, d["ytr"], xva_c, d["yva"], nc)
        voter = info["voter"]
        nl_val = voter.neighbours(xva_c)
        va = {g["k"]: IX.acc(d["yva"], voter.vote(nl_val, g["k"])) for g in IM.GRIDS["kNN"]}
        kbest = max(va, key=lambda k: (va[k], -k))
        for es, x in evals.items():
            nl = voter.neighbours(x)
            for g in IM.GRIDS["kNN"]:
                preds[f"kNN@k={g['k']}__{es}"] = voter.vote(nl, g["k"])
            preds[f"kNN@retuned__{es}"] = preds[f"kNN@k={kbest}__{es}"]
        rows += [row("kNN", {"k": k}, a, k == kbest) for k, a in va.items()]
        # LR: every C
        cand = {}
        for g in IM.GRIDS["LR"]:
            pred, _, _ = IM.fit("LR", g, seed, xtr_c, d["ytr"], xva_c, d["yva"], nc)
            cand[g["C"]] = (IX.acc(d["yva"], pred(xva_c)), {es: pred(x) for es, x in evals.items()})
        cbest = max(cand, key=lambda c: (cand[c][0], -c))
        for c, (a, p) in cand.items():
            for es in evals:
                preds[f"LR@C={c:g}__{es}"] = p[es]
        for es in evals:
            preds[f"LR@retuned__{es}"] = cand[cbest][1][es]
        rows += [row("LR", {"C": c}, a, c == cbest) for c, (a, _) in cand.items()]
        print(ds, kind, lev, "seed", seed, "k", kbest, "C", cbest, round(time.time() - t0), "s", flush=True)
        # MLP: every architecture
        mc = []
        for g in IM.GRIDS["MLP"]:
            pred, _, info = IM.fit("MLP", {"hidden": tuple(g["hidden"])}, seed, xtr_c, d["ytr"], xva_c, d["yva"], nc)
            mc.append((info["val_acc"], g, {es: pred(x) for es, x in evals.items()}))
        ib = int(np.argmax([c[0] for c in mc]))
        for es in evals:
            preds[f"MLP@retuned__{es}"] = mc[ib][2][es]
        rows += [row("MLP", {"hidden": list(c[1]["hidden"])}, c[0], i == ib) for i, c in enumerate(mc)]
        IX.save_preds(preds, out)
        IX.append(rows, OUT, cols=COLS)
        print(ds, kind, lev, "seed", seed, "MLP", mc[ib][1], "done", round(time.time() - t0), "s", flush=True)
        del xtr_c, xva_c
print(ds, "E3 RETUNE DONE", round(time.time() - t0), "s", flush=True)
