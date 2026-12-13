"""E3 (train-and-test corruption) and the MLP depth ablation of Paper B, one dataset per process.

    DATASET=kmnist python code/run_images_e3.py        (after code/run_images.py)

E3. Every model is retrained, with its selected configuration, on corrupted training and validation images and
tested on the corrupted stress images of both test sets, for one severity of three corruptions: Gaussian noise
(sigma = 0.5), patch occlusion (16 x 16 pixels) and random pixel masking (a fraction m = 0.5 of the pixels set
to 0, independent masks per image). Three seeds for every model. The corruption generators are those of the
test-only stress tests, so the corrupted stress images of a seed are the ones used in the test-only setting.
E4b. MLP depth: one, two and three hidden layers at the selected width, three seeds, on the clean test sets and
on every stress set.
Rows go to results/runs_<dataset>.csv (experiments stress_traintest and mlp_depth) and the predicted labels to
$CS_WORKDIR/.cache/paperB/preds. Finished runs are skipped.
"""
import json
import os
import sys
import time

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
# ---------------------------------------------------------------- E3: train-and-test corruption
for seed in IX.SEEDS:
    sets = IX.stress_sets(d, ds, seed)
    for kind, lev in ID.TRAINTEST:
        out = IX.pred_path(B_CACHE, ds, "traintest", seed, f"{kind}_{lev:g}")
        if os.path.exists(out):
            continue
        xtr_c = ID.corrupt(d["xtr"], kind, lev, seed, split=0)
        xva_c = ID.corrupt(d["xva"], kind, lev, seed, split=1)
        rows, preds = [], {}
        for model in IX.MODELS:
            cfg = best.get(model, {})
            pred, secs, info = IM.fit(model, cfg, seed, xtr_c, d["ytr"], xva_c, d["yva"], nc)
            rows.append(IX.run_row(ds, "stress_traintest", 1.0, seed, model, cfg, secs, info, len(xtr_c), len(xva_c), kind, lev))
            for name in ("test", "id"):
                es = f"stress_{name}_{kind}_{lev:g}"
                preds[f"{model}__{es}"] = pred(sets[es][0])
                preds[f"{model}__stress_{name}_clean"] = pred(sets[f"stress_{name}_clean"][0])  # the retrained model on clean images
            print(ds, "train+test", kind, lev, "seed", seed, model, "done", round(time.time() - t0), "s", flush=True)
        IX.save_preds(preds, out)
        IX.append(rows, RUNS)
        del xtr_c, xva_c
print(ds, "E3 DONE", round(time.time() - t0), "s", flush=True)
# ---------------------------------------------------------------- E4b: MLP depth at the selected width
width = best["MLP"]["hidden"][0]
for seed in IX.SEEDS:
    sets = None
    for depth in (1, 2, 3):
        hidden = tuple([width] * depth)
        out = IX.pred_path(B_CACHE, ds, "depth", seed, f"d{depth}")
        if hidden == tuple(best["MLP"]["hidden"]) or os.path.exists(out):
            continue  # the selected depth is in the learning-curve runs
        sets = sets or IX.stress_sets(d, ds, seed)
        cfg = {"hidden": hidden}
        pred, secs, info = IM.fit("MLP", cfg, seed, d["xtr"], d["ytr"], d["xva"], d["yva"], nc)
        preds = {"MLP__test": pred(d["xte"]), "MLP__id": pred(d["xid"]), "MLP__val": pred(d["xva"])}
        preds.update({f"MLP__{es}": pred(x) for es, (x, _) in sets.items()})
        IX.save_preds(preds, out)
        IX.append([IX.run_row(ds, "mlp_depth", 1.0, seed, "MLP", cfg, secs, info, len(d["xtr"]), len(d["xva"]))], RUNS)
        print(ds, "depth", depth, "seed", seed, "done", round(time.time() - t0), "s", flush=True)
print(ds, "ALL DONE", round(time.time() - t0), "s", flush=True)
