"""Bootstrap intervals of Paper B, from the saved predictions.

    python code/img_bootstrap.py

Accuracy is resampled over evaluation images: the images of an evaluation set are drawn with
replacement 10,000 times (IMG_BOOT_R sets another number for a quick test), the same resampled
images are applied to every model and seed that was evaluated on the set, and the statistic of
a cell is the mean over its seeds. A contrast between cells of the same images is therefore
paired; a contrast between the official and the in-distribution test set uses the two
independent resamples. The intervals are 95 % percentile intervals; they describe the sampling
of the evaluation images with the fitted models held fixed.
  results/boot_cells.csv      estimate and interval of every cell
  results/boot_contrasts.csv  estimate, interval and two-sided bootstrap p-value of every contrast
  results/boot_ratios.csv     ratio of the error rates of two cells (official test split over in-distribution
                              test set), with its interval
  results/boot_info.json      number of replicates, generator seed and the smallest p-value that they can give
Cells: (dataset, experiment, fraction, model, tag, evaluation set); the corrupted stress sets of
one subset share its images. Generator seed 20261212, one stream per dataset and image set.
The re-tuned MLP (experiment retune) is filed with the learning curves; the residual network of
code/run_strong.py keeps its own experiment name (strong). In the cross-split
experiment (E5) every image of the official test split is predicted once by a model trained on
images of the official training split (<model>@P) and once by a model trained on the other four
folds of the official test split (<model>@T); the predictions of the five folds form one column
over the official test split, so that these cells are paired with every other cell of that split.
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
sys.path.insert(0, HERE)
import img_analysis as AN  # noqa: E402

B_RES = AN.B_RES
R = int(os.environ.get("IMG_BOOT_R", "10000"))
BOOT_SEED, CHUNK = 20261212, 500
MODELS = ["NC", "LR", "kNN", "MLP", "CNN"]
RETUNED = ("LR", "kNN", "MLP")  # models with a control that re-tunes them at every training fraction
FRACS = ["0.01", "0.05", "0.1", "0.25", "1"]
KS = [1, 3, 5, 7, 11, 21]
CORR = {"gaussian": ["0.1", "0.2", "0.3", "0.5"], "saltpepper": ["0.05", "0.1", "0.2", "0.3"],
        "patch": ["4", "8", "12", "16"], "pixelmask": ["0.1", "0.25", "0.5", "0.75"]}
TRAINTEST = [("gaussian", "0.5"), ("patch", "16"), ("pixelmask", "0.5")]
t00 = time.time()


def group_of(es):
    m = re.match(r"stress_(test|id)_", es)
    return f"stress_{m.group(1)}" if m else es


# ------------------------------------------------------------------ collect correctness, grouped by image set
groups, split_cols = {}, {}  # (dataset, image set) -> list of (cell, seed, correct)
for path in AN.pred_files():
    info = AN.parse(path)
    ds = info["dataset"]
    if f"{ds}__y__test" not in AN.LAB:
        continue
    z = np.load(path)
    frac = f"{info['fraction']:g}"
    exp = "curve" if info["experiment"] == "retune" else info["experiment"]
    for key in z.files:
        model, es = key.split("__", 1)
        if es == "val":
            continue
        y = AN.labels_for(ds, es)
        m_ = re.match(r"splitT(\d+)$", es)
        if m_:  # E5: the folds of the official test split are assembled into one column
            fold = AN.LAB[f"{ds}__splitfold"]
            full = split_cols.setdefault((ds, model), np.full(len(fold), np.nan, dtype=np.float32))
            full[fold == int(m_.group(1))] = (z[key] == y)
            continue
        cell = (ds, exp, frac, model, info["tag"], es)
        groups.setdefault((ds, group_of(es)), []).append((cell, info["seed"], (z[key] == y)))
for (ds, model), full in split_cols.items():
    if np.isnan(full).any():
        print("E5 incomplete for", ds, model, "- skipped", flush=True)
        continue
    groups.setdefault((ds, "test"), []).append(((ds, "split", "1", model, "cv", "test"), 0, full.astype(bool)))
print("collected", len(groups), "image sets,", sum(len(v) for v in groups.values()), "columns", round(time.time() - t00), "s", flush=True)

cells, reps = [], {}
for gi, (gk, items) in enumerate(sorted(groups.items())):
    t0 = time.time()
    # Every product below is of integer-valued matrices in float64 (resampling counts times numbers of correct seeds),
    # whose sums stay far below 2**53: they are exact whatever the order of summation or the number of BLAS threads,
    # so the bootstrap is reproducible bit for bit.
    C = np.stack([it[2] for it in items], axis=1).astype(np.float64)  # images x columns, 0 or 1
    n = C.shape[0]
    keys = sorted({it[0] for it in items})
    kidx = {k: i for i, k in enumerate(keys)}
    A = np.zeros((len(items), len(keys)), dtype=np.float64)
    for j, it in enumerate(items):
        A[j, kidx[it[0]]] = 1.0
    nseed = A.sum(axis=0)
    CA = C @ A  # images x cells: number of the cell's seeds that classify the image correctly (an integer)
    out = np.empty((R, len(keys)), dtype=np.float64)
    rng = np.random.default_rng([BOOT_SEED, gi])
    for s in range(0, R, CHUNK):
        Wt = rng.multinomial(n, np.full(n, 1.0 / n), size=min(CHUNK, R - s)).astype(np.float64)
        out[s:s + len(Wt)] = Wt @ CA  # integers
    out /= n * nseed[None, :]
    est = CA.sum(axis=0) / (n * nseed)
    for k, i in kidx.items():
        reps[k] = (float(est[i]), out[:, i].copy(), int(nseed[i]))
        lo, hi = np.percentile(out[:, i], [2.5, 97.5])
        cells.append(dict(zip(["dataset", "experiment", "fraction", "model", "tag", "evalset"], k), estimate=100 * est[i], lo=100 * lo, hi=100 * hi,
                          seeds=int(nseed[i]), n_images=n))
    print("bootstrapped", gk, "columns", len(items), "cells", len(keys), round(time.time() - t0), "s", flush=True)
pd.DataFrame(cells).to_csv(os.path.join(B_RES, "boot_cells.csv"), index=False)

# ------------------------------------------------------------------ contrasts
rows = []


def cv(ds, model, es, frac="1"):
    """A cell of the learning curves (E1; at the full training set also E2 and the k ablation)."""
    return (ds, "curve", frac, model, f"f{frac}", es)


def contrast(plus, minus, name, family):
    cs = list(plus) + list(minus)
    if any(c not in reps for c in cs):
        return
    est = sum(reps[c][0] for c in plus) - sum(reps[c][0] for c in minus)
    d = sum(reps[c][1].astype(np.float64) for c in plus) - sum(reps[c][1].astype(np.float64) for c in minus)
    lo, hi = np.percentile(d, [2.5, 97.5])
    side = min((d <= 0).sum(), (d >= 0).sum())
    rows.append({"family": family, "name": name, "diff": 100 * est, "lo": 100 * lo, "hi": 100 * hi,
                 "p_boot": min(1.0, 2 * (side + 1) / (len(d) + 1)),
                 "plus": " + ".join("|".join(c) for c in plus), "minus": " + ".join("|".join(c) for c in minus)})


ratio_rows = []


def error_ratio(num, den, name, family):
    """Ratio of the error rates of two cells (num over den), with a percentile interval."""
    if num not in reps or den not in reps:
        return
    e_num, e_den = 1.0 - reps[num][0], 1.0 - reps[den][0]
    b_num, b_den = 1.0 - reps[num][1].astype(np.float64), 1.0 - reps[den][1].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(b_den > 0, b_num / b_den, np.inf)
    lo, hi = np.percentile(b, [2.5, 97.5])
    ratio_rows.append({"family": family, "name": name, "error_num": 100 * e_num, "error_den": 100 * e_den, "ratio": e_num / e_den if e_den > 0 else np.inf,
                       "lo": lo, "hi": hi, "num": "|".join(num), "den": "|".join(den)})


for ds in AN.DATASETS:
    for frac in FRACS:
        for es in ("test", "id"):
            for i, a in enumerate(MODELS):  # models against each other
                for b_ in MODELS[i + 1:]:
                    contrast([cv(ds, a, es, frac)], [cv(ds, b_, es, frac)], f"{a}-{b_}@{ds}@{es}@f{frac}", "models")
            for a in RETUNED:  # the re-tuned control
                contrast([cv(ds, f"{a}@retuned", es, frac)], [cv(ds, a, es, frac)], f"retuned-fixed@{a}@{ds}@{es}@f{frac}", "retuned")
            for i, a in enumerate(MODELS):  # models against each other with LR, kNN and the MLP re-tuned
                for b_ in MODELS[i + 1:]:
                    if a in RETUNED or b_ in RETUNED:
                        pa = cv(ds, f"{a}@retuned" if a in RETUNED else a, es, frac)
                        pb = cv(ds, f"{b_}@retuned" if b_ in RETUNED else b_, es, frac)
                        contrast([pa], [pb], f"{a}-{b_}@retuned@{ds}@{es}@f{frac}", "models-retuned")
            for k in KS:  # the k ablation: every k against the selected one, and against k = 1
                contrast([cv(ds, f"kNN@k={k}", es, frac)], [cv(ds, "kNN", es, frac)], f"k{k}-selected@{ds}@{es}@f{frac}", "knn-k")
        # the official test split against the in-distribution test set (independent resamples)
        for a in MODELS:
            contrast([cv(ds, a, "id", frac)], [cv(ds, a, "test", frac)], f"id-test@{a}@{ds}@f{frac}", "split")
            error_ratio(cv(ds, a, "test", frac), cv(ds, a, "id", frac), f"test/id@{a}@{ds}@f{frac}", "split")
        for a in RETUNED:
            contrast([cv(ds, f"{a}@retuned", "id", frac)], [cv(ds, f"{a}@retuned", "test", frac)], f"id-test@{a}@retuned@{ds}@f{frac}", "split")
        for k in KS:
            contrast([cv(ds, f"kNN@k={k}", "id", frac)], [cv(ds, f"kNN@k={k}", "test", frac)], f"id-test@kNN@k={k}@{ds}@f{frac}", "split")
        for i, a in enumerate(MODELS):
            for b_ in MODELS[i + 1:]:
                contrast([cv(ds, a, "id", frac), cv(ds, b_, "test", frac)], [cv(ds, a, "test", frac), cv(ds, b_, "id", frac)],
                         f"gapdiff@{a}-{b_}@{ds}@f{frac}", "split-gaps")
    # MLP depth at the selected width (the selected depth is the curve run)
    for es in ("test", "id"):
        for dep in (1, 2, 3):
            contrast([(ds, "depth", "1", "MLP", f"d{dep}", es)], [cv(ds, "MLP", es)], f"depth{dep}-selected@{ds}@{es}", "depth")
    # E2: test-only corruption of the stress subsets
    for st in ("test", "id"):
        clean = lambda m: cv(ds, m, f"stress_{st}_clean")  # noqa: E731
        for i, a in enumerate(MODELS):
            for b_ in MODELS[i + 1:]:
                contrast([clean(a)], [clean(b_)], f"{a}-{b_}@{ds}@stress_{st}@clean", "stress-level")
        for kind, levels in CORR.items():
            for lev in levels:
                cor = lambda m: cv(ds, m, f"stress_{st}_{kind}_{lev}")  # noqa: E731
                for a in MODELS + [f"kNN@k={k}" for k in KS]:
                    contrast([clean(a)], [cor(a)], f"loss@{a}@{ds}@{st}@{kind}@{lev}", "stress-loss")
                if st == "test":  # the loss on the official stress subset minus the loss on the in-distribution one
                    for a in MODELS:
                        contrast([cv(ds, a, "stress_test_clean"), cv(ds, a, f"stress_id_{kind}_{lev}")],
                                 [cv(ds, a, f"stress_test_{kind}_{lev}"), cv(ds, a, "stress_id_clean")], f"lossdiff-split@{a}@{ds}@{kind}@{lev}", "stress-split")
                for i, a in enumerate(MODELS):
                    for b_ in MODELS[i + 1:]:
                        contrast([cor(a)], [cor(b_)], f"{a}-{b_}@{ds}@stress_{st}@{kind}@{lev}", "stress-level")
                        contrast([clean(a), cor(b_)], [cor(a), clean(b_)], f"lossdiff@{a}-{b_}@{ds}@{st}@{kind}@{lev}", "stress-models")
                for dep in (1, 2, 3):
                    contrast([(ds, "depth", "1", "MLP", f"d{dep}", f"stress_{st}_clean")], [(ds, "depth", "1", "MLP", f"d{dep}", f"stress_{st}_{kind}_{lev}")],
                             f"loss@MLP-d{dep}@{ds}@{st}@{kind}@{lev}", "depth")
        # E3: models retrained on corrupted images, on the same corrupted stress images and on the clean ones
        for kind, lev in TRAINTEST:
            for a in MODELS:
                tt = (ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")
                ttc = (ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_{st}_clean")
                to = cv(ds, a, f"stress_{st}_{kind}_{lev}")
                contrast([tt], [to], f"tt-to@{a}@{ds}@{st}@{kind}@{lev}", "settings")
                contrast([clean(a)], [tt], f"clean-tt@{a}@{ds}@{st}@{kind}@{lev}", "settings-loss")
                contrast([clean(a)], [to], f"clean-to@{a}@{ds}@{st}@{kind}@{lev}", "settings-loss")
                contrast([ttc], [clean(a)], f"ttclean-clean@{a}@{ds}@{st}@{kind}@{lev}", "settings-clean")
            # control of E3: k, C and the MLP architecture re-tuned on the corrupted validation images (code/run_images_e3_retune.py)
            rt = lambda mo: (ds, "ttretune", "1", mo, f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")  # noqa: E731
            for a in RETUNED:
                contrast([rt(f"{a}@retuned")], [(ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")],
                         f"ttretuned-tt@{a}@{ds}@{st}@{kind}@{lev}", "settings-retune")
                contrast([rt(f"{a}@retuned")], [cv(ds, a, f"stress_{st}_{kind}_{lev}")], f"ttretuned-to@{a}@{ds}@{st}@{kind}@{lev}", "settings-retune")
            for k_ in KS:
                # test-only kNN with the same k: the selected k is stored as "kNN", the others as "kNN@k=<k>"
                to_k = cv(ds, f"kNN@k={k_}", f"stress_{st}_{kind}_{lev}")
                to_k = to_k if to_k in reps else cv(ds, "kNN", f"stress_{st}_{kind}_{lev}")
                contrast([rt(f"kNN@k={k_}")], [to_k], f"ttk-to@kNN@k={k_}@{ds}@{st}@{kind}@{lev}", "settings-retune")
            for b_ in ("MLP", "CNN"):
                b_cell = rt("MLP@retuned") if b_ == "MLP" else (ds, "traintest", "1", "CNN", f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")
                contrast([rt("kNN@retuned")], [b_cell], f"kNN-{b_}@retuned@{ds}@stress_{st}@tt@{kind}@{lev}", "settings-retune")
            for i, a in enumerate(MODELS):
                for b_ in MODELS[i + 1:]:
                    tta = (ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")
                    ttb = (ds, "traintest", "1", b_, f"{kind}_{lev}", f"stress_{st}_{kind}_{lev}")
                    contrast([tta], [ttb], f"{a}-{b_}@{ds}@stress_{st}@tt@{kind}@{lev}", "settings-models")
    for a in MODELS:
        contrast([cv(ds, a, "stress_id_clean")], [cv(ds, a, "stress_test_clean")], f"id-test@{a}@{ds}@stress", "split")
        for kind, lev in TRAINTEST:  # the gap between the two stress subsets for models trained on corrupted images
            contrast([(ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_id_{kind}_{lev}")], [(ds, "traintest", "1", a, f"{kind}_{lev}", f"stress_test_{kind}_{lev}")],
                     f"id-test@{a}@{ds}@tt@{kind}@{lev}", "split")
    # the residual network of code/run_strong.py (full training set): the two test sets, the small CNN, test-only corruption
    rn = lambda es: (ds, "strong", "1", "ResNet", "f1", es)  # noqa: E731
    contrast([rn("id")], [rn("test")], f"id-test@ResNet@{ds}@f1", "strong")
    error_ratio(rn("test"), rn("id"), f"test/id@ResNet@{ds}@f1", "strong")
    for es in ("test", "id"):
        for a in MODELS:
            contrast([rn(es)], [cv(ds, a, es)], f"ResNet-{a}@{ds}@{es}@f1", "strong")
    contrast([rn("id"), cv(ds, "CNN", "test")], [rn("test"), cv(ds, "CNN", "id")], f"gapdiff@ResNet-CNN@{ds}@f1", "strong")
    for st in ("test", "id"):
        for kind, levels in CORR.items():
            for lev in levels:
                contrast([rn(f"stress_{st}_clean")], [rn(f"stress_{st}_{kind}_{lev}")], f"loss@ResNet@{ds}@{st}@{kind}@{lev}", "strong")
                contrast([rn(f"stress_{st}_{kind}_{lev}")], [cv(ds, "CNN", f"stress_{st}_{kind}_{lev}")], f"ResNet-CNN@{ds}@stress_{st}@{kind}@{lev}", "strong")
    # E5: the cross-split experiment (training source P or T; evaluation on held-out images of both sources)
    sp = lambda m, src, es: (ds, "split", "1", f"{m}@{src}", "cv", es)  # noqa: E731
    for a in MODELS:
        contrast([sp(a, "P", "id")], [sp(a, "P", "test")], f"split-gapP@{a}@{ds}", "split5")      # trained on P: own source minus the other
        contrast([sp(a, "T", "test")], [sp(a, "T", "id")], f"split-gapT@{a}@{ds}", "split5")      # trained on T: own source minus the other
        contrast([sp(a, "T", "test")], [sp(a, "P", "test")], f"split-onT@{a}@{ds}", "split5")     # on T: trained on T minus trained on P (paired)
        contrast([sp(a, "P", "id")], [sp(a, "T", "id")], f"split-onP@{a}@{ds}", "split5")         # on P: trained on P minus trained on T (paired)
        contrast([sp(a, "P", "id")], [sp(a, "T", "test")], f"split-within@{a}@{ds}", "split5")    # within-source accuracy: P minus T
        contrast([sp(a, "P", "id"), sp(a, "T", "id")], [sp(a, "P", "test"), sp(a, "T", "test")], f"split-asym@{a}@{ds}", "split5")  # gapP - gapT
        error_ratio(sp(a, "P", "test"), sp(a, "P", "id"), f"test/id@{a}@P@{ds}", "split5")
        error_ratio(sp(a, "T", "id"), sp(a, "T", "test"), f"id/test@{a}@T@{ds}", "split5")
        # the same model trained on 7,500 images (E5, source P) against the full training set: is the gap a matter of training-set size?
        contrast([sp(a, "P", "id"), cv(ds, a, "test")], [sp(a, "P", "test"), cv(ds, a, "id")], f"split-gapP-minus-full@{a}@{ds}", "split5")
    for i, a in enumerate(MODELS):
        for b_ in MODELS[i + 1:]:
            contrast([sp(a, "P", "id"), sp(b_, "P", "test")], [sp(a, "P", "test"), sp(b_, "P", "id")], f"split-gapPdiff@{a}-{b_}@{ds}", "split5")
bc = pd.DataFrame(rows)
bc.to_csv(os.path.join(B_RES, "boot_contrasts.csv"), index=False)
pd.DataFrame(ratio_rows).to_csv(os.path.join(B_RES, "boot_ratios.csv"), index=False)
import json  # noqa: E402

json.dump({"replicates": R, "generator_seed": BOOT_SEED, "smallest_p": 2 / (R + 1)}, open(os.path.join(B_RES, "boot_info.json"), "w"), indent=1)
print("cells:", len(cells), "| contrasts:", len(bc), "| ratios:", len(ratio_rows), "| replicates:", R, "|", round(time.time() - t00), "s")
