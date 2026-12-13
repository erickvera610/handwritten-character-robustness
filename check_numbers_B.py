"""Independent recomputation for Paper B (run by check_numbers.py; uses its macros, res, check and fail).

Shares no code with code/img_*.py. Reads only the predicted labels of every run and the true labels
(predictions/preds and predictions/labels.npz in the package, or $CS_WORKDIR/.cache/paperB during authoring),
recomputes accuracy with its own code and compares it with the result macros of the article:
  (a) the learning curves (E1) and the variants of the same runs (k ablation, re-tuned controls), on the official
      test split and on the in-distribution test set, means over seeds;
  (b) the in-distribution minus official contrasts of (a) (point estimates);
  (c) the test-only stress (E2) on the stress subsets of both test sets, clean and corrupted;
  (d) the train-and-test stress (E3), clean and corrupted;
  (e) the depth ablation of the MLP, the re-tuned MLP and the residual network;
  (f) the cross-split experiment (E5): models trained on the official training split (P) or on four folds of the
      official test split (T), on the in-distribution test set and on the held-out folds of the official test split.
  (g) the control of E3: kNN at every k, and k, C and the MLP architecture re-tuned on corrupted validation images,
      with the changes against the clean-image configuration and against the CNN;
  (h) kNN minus MLP with 1 % of the training set, both re-tuned, in every seed.
Bootstrap intervals and p-values are not recomputed; the point estimates are.
"""
import glob as _glob
import re as _re

import numpy as np

_root = os.path.dirname(res)
_pred = os.path.join(_root, "predictions")
_cache = _pred if os.path.isdir(os.path.join(_pred, "preds")) else os.path.join(os.environ.get("CS_WORKDIR", ""), ".cache", "paperB")
_lab = np.load(os.path.join(_cache, "labels.npz"))


def _y(ds, es):
    if es.startswith("stress_"):  # the stress subsets: positions in their test set
        st = es.split("_")[1]
        return _lab[f"{ds}__y__{st}"][_lab[f"{ds}__stress__{st}"]]
    return _lab[f"{ds}__y__{es}"]


def _acc(y, p):
    return 100 * float((np.asarray(y) == np.asarray(p)).mean())


def _files(ds, exp):
    out = {}
    for f in sorted(_glob.glob(os.path.join(_cache, "preds", f"{ds}__{exp}__*.npz"))):
        parts = os.path.basename(f)[:-4].split("__")
        out[tuple(parts[2:])] = np.load(f)
    return out


def _cond(es):
    _, st, rest = es.split("_", 2)
    return st, (rest if rest == "clean" else rest.replace("_", "@"))


for ds in ("kmnist", "emnist"):
    if f"{ds}__classes" not in _lab.files:
        continue
    # (a) to (c): learning curves, variants and test-only stress
    cells = {}
    for (s, fr), z in _files(ds, "curve").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            cells.setdefault((mo, es, fr[1:]), []).append(_acc(_y(ds, es), z[key]))
    for (ds2, exp) in ((ds, "retune"),):
        for (s, fr), z in _files(ds, exp).items():
            for key in z.files:
                mo, es = key.split("__", 1)
                cells.setdefault((mo, es, fr[1:]), []).append(_acc(_y(ds, es), z[key]))
    A = {k: float(np.mean(v)) for k, v in cells.items()}
    for (mo, es, fr), v in A.items():
        if es.startswith("stress_"):
            if fr == "1":
                st, cond = _cond(es)
                check(f"st@{ds}@{mo}@{st}@{cond}", v)
        else:
            check(f"acc@{ds}@{mo}@{es}@f{fr}", v)
            if es == "id" and (mo, "test", fr) in A:
                check(f"b@id-test@{mo}@{ds}@f{fr}@d", v - A[(mo, "test", fr)])
    # (d) train-and-test stress
    tt = {}
    for (s, tag), z in _files(ds, "traintest").items():
        kind, lev = tag.split("_")
        for key in z.files:
            mo, es = key.split("__", 1)
            st, cond = _cond(es)
            name = f"ttc@{ds}@{mo}@{st}@{kind}@{lev}" if cond == "clean" else f"tt@{ds}@{mo}@{st}@{cond}"
            tt.setdefault(name, []).append(_acc(_y(ds, es), z[key]))
    for name, v in tt.items():
        check(name, float(np.mean(v)))
    # (e) depth ablation and the residual network
    dep = {}
    for (s, tag), z in _files(ds, "depth").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            if es.startswith("stress_"):
                st, cond = _cond(es)
                name = f"dep@{ds}@{tag[1:]}@{st}@{cond}"
            else:
                name = f"dep@{ds}@{tag[1:]}@{es}"
            dep.setdefault(name, []).append(_acc(_y(ds, es), z[key]))
    for name, v in dep.items():
        check(name, float(np.mean(v)))
    strong = {}
    for (s, fr), z in _files(ds, "strong").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            if es.startswith("stress_"):
                st, cond = _cond(es)
                name = f"st@{ds}@{mo}@{st}@{cond}"
            else:
                name = f"acc@{ds}@{mo}@{es}@f1"
            strong.setdefault(name, []).append(_acc(_y(ds, es), z[key]))
    for name, v in strong.items():
        check(name, float(np.mean(v)))
    # (f) cross-split experiment: the held-out folds of the official test split form one prediction per image
    sp_id, sp_test = {}, {}
    fold = _lab[f"{ds}__splitfold"]
    ytest = _lab[f"{ds}__y__test"]
    for (s, _), z in _files(ds, "split").items():
        j = int(s[1:])
        for key in z.files:
            mo, es = key.split("__", 1)
            if es == "id":
                sp_id.setdefault(mo, []).append(_acc(_lab[f"{ds}__y__id"], z[key]))
            elif _re.fullmatch(r"splitT\d+", es):
                pos = np.flatnonzero(fold == int(es[len("splitT"):]))
                c = sp_test.setdefault(mo, [0, 0])
                c[0] += int((ytest[pos] == z[key]).sum())
                c[1] += len(pos)
    for mo, v in sp_id.items():
        m_, src = mo.split("@")
        check(f"sp@{ds}@{m_}@{src}@id", float(np.mean(v)))
    for mo, (k_, n_) in sp_test.items():
        m_, src = mo.split("@")
        if n_ == len(ytest):
            check(f"sp@{ds}@{m_}@{src}@test", 100 * k_ / n_)
        else:
            fail(f"    {ds} split {mo}: the folds cover {n_} of {len(ytest)} official test images")
    # (g) control of E3: every k and C and the configurations re-tuned on corrupted validation images (round 1 of the review)
    rt = {}
    for (s, tag), z in _files(ds, "ttretune").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            rt.setdefault((mo, es), []).append(_acc(_y(ds, es), z[key]))
    tt = {}
    for (s, tag), z in _files(ds, "traintest").items():
        for key in z.files:
            mo, es = key.split("__", 1)
            tt.setdefault((mo, es), []).append(_acc(_y(ds, es), z[key]))
    cur = {}
    for (s, fr), z in _files(ds, "curve").items():
        if fr != "f1":
            continue
        for key in z.files:
            mo, es = key.split("__", 1)
            cur.setdefault((mo, es), []).append(_acc(_y(ds, es), z[key]))
    for (mo, es), v in rt.items():
        st, cond = _cond(es)
        check(f"ttr@{ds}@{mo}@{st}@{cond}", float(np.mean(v)))
        kind, lev = cond.split("@")
        if mo.endswith("@retuned"):
            base = mo.split("@")[0]
            check(f"b@ttretuned-tt@{base}@{ds}@{st}@{kind}@{lev}@d", float(np.mean(v)) - float(np.mean(tt[(base, es)])))
            if base == "kNN":
                check(f"b@kNN-CNN@retuned@{ds}@stress_{st}@tt@{kind}@{lev}@d", float(np.mean(v)) - float(np.mean(tt[("CNN", es)])))
        elif mo.startswith("kNN@k="):
            to = cur.get((mo, es)) or cur[("kNN", es)]  # the selected k is stored under the plain name
            check(f"b@ttk-to@{mo}@{ds}@{st}@{kind}@{lev}@d", float(np.mean(v)) - float(np.mean(to)))
    # (h) kNN minus MLP with 1 % of the training set, both re-tuned, seed by seed
    kn = {s: z for (s, fr), z in _files(ds, "curve").items() if fr == "f0.01"}
    ml = {s: z for (s, fr), z in _files(ds, "retune").items() if fr == "f0.01"}
    for es in ("test", "id"):
        name = f"seedrange@kNN-MLP@retuned@{ds}@{es}@f0.01"
        if name in macros:
            got = [float(x.replace("$-$", "-")) for x in _re.findall(r"\$-\$[0-9.]+|[0-9]+\.[0-9]+", macros[name])]
            want = [_acc(_y(ds, es), kn[s][f"kNN@retuned__{es}"]) - _acc(_y(ds, es), ml[s][f"MLP@retuned__{es}"]) for s in sorted(kn)]
            for g_, w_ in zip(got, want):
                check_value = abs(g_ - w_) <= 0.051
                n_checked += 1
                if not check_value:
                    fails += 1
                    print(f"    MISMATCH {name}: {g_} vs recomputed {w_:.3f}")
