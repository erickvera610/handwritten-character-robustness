"""Macros, tables and statement checks of Paper B, from the result files.

    python code/img_report.py        (after img_analysis.py, img_bootstrap.py, img_shift.py, img_variants.py,
                                      img_mechanisms.py and img_provenance.py)

Every number of the manuscript comes from manuscript/results_macros.tex, which this script writes, or from a
table_*.tex file, which it writes as well. The script reads only result files (results/*.csv, *.json) and the
labels of the evaluation sets; it trains nothing.
Names of the result macros (read with \\Bx{name}):
  n@<dataset>@<quantity>                        sizes of the image sets
  sel@<dataset>@<model>, val@..., cpu@...       selected configuration, its validation accuracy, CPU seconds of a fit
  acc@<dataset>@<model>@<set>@f<fraction>       accuracy (%), mean over seeds; @lo and @hi: 95 % interval over images;
                                                sd@... standard deviation over seeds; f1@... macro-F1
  st@<dataset>@<model>@<subset>@<condition>     accuracy on a stress subset (test or id); condition: clean or
                                                <corruption>@<severity>; tt@... after training on corrupted images;
                                                ttc@... the same models on the clean stress images
  dep@<dataset>@<layers>@<set or condition>     MLP with one, two or three hidden layers
  sp@<dataset>@<model>@<P|T>@<id|test>          cross-split experiment (E5)
  (the residual network of code/run_strong.py appears as the model ResNet in acc@..., st@... and its contrasts)
  b@<contrast>@{d,lo,hi,p}                      a contrast of results/boot_contrasts.csv (points)
  r@<ratio>@{v,lo,hi}                           a ratio of error rates of results/boot_ratios.csv
  dom@..., nov@..., dist@..., sc@..., var@..., varg@..., vard@..., desc@...   the diagnostics of the split
  nb@..., conc@..., occ@..., pc@...            the analyses behind the corruption results
The statements of the text that depend on the numbers are checked at the end; the script stops if one of them
does not hold (IMG_ALLOW_PARTIAL=1 turns this into a warning, for a draft with one dataset).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_analysis as AN  # noqa: E402

B_RES = os.path.join(ROOT, "results")
B_MS = os.path.join(ROOT, "manuscript")
T_START = time.time()
PARTIAL_OK = os.environ.get("IMG_ALLOW_PARTIAL") == "1"
MODELS = ["NC", "LR", "kNN", "MLP", "CNN"]
SHOW = {"NC": "NC", "LR": "LR", "kNN": "$k$NN", "MLP": "MLP", "CNN": "CNN"}
DSNAME = {"kmnist": "KMNIST", "emnist": "EMNIST"}
FRACS = ["0.01", "0.05", "0.1", "0.25", "1"]
KS = [1, 3, 5, 7, 11, 21]
CORR = {"gaussian": ["0.1", "0.2", "0.3", "0.5"], "saltpepper": ["0.05", "0.1", "0.2", "0.3"],
        "patch": ["4", "8", "12", "16"], "pixelmask": ["0.1", "0.25", "0.5", "0.75"]}
CNAME = {"gaussian": "Gaussian noise", "saltpepper": "Salt and pepper", "patch": "Patch occlusion", "pixelmask": "Pixel masking"}
CSYM = {"gaussian": "\\sigma", "saltpepper": "p", "patch": "s", "pixelmask": "m"}
TRAINTEST = [("gaussian", "0.5"), ("patch", "16"), ("pixelmask", "0.5")]
KMNIST_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]

cells = pd.read_csv(os.path.join(B_RES, "boot_cells.csv"), dtype={"fraction": str, "tag": str})
con = pd.read_csv(os.path.join(B_RES, "boot_contrasts.csv")).set_index("name")
rat = pd.read_csv(os.path.join(B_RES, "boot_ratios.csv")).set_index("name")
summ = AN.load_summary()
summ["fraction"] = summ.fraction.map(lambda v: f"{v:g}")
assert con.index.is_unique and rat.index.is_unique
DS = [ds for ds in ("kmnist", "emnist") if ((cells.dataset == ds) & (cells.experiment == "split")).any()
      and ((cells.dataset == ds) & (cells.experiment == "traintest")).any()]
PARTIAL = [ds for ds in ("kmnist", "emnist") if ds not in DS]
assert DS, "no complete dataset"
sel = {ds: json.load(open(os.path.join(B_RES, f"selected_{ds}.json"))) for ds in DS}
runs = pd.concat([pd.read_csv(os.path.join(B_RES, f"runs_{ds}.csv")) for ds in DS], ignore_index=True)
tune = pd.concat([pd.read_csv(os.path.join(B_RES, f"tuning_{ds}.csv")) for ds in DS], ignore_index=True)
retune = pd.concat([pd.read_csv(os.path.join(B_RES, f"retune_{ds}.csv")) for ds in DS], ignore_index=True)
mac = {}


def m(name, value):
    assert name not in mac or mac[name] == str(value), f"macro {name} defined twice with different values: {mac[name]} / {value}"
    mac[name] = str(value)


def fx(x, nd=1):
    """A number with nd decimals; a negative sign is set in mathematics; no negative zero."""
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", "$-$")


def trio(d, lo, hi):
    """Estimate and interval of a contrast in points: one decimal, two if all three are below one in size."""
    nd = 2 if max(abs(d), abs(lo), abs(hi)) < 0.995 else 1
    return fx(d, nd), fx(lo, nd), fx(hi, nd)


def pstr(p):
    return "<0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.1 else f"{p:.2f}")


def thousands(n):
    return f"{int(n):,}".replace(",", "{,}")


def fr_pct(frac):
    return f"{100 * float(frac):g}"


# ------------------------------------------------------------------ 1. design numbers
LAB = AN.LAB
for ds in DS:
    nc = len(LAB[f"{ds}__classes"])
    m(f"n@{ds}@classes", nc)
    for es in ("train", "val", "id", "test"):
        y = LAB[f"{ds}__y__{es}"]
        per = np.bincount(y, minlength=nc)
        assert per.min() == per.max(), (ds, es)
        m(f"n@{ds}@{es}", thousands(len(y)))
        m(f"n@{ds}@{es}@perclass", thousands(per[0]))
    for es in ("id", "test"):
        m(f"n@{ds}@stress_{es}", thousands(len(LAB[f"{ds}__stress__{es}"])))
    m(f"n@{ds}@stress@perclass", AN.STRESS_PER_CLASS[ds])
    fold = LAB[f"{ds}__splitfold"]
    m(f"n@{ds}@fold", thousands((fold == 0).sum()))
    sp_runs = runs[(runs.dataset == ds) & (runs.experiment == "split_trainT")]
    assert sp_runs.n_train.nunique() == 1 and sp_runs.n_val.nunique() == 1
    m(f"n@{ds}@split@train", thousands(sp_runs.n_train.iloc[0]))
    m(f"n@{ds}@split@val", thousands(sp_runs.n_val.iloc[0]))
    m(f"n@{ds}@split@train@perclass", thousands(sp_runs.n_train.iloc[0] // nc))
    m(f"n@{ds}@split@val@perclass", thousands(sp_runs.n_val.iloc[0] // nc))
    for fr in FRACS:
        r_ = runs[(runs.dataset == ds) & (runs.experiment == "curve") & (runs.fraction.map(lambda v: f"{v:g}") == fr) & (runs.model == "NC")]
        assert r_.n_train.nunique() == 1, (ds, fr)
        m(f"n@{ds}@train@f{fr}", thousands(r_.n_train.iloc[0]))
        m(f"n@{ds}@val@f{fr}", thousands(r_.n_val.iloc[0]))
prov = json.load(open(os.path.join(B_RES, "provenance.json"))) if os.path.exists(os.path.join(B_RES, "provenance.json")) else {}
if "kmnist" in prov:
    m("prov@kmnist@knn4", f"{prov['kmnist']['knn4_distance_weighted_test_accuracy']:.2f}")
    m("prov@kmnist@official@train", thousands(prov["kmnist"]["train_images"]))
    m("prov@kmnist@official@test", thousands(prov["kmnist"]["test_images"]))
if "emnist" in prov:
    m("prov@emnist@ls", f"{prov['emnist']['least_squares_linear_test_accuracy']:.2f}")
    m("prov@emnist@official@train", thousands(prov["emnist"]["train_images"]))
    m("prov@emnist@official@test", thousands(prov["emnist"]["test_images"]))


# ------------------------------------------------------------------ 2. tuning and cost
def cfg_str(model, cfg):
    if model == "LR":
        return f"$C={cfg['C']:g}$"
    if model == "kNN":
        return f"$k={cfg['k']}$"
    if model == "MLP":
        return "(" + ", ".join(str(h) for h in cfg["hidden"]) + ")"
    return "fixed"


tune["cfg"] = tune.config.map(json.loads)
for ds in DS:
    t = tune[tune.dataset == ds]
    for model in ("LR", "kNN", "MLP"):
        g = t[t.model == model]
        best = sel[ds][model]
        m(f"sel@{ds}@{model}", cfg_str(model, best))
        key = json.dumps(best)
        row = g[g.config.map(lambda c: json.loads(c) == json.loads(key))]
        assert len(row) == 1, (ds, model, best)
        m(f"val@{ds}@{model}", f"{100 * row.val_acc.iloc[0]:.1f}")
        grid = g[g.extended == 0]
        m(f"valmin@{ds}@{model}", f"{100 * grid.val_acc.min():.1f}")
        m(f"valmax@{ds}@{model}", f"{100 * grid.val_acc.max():.1f}")
        for r_ in g.itertuples():
            tag = {"LR": lambda c: f"C{c['C']:g}", "kNN": lambda c: f"k{c['k']}", "MLP": lambda c: "h" + "x".join(str(h) for h in c["hidden"])}[model](r_.cfg)
            m(f"tune@{ds}@{model}@{tag}", f"{100 * r_.val_acc:.1f}")
    ext = t[(t.model == "MLP") & (t.extended == 1)]
    m(f"mlpext@{ds}@run", int(len(ext) > 0))
    if len(ext):
        m(f"mlpext@{ds}@val", f"{100 * ext.val_acc.iloc[0]:.1f}")
        m(f"mlpext@{ds}@gain", fx(100 * (ext.val_acc.iloc[0] - t[(t.model == "MLP") & (t.extended == 0)].val_acc.max()), 1))
    lr_ext = t[(t.model == "LR") & (t.extended == 1)]
    m(f"lrext@{ds}@n", len(lr_ext))
    knn_s = t[t.model == "kNN"].seconds.max()
    m(f"knnsearch@{ds}@seconds", f"{knn_s:.0f}")
    m(f"knnsearch@{ds}@ms", f"{1000 * knn_s / len(LAB[f'{ds}__y__val']):.1f}")
    ref = runs[(runs.dataset == ds) & (runs.experiment == "curve")].assign(fr=lambda d_: d_.fraction.map(lambda v: f"{v:g}"))
    for fr in FRACS:
        for model in MODELS:
            g = ref[(ref.fr == fr) & (ref.model == model)]
            if len(g):
                m(f"cpu@{ds}@{model}@f{fr}", f"{g.fit_cpu.mean():.1f}" if g.fit_cpu.mean() < 10 else f"{g.fit_cpu.mean():.0f}")
                if model in ("MLP", "CNN"):
                    m(f"epochs@{ds}@{model}@f{fr}", f"{g.epochs.mean():.0f}")
                    m(f"updates@{ds}@{model}@f{fr}", thousands(round(g.updates.mean(), -1)))
    nets = runs[(runs.dataset == ds) & runs.model.isin(["MLP", "CNN"])]
    m(f"hitcap@{ds}", int(nets.hit_cap.fillna(0).sum()))
    m(f"netruns@{ds}", len(nets))
    lr_runs = runs[(runs.dataset == ds) & (runs.model == "LR")]
    m(f"lrmaxiter@{ds}", int(lr_runs.n_iter.max()))

# software versions of the environment that ran the experiments and this script
import platform  # noqa: E402

import PIL  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402

ENV = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
       "torch": torch.__version__.split("+")[0], "pillow": PIL.__version__}
json.dump(ENV, open(os.path.join(B_RES, "environment.json"), "w"), indent=1)
for k_, v_ in ENV.items():
    m(f"env@{k_}", v_)
for ds in DS:  # the residual network of code/run_strong.py
    rr_ = runs[(runs.dataset == ds) & (runs.experiment == "strong")]
    if len(rr_):
        m(f"cpu@{ds}@ResNet@f1", thousands(round(rr_.fit_cpu.mean())))
        m(f"val@{ds}@ResNet", f"{100 * rr_.val_acc.mean():.1f}")
        m(f"resnet@{ds}@seeds", len(rr_))
m("resnet@params", thousands(77754))

# ------------------------------------------------------------------ 3. cells
C = cells.set_index(["dataset", "experiment", "fraction", "model", "tag", "evalset"])
S = summ.set_index(["dataset", "experiment", "fraction", "model", "tag", "evalset"])
assert C.index.is_unique


def cell(key):
    return C.loc[key]


def put_cell(name, key):
    r_ = C.loc[key]
    m(name, f"{r_.estimate:.1f}")
    m(name + "@lo", f"{r_.lo:.1f}")
    m(name + "@hi", f"{r_.hi:.1f}")
    return r_.estimate


for key, r_ in C.iterrows():
    ds, exp, fr, model, tag, es = key
    if ds not in DS:
        continue
    cond = None
    if es.startswith("stress_"):
        _, st, rest = es.split("_", 2)
        cond = rest if rest == "clean" else rest.replace("_", "@")
    if exp == "curve" and cond is None:
        name = f"acc@{ds}@{model}@{es}@f{fr}"
        if key in S.index:
            sd = S.loc[key].accuracy_std
            m(f"sd@{ds}@{model}@{es}@f{fr}", f"{100 * (sd if pd.notna(sd) else 0):.1f}")
            m(f"f1@{ds}@{model}@{es}@f{fr}", f"{100 * S.loc[key].macro_f1_mean:.1f}")
    elif exp == "curve":
        assert fr == "1"
        name = f"st@{ds}@{model}@{st}@{cond}"
    elif exp == "strong":
        name = f"acc@{ds}@{model}@{es}@f1" if cond is None else f"st@{ds}@{model}@{st}@{cond}"
        if cond is None and key in S.index:
            m(f"sd@{ds}@{model}@{es}@f1", f"{100 * S.loc[key].accuracy_std:.1f}")
    elif exp == "traintest":
        kind, lev = tag.split("_")
        name = (f"ttc@{ds}@{model}@{st}@{kind}@{lev}" if cond == "clean" else f"tt@{ds}@{model}@{st}@{cond}")
        if cond != "clean":
            assert cond == f"{kind}@{lev}", key
    elif exp == "ttretune":  # control of E3: every k and C, and the configurations re-tuned on corrupted validation images
        name = f"ttr@{ds}@{model}@{st}@{cond}"
    elif exp == "depth":
        name = f"dep@{ds}@{tag[1:]}@{es if cond is None else st + '@' + cond}"
    elif exp == "split":
        mo, src = model.split("@")
        name = f"sp@{ds}@{mo}@{src}@{es}"
    else:
        raise ValueError(key)
    put_cell(name, key)
for ds in DS:  # the selected depth of the MLP is the reference run; it joins the depth series under its own name
    dsel = len(sel[ds]["MLP"]["hidden"])
    m(f"depsel@{ds}", dsel)
    m(f"widthsel@{ds}", sel[ds]["MLP"]["hidden"][0])
    for name in [n_ for n_ in list(mac) if n_.startswith(f"acc@{ds}@MLP@") and n_.split("@")[4] == "f1" and n_.split("@")[3] in ("id", "test")]:
        p_ = name.split("@")
        m("@".join([f"dep@{ds}@{dsel}@{p_[3]}"] + p_[5:]), mac[name])
    for name in [n_ for n_ in list(mac) if n_.startswith(f"st@{ds}@MLP@")]:
        m(f"dep@{ds}@{dsel}@" + name[len(f"st@{ds}@MLP@"):], mac[name])
for ds in DS:  # the selected k under its own name, so that the k ablation reads as one series
    ksel = sel[ds]["kNN"]["k"]
    m(f"ksel@{ds}", ksel)
    for name in [n_ for n_ in list(mac) if f"@{ds}@kNN@" in n_ and n_.split("@")[0] in ("acc", "sd", "f1", "st")]:
        m(name.replace("@kNN@", f"@kNN@k={ksel}@"), mac[name])

# ------------------------------------------------------------------ 4. contrasts and ratios
for name, r_ in con.iterrows():
    if not any(f"@{ds}" in name for ds in DS):
        continue
    d_, lo_, hi_ = trio(r_["diff"], r_.lo, r_.hi)
    m(f"b@{name}@d", d_)
    m(f"b@{name}@lo", lo_)
    m(f"b@{name}@hi", hi_)
    m(f"b@{name}@p", pstr(r_.p_boot))
    n_, nlo_, nhi_ = trio(-r_["diff"], -r_.hi, -r_.lo)  # the same contrast with the opposite sign
    m(f"b@{name}@nd", n_)
    m(f"b@{name}@nlo", nlo_)
    m(f"b@{name}@nhi", nhi_)
for name, r_ in rat.iterrows():
    if not any(f"@{ds}" in name for ds in DS):
        continue
    m(f"r@{name}@v", f"{r_.ratio:.2f}")
    m(f"r@{name}@lo", f"{r_.lo:.2f}")
    m(f"r@{name}@hi", f"{r_.hi:.2f}")


def B(name):
    return con.loc[name]


def excl0(name):
    r_ = con.loc[name]
    return r_.lo > 0 or r_.hi < 0


# ------------------------------------------------------------------ 5. diagnostics of the split
dom = pd.read_csv(os.path.join(B_RES, "shift_domain.csv"))
nov = pd.read_csv(os.path.join(B_RES, "shift_novelty.csv"))
dsum = pd.read_csv(os.path.join(B_RES, "shift_distance_summary.csv")).set_index(["dataset", "model"])
ssum = pd.read_csv(os.path.join(B_RES, "shift_score_summary.csv")).set_index(["dataset", "model"])
sacc = pd.read_csv(os.path.join(B_RES, "shift_score_accuracy.csv"))
dacc = pd.read_csv(os.path.join(B_RES, "shift_distance_accuracy.csv"))
TASK = {"official test split vs training set": "test", "in-distribution test set vs training set": "id",
        "official test split (whole) vs training set": "testall", "in-distribution test set vs training set (scores of the same classifier)": "idall"}
for r_ in dom.itertuples():
    if r_.dataset not in DS:
        continue
    k_ = f"dom@{r_.dataset}@{TASK[r_.task]}@{r_.classifier}"
    m(k_ + "@auc", f"{r_.auc:.3f}")
    m(k_ + "@lo", f"{r_.ci95_lo:.3f}")
    m(k_ + "@hi", f"{r_.ci95_hi:.3f}")
    m(k_ + "@within", f"{r_.auc_within_class_mean:.3f}")
    m(k_ + "@wmin", f"{r_.auc_within_class_min:.3f}")
    m(k_ + "@wmax", f"{r_.auc_within_class_max:.3f}")
    m(k_ + "@n", thousands(r_.n_per_source))
NOVKEY = {("training set (full)", "official test split"): "fwd", ("official test split (four folds)", "in-distribution test set"): "rev",
          ("training set (sample)", "official test split (one fold)"): "fwdsmall"}
for ds in DS:
    g = nov[nov.dataset == ds]
    for (ref_, q_), k_ in NOVKEY.items():
        t = g[(g.reference == ref_) & (g["query"] == q_)]
        assert len(t), (ds, ref_, q_)
        m(f"nov@{ds}@{k_}@far", f"{100 * t.share_far.mean():.1f}")
        m(f"nov@{ds}@{k_}@med", f"{t.median_distance.mean():.2f}")
        m(f"nov@{ds}@{k_}@medthr", f"{t.median_distance_threshold_set.mean():.2f}")
        m(f"nov@{ds}@{k_}@folds", len(t))
        m(f"nov@{ds}@{k_}@nref", thousands(t.n_ref_per_class.iloc[0]))
    for model in MODELS:
        r_ = dsum.loc[(ds, model)]
        for a_, b_ in (("gap", "gap"), ("expl", "gap_explained_by_distance"), ("equal", "gap_at_equal_distance"), ("accfar", "acc_test_beyond_p95"),
                       ("accnear", "acc_test_within_p95")):
            m(f"dist@{ds}@{model}@{a_}", fx(r_[b_], 1))
        m(f"dist@{ds}@{model}@share", fx(100 * r_.gap_explained_by_distance / r_.gap, 0) if abs(r_.gap) > 0.5 else "n/a")
        r_ = ssum.loc[(ds, model)]
        for a_, b_ in (("gap", "gap"), ("expl", "gap_explained_by_score"), ("equal", "gap_at_equal_score"), ("accfar", "acc_test_beyond_p95"),
                       ("accnear", "acc_test_within_p95"), ("acclowtest", "acc_test_below_id_median"), ("acclowid", "acc_id_below_id_median")):
            m(f"sc@{ds}@{model}@{a_}", fx(r_[b_], 1))
        m(f"sc@{ds}@{model}@share", fx(100 * r_.gap_explained_by_score / r_.gap, 0) if abs(r_.gap) > 0.5 else "n/a")
        for b_ in (0, 10):
            for src in ("id", "test"):
                t = sacc[(sacc.dataset == ds) & (sacc.model == model) & (sacc.source == src) & (sacc.bin == b_)]
                m(f"scbin@{ds}@{model}@{src}@{b_}", f"{100 * t.accuracy.iloc[0]:.1f}")
    m(f"sc@{ds}@beyond", f"{100 * ssum.loc[(ds, 'CNN')].share_test_beyond_p95:.1f}")
    m(f"sc@{ds}@below", f"{100 * ssum.loc[(ds, 'CNN')].share_test_below_id_median:.1f}")
    m(f"dist@{ds}@beyond", f"{100 * dsum.loc[(ds, 'CNN')].share_test_beyond_p95:.1f}")
vtv = pd.read_csv(os.path.join(B_RES, "variants_tv.csv")).set_index(["dataset", "K"])
vgap = pd.read_csv(os.path.join(B_RES, "variants_gap.csv")).set_index(["dataset", "K", "model"])
vdif = pd.read_csv(os.path.join(B_RES, "variants_difficulty.csv")).set_index(["dataset", "K", "model"])
desc = pd.read_csv(os.path.join(B_RES, "descriptors.csv"))
VK = sorted({k for (d_, k) in vtv.index})
DKEY = {"mean intensity": "ink", "share of bright pixels": "bright", "share of soft pixels": "soft", "intensity of the frame": "frame",
        "height of the bounding box": "height", "width of the bounding box": "width", "mean difference between neighbouring pixels": "grad",
        "connected components": "comp", "all eight (logistic regression, cross-validated)": "all"}
for ds in DS:
    for K in VK:
        r_ = vtv.loc[(ds, K)]
        m(f"var@{ds}@K{K}@tvid", f"{r_.tv_id:.3f}")
        m(f"var@{ds}@K{K}@tvtest", f"{r_.tv_test:.3f}")
        m(f"var@{ds}@K{K}@tvtestid", f"{r_.tv_test_at_id_size:.3f}")
        for model in MODELS:
            g = vgap.loc[(ds, K, model)]
            m(f"varg@{ds}@K{K}@{model}@std", fx(g.acc_test_standardised, 1))
            d_, lo_, hi_ = trio(g.gap_explained_by_variants, g.explained_lo, g.explained_hi)
            m(f"varg@{ds}@K{K}@{model}@expl", d_)
            m(f"varg@{ds}@K{K}@{model}@lo", lo_)
            m(f"varg@{ds}@K{K}@{model}@hi", hi_)
            m(f"varg@{ds}@K{K}@{model}@within", fx(g.gap_within_variants, 1))
            m(f"varg@{ds}@K{K}@{model}@share", fx(100 * g.gap_explained_by_variants / g.gap, 0) if abs(g.gap) > 0.5 else "n/a")
            h = vdif.loc[(ds, K, model)]
            m(f"vard@{ds}@K{K}@{model}@rho", fx(h.spearman, 2))
            m(f"vard@{ds}@K{K}@{model}@p", pstr(h.p))
            m(f"vard@{ds}@K{K}@{model}@over", fx(h.acc_id_over, 1))
            m(f"vard@{ds}@K{K}@{model}@under", fx(h.acc_id_under, 1))
        h = vdif.loc[(ds, K, "CNN")]
        m(f"vard@{ds}@K{K}@n", int(h.variants))
        m(f"vard@{ds}@K{K}@nover", int(h.variants_over))
        m(f"vard@{ds}@K{K}@testshare", f"{100 * h.share_test_in_over:.0f}")
        m(f"vard@{ds}@K{K}@trainshare", f"{100 * h.share_training_in_over:.0f}")
        m(f"var@{ds}@K{K}@empty", int(vgap.loc[(ds, K, "CNN")].empty_cells))
    for r_ in desc[desc.dataset == ds].itertuples():
        k_ = f"desc@{ds}@{'test' if r_.task.startswith('official') else 'id'}@{DKEY[r_.descriptor]}"
        m(k_ + "@auc", f"{r_.auc:.3f}")
        m(k_ + "@lo", f"{r_.ci95_lo:.3f}")
        m(k_ + "@hi", f"{r_.ci95_hi:.3f}")
        if pd.notna(r_.standardised_difference):
            m(k_ + "@smd", fx(r_.standardised_difference, 2))

# ------------------------------------------------------------------ 6. analyses behind the corruption results
nbr = pd.read_csv(os.path.join(B_RES, "knn_neighbours.csv"), dtype={"level": str})
conc = pd.read_csv(os.path.join(B_RES, "pred_concentration.csv"), dtype={"level": str})
occ = pd.read_csv(os.path.join(B_RES, "occlusion_ink.csv"))
pcl = pd.read_csv(os.path.join(B_RES, "per_class.csv"), dtype={"class": str})
SETKEY = {"test-only": "to", "train-and-test": "tt", "corrupted training set, clean queries": "tc"}
BINKEY = {"<5%": "b0", "5-25%": "b1", "25-50%": "b2", ">50%": "b3"}
for r_ in nbr[nbr.dataset.isin(DS)].itertuples():
    k_ = f"nb@{r_.dataset}@{SETKEY[r_.setting]}@{r_.corruption}" + ("" if r_.corruption == "clean" else f"@{float(r_.level):g}")
    m(k_ + "@acc", f"{r_.accuracy:.1f}")
    m(k_ + "@kept", f"{100 * r_.nn3_kept:.0f}")
    m(k_ + "@rho", f"{r_.rank_correlation:.2f}")
    m(k_ + "@true", f"{100 * r_.nn3_true_label:.0f}")
    m(k_ + "@dist", f"{r_.nn_distance:.2f}")
    m(k_ + "@qink", f"{r_.query_ink:.3f}")
    m(k_ + "@nnink", f"{r_.nn_ink:.3f}")
    m(k_ + "@top", f"{100 * r_.top_share:.0f}")
    m(k_ + "@topclass", r_.top_class)
    m(k_ + "@inkcorr", fx(r_.ink_share_correlation, 2))
for r_ in conc[conc.dataset.isin(DS)].itertuples():
    k_ = f"conc@{r_.dataset}@{SETKEY[r_.setting]}@{r_.model}@{r_.corruption}" + ("" if r_.corruption == "clean" else f"@{float(r_.level):g}")
    m(k_ + "@top", f"{100 * r_.top_share:.0f}")
    m(k_ + "@ent", f"{r_.entropy:.2f}")
for ds in DS:
    o = occ[occ.dataset == ds].groupby(["model", "bin"], observed=True)[["n", "correct"]].sum()
    for (model, b_), r_ in o.iterrows():
        m(f"occ@{ds}@{model}@{BINKEY[b_]}", f"{100 * r_.correct / r_.n:.1f}")
        m(f"occn@{ds}@{BINKEY[b_]}", thousands(r_.n))
    for size, g in occ[occ.dataset == ds].groupby("size"):
        m(f"occ@{ds}@erased@{size:g}", f"{100 * g.erased_mean.mean():.0f}")
    for r_ in pcl[pcl.dataset == ds].itertuples():
        k_ = f"pc@{ds}@{r_.model}@{getattr(r_, '_3')}"
        m(k_ + "@id", f"{r_.recall_id:.1f}")
        m(k_ + "@test", f"{r_.recall_test:.1f}")
        m(k_ + "@gap", fx(r_.gap, 1))
    for model in MODELS:
        g = pcl[(pcl.dataset == ds) & (pcl.model == model)]
        m(f"pc@{ds}@{model}@gapmin", fx(g.gap.min(), 1))
        m(f"pc@{ds}@{model}@gapmax", fx(g.gap.max(), 1))
        m(f"pc@{ds}@{model}@positive", int((g.gap > 0).sum()))
        m(f"pc@{ds}@{model}@argmax", g.loc[g.gap.idxmax(), "class"])
        m(f"pc@{ds}@{model}@argmin", g.loc[g.gap.idxmin(), "class"])


# ------------------------------------------------------------------ 6b. the primary family, with Holm's adjustment and the seeds
binfo = json.load(open(os.path.join(B_RES, "boot_info.json")))
m("boot@R", thousands(binfo["replicates"]))
m("boot@pmin", f"{binfo['smallest_p']:.5f}".rstrip("0"))
met = pd.read_csv(os.path.join(B_RES, "metrics.csv"), dtype={"tag": str})
met["fraction"] = met.fraction.map(lambda v: f"{v:g}")
MI = met.set_index(["dataset", "experiment", "fraction", "seed", "model", "tag", "evalset"]).accuracy.sort_index()
# kNN minus MLP with 1 % of the training set, both re-tuned, in every seed (round 1 of the review, R1 and R13)
for ds in DS:
    for es in ("test", "id"):
        v_ = [100 * (MI[(ds, "curve", "0.01", s_, "kNN@retuned", "f0.01", es)] - MI[(ds, "retune", "0.01", s_, "MLP@retuned", "f0.01", es)]) for s_ in (0, 1, 2)]
        m(f"seedrange@kNN-MLP@retuned@{ds}@{es}@f0.01", ", ".join(fx(x_, 1) for x_ in v_[:-1]) + " and " + fx(v_[-1], 1) + " points")
        m(f"seedsign@kNN-MLP@retuned@{ds}@{es}@f0.01", int(all(x_ > 0 for x_ in v_)) - int(all(x_ < 0 for x_ in v_)))
        w_ = [100 * (MI[(ds, "curve", "0.01", s_, "kNN", "f0.01", es)] - MI[(ds, "curve", "0.01", s_, "MLP", "f0.01", es)]) for s_ in (0, 1, 2)]
        m(f"seedrange@kNN-MLP@fixed@{ds}@{es}@f0.01", ", ".join(fx(x_, 1) for x_ in w_[:-1]) + " and " + fx(w_[-1], 1) + " points")
        m(f"seedsign@kNN-MLP@fixed@{ds}@{es}@f0.01", int(all(x_ > 0 for x_ in w_)) - int(all(x_ < 0 for x_ in w_)))


def holm_adjust(p):
    p = np.asarray(p, dtype=float)
    out, running = np.empty(len(p)), 0.0
    for i_, ix_ in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - i_) * p[ix_]))
        out[ix_] = running
    return out


def seeds_of(ds, kind, mo, a=None, b=None):
    """The contrast in every seed (or fold), in points."""
    if kind == "id-test":
        return [100 * (MI[(ds, "curve", "1", s_, mo, "f1", "id")] - MI[(ds, "curve", "1", s_, mo, "f1", "test")]) for s_ in (0, 1, 2)]
    if kind == "gapP":
        return [100 * (MI[(ds, "split", "1", j, f"{mo}@P", "cv", "id")] - MI[(ds, "split", "1", j, f"{mo}@P", "cv", f"splitT{j}")]) for j in range(5)]
    if kind == "gapT":
        return [100 * (MI[(ds, "split", "1", j, f"{mo}@T", "cv", f"splitT{j}")] - MI[(ds, "split", "1", j, f"{mo}@T", "cv", "id")]) for j in range(5)]
    if kind == "loss":
        return [100 * (MI[(ds, "curve", "1", s_, mo, "f1", "stress_test_clean")] - MI[(ds, "curve", "1", s_, mo, "f1", f"stress_test_{a}_{b}")]) for s_ in (0, 1, 2)]
    if kind == "tt-to":
        return [100 * (MI[(ds, "traintest", "1", s_, mo, f"{a}_{b}", f"stress_test_{a}_{b}")] - MI[(ds, "curve", "1", s_, mo, "f1", f"stress_test_{a}_{b}")]) for s_ in (0, 1, 2)]
    raise ValueError(kind)


prim = []
for ds in DS:
    for mo in MODELS:
        prim.append((ds, "id-test", f"id-test@{mo}@{ds}@f1", seeds_of(ds, "id-test", mo)))
    for mo in MODELS:
        prim.append((ds, "e5-P", f"split-gapP@{mo}@{ds}", seeds_of(ds, "gapP", mo)))
        prim.append((ds, "e5-T", f"split-gapT@{mo}@{ds}", seeds_of(ds, "gapT", mo)))
    for kind, levels in CORR.items():
        for mo in MODELS:
            prim.append((ds, "loss", f"loss@{mo}@{ds}@test@{kind}@{levels[-1]}", seeds_of(ds, "loss", mo, kind, levels[-1])))
    for kind, lev in TRAINTEST:
        for mo in MODELS:
            prim.append((ds, "tt-to", f"tt-to@{mo}@{ds}@test@{kind}@{lev}", seeds_of(ds, "tt-to", mo, kind, lev)))
pf = pd.DataFrame([{"dataset": ds, "group": g, "name": n_, "diff": con.loc[n_, "diff"], "lo": con.loc[n_, "lo"], "hi": con.loc[n_, "hi"], "p_boot": con.loc[n_, "p_boot"],
                    "seed_min": min(sd_), "seed_max": max(sd_), "seeds": " ".join(f"{v:.2f}" for v in sd_)} for ds, g, n_, sd_ in prim])
assert len(pf) == 50 * len(DS) and pf.name.is_unique
pf["p_holm"] = holm_adjust(pf.p_boot.to_numpy())
pf["excludes_zero"] = (pf.lo > 0) | (pf.hi < 0)
pf["same_sign_in_seeds"] = (np.sign(pf.seed_min) == np.sign(pf.seed_max)) & (np.sign(pf.seed_min) == np.sign(pf["diff"]))
pf.to_csv(os.path.join(B_RES, "primary_contrasts.csv"), index=False)
m("holm@n", len(pf))
m("holm@pmin", pstr(pf.p_holm.min()).replace("<", ""))
for _, r_ in pf.iterrows():
    m(f"b@{r_['name']}@ph", pstr(r_.p_holm))
    m(f"b@{r_['name']}@smin", fx(r_.seed_min, 1))
    m(f"b@{r_['name']}@smax", fx(r_.seed_max, 1))
GROUPS = [("id-test", "Official test split against in-distribution test set"), ("e5-P", "E5, models trained on the training split"),
          ("e5-T", "E5, models trained on the official test split"), ("loss", "E2, loss at the highest severity"), ("tt-to", "E3, change from test-only to train-and-test")]
for ds in DS:
    for g, _ in GROUPS:
        t = pf[(pf.dataset == ds) & (pf.group == g)]
        m(f"prim@{ds}@{g}@n", len(t))
        m(f"prim@{ds}@{g}@nexcl", int(t.excludes_zero.sum()))
        m(f"prim@{ds}@{g}@nholm", int((t.p_holm < 0.05).sum()))
        m(f"prim@{ds}@{g}@nsign", int((t.excludes_zero & t.same_sign_in_seeds).sum()))
        m(f"prim@{ds}@{g}@nflip", int((t.excludes_zero & ~t.same_sign_in_seeds).sum()))
    t = pf[(pf.dataset == ds) & (pf.group == "id-test")]
    m(f"holm@max@id-test@{ds}", pstr(t.p_holm.max()))
    m(f"holm@min@id-test@{ds}", pstr(t.p_holm.min()))
m("prim@all@nflip", int((pf.excludes_zero & ~pf.same_sign_in_seeds).sum()))
m("prim@all@nexcl", int(pf.excludes_zero.sum()))
m("prim@all@nholm", int((pf.p_holm < 0.05).sum()))

# ------------------------------------------------------------------ 6c. derived quantities that the text quotes
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}


def word(n):
    return WORD.get(int(n), str(int(n)))


m("prim@all@nflipword", word(int(mac["prim@all@nflip"])))


def E(name):
    return float(C.loc[name].estimate)


def cvk(ds, model, es, frac="1"):
    return (ds, "curve", frac, model, f"f{frac}", es)


for ds in DS:
    m(f"prov@{ds}@train@perclass", thousands(prov[ds]["train_per_class"][0]) if ds in prov else "")
    m(f"n@{ds}@train@f0.01@perclass", int(round(0.01 * len(LAB[f"{ds}__y__train"]) / len(LAB[f"{ds}__classes"]))))
    # the gap between the two test sets
    g1 = [con.loc[f"id-test@{mo}@{ds}@f1"] for mo in MODELS]
    m(f"gap@{ds}@f1@min", fx(min(r_["diff"] for r_ in g1), 1))
    m(f"gap@{ds}@f1@max", fx(max(r_["diff"] for r_ in g1), 1))
    m(f"gap@{ds}@f1@nincl", word(sum(r_.lo <= 0 <= r_.hi for r_ in g1)))
    m(f"gap@{ds}@f1@nexcl", word(sum(not (r_.lo <= 0 <= r_.hi) for r_ in g1)))
    ga = [con.loc[f"id-test@{mo}@{ds}@f{fr}"] for mo in MODELS for fr in FRACS]
    m(f"gap@{ds}@all@min", fx(min(r_["diff"] for r_ in ga), 1))
    m(f"gap@{ds}@all@max", fx(max(r_["diff"] for r_ in ga), 1))
    m(f"gap@{ds}@all@nexcl", word(sum(not (r_.lo <= 0 <= r_.hi) for r_ in ga)) if sum(not (r_.lo <= 0 <= r_.hi) for r_ in ga) <= 12 else str(sum(not (r_.lo <= 0 <= r_.hi) for r_ in ga)))
    m(f"gap@{ds}@all@npos", str(sum(r_.lo > 0 for r_ in ga)))
    g001 = [con.loc[f"id-test@{mo}@{ds}@f0.01"]["diff"] for mo in MODELS]
    m(f"gap@{ds}@f0.01@min", fx(min(g001), 1))
    m(f"gap@{ds}@f0.01@max", fx(max(g001), 1))
    gk = [con.loc[f"id-test@kNN@k={k}@{ds}@f1"]["diff"] if k != sel[ds]["kNN"]["k"] else con.loc[f"id-test@kNN@{ds}@f1"]["diff"] for k in KS]
    m(f"gap@{ds}@k@min", fx(min(gk), 1))
    m(f"gap@{ds}@k@max", fx(max(gk), 1))
    for k in KS:
        if k != sel[ds]["kNN"]["k"]:
            m(f"gap@{ds}@k={k}", fx(con.loc[f"id-test@kNN@k={k}@{ds}@f1"]["diff"], 1))
    rr = [rat.loc[f"test/id@{mo}@{ds}@f1"].ratio for mo in MODELS]
    m(f"ratio@{ds}@f1@min", f"{min(rr):.1f}")
    m(f"ratio@{ds}@f1@max", f"{max(rr):.1f}")
    e5 = [con.loc[f"split-gap{src}@{mo}@{ds}"] for src in "PT" for mo in MODELS]
    m(f"e5@{ds}@min", fx(min(r_["diff"] for r_ in e5), 1))
    m(f"e5@{ds}@max", fx(max(r_["diff"] for r_ in e5), 1))
    m(f"e5@{ds}@nincl", word(sum(r_.lo <= 0 <= r_.hi for r_ in e5)))
    # learning curves
    for mo in MODELS:
        for es in ("test", "id"):
            m(f"gain@{ds}@{mo}@{es}", fx(E(cvk(ds, mo, es, "1")) - E(cvk(ds, mo, es, "0.01")), 1))
    for es in ("test", "id"):
        lead = [E(cvk(ds, "CNN", es, fr)) - max(E(cvk(ds, mo, es, fr)) for mo in MODELS if mo != "CNN") for fr in FRACS]
        m(f"cnnlead@{ds}@{es}@min", fx(min(lead), 1))
        m(f"cnnlead@{ds}@{es}@max", fx(max(lead), 1))
    sdv = summ[(summ.dataset == ds) & (summ.experiment == "curve") & summ.model.isin(MODELS) & summ.evalset.isin(["test", "id"])]
    m(f"sdmax@{ds}@f0.01", f"{100 * sdv[sdv.fraction == '0.01'].accuracy_std.max():.1f}")
    m(f"sdmax@{ds}@upper", f"{100 * sdv[sdv.fraction != '0.01'].accuracy_std.max():.1f}")
    rt = [abs(con.loc[f"retuned-fixed@MLP@{ds}@test@f{fr}"]["diff"]) for fr in ("0.1", "0.25")]
    m(f"retune@{ds}@MLP@maxabs@upper", f"{max(rt):.1f}")
    # E2: ranges of the losses at the highest severity
    for kind, levels in CORR.items():
        ls_ = [con.loc[f"loss@{mo}@{ds}@test@{kind}@{levels[-1]}"]["diff"] for mo in MODELS]
        m(f"lossmin@{ds}@{kind}@{levels[-1]}", fx(min(ls_), 1))
        m(f"lossmax@{ds}@{kind}@{levels[-1]}", fx(max(ls_), 1))
    for mo in MODELS:
        ld = [con.loc[f"lossdiff-split@{mo}@{ds}@{kind}@{lev}"] for kind, levels in CORR.items() for lev in levels]
        m(f"lossdiff@{ds}@{mo}@npos", word(sum(r_.lo > 0 for r_ in ld)))
        m(f"lossdiff@{ds}@{mo}@nneg", word(sum(r_.hi < 0 for r_ in ld)))
        m(f"lossdiff@{ds}@{mo}@max", fx(max(r_["diff"] for r_ in ld), 1))
        m(f"lossdiff@{ds}@{mo}@min", fx(min(r_["diff"] for r_ in ld), 1))
    # E3: gains, what remains, and the price on clean images
    for kind, lev in TRAINTEST:
        gn = [con.loc[f"tt-to@{mo}@{ds}@test@{kind}@{lev}"]["diff"] for mo in MODELS]
        rs = [con.loc[f"clean-tt@{mo}@{ds}@test@{kind}@{lev}"]["diff"] for mo in MODELS]
        m(f"ttgain@{ds}@{kind}@min", fx(min(gn), 1))
        m(f"ttgain@{ds}@{kind}@max", fx(max(gn), 1))
        m(f"ttrest@{ds}@{kind}@min", fx(min(rs), 1))
        m(f"ttrest@{ds}@{kind}@max", fx(max(rs), 1))
    tc = [-con.loc[f"ttclean-clean@{mo}@{ds}@test@{kind}@{lev}"]["diff"] for kind, lev in TRAINTEST for mo in MODELS]
    m(f"ttclean@{ds}@min", fx(min(tc), 1))
    m(f"ttclean@{ds}@max", fx(max(tc), 1))
    # E4
    ksel_ = sel[ds]["kNN"]["k"]
    for es in ("test", "id"):
        accs = {k: E(cvk(ds, "kNN" if k == ksel_ else f"kNN@k={k}", es)) for k in KS}
        m(f"kbest@{ds}@{es}", max(accs, key=accs.get))
        m(f"kbest@{ds}@{es}@gap", f"{max(accs.values()) - accs[ksel_]:.1f}")
    m(f"kbest@{ds}@maxgap", f"{max(float(mac[f'kbest@{ds}@{es}@gap']) for es in ('test', 'id')):.1f}")
    for kind, lev in (("pixelmask", "0.5"), ("patch", "16"), ("gaussian", "0.5")):
        kl = [con.loc[f"loss@kNN@{ds}@test@{kind}@{lev}" if k == ksel_ else f"loss@kNN@k={k}@{ds}@test@{kind}@{lev}"]["diff"] for k in KS]
        m(f"kloss@{ds}@{kind}@{lev}@min", fx(min(kl), 1))
        m(f"kloss@{ds}@{kind}@{lev}@max", fx(max(kl), 1))
    dsel_ = len(sel[ds]["MLP"]["hidden"])
    dd = []
    for kind in ("patch", "pixelmask"):
        for lev in CORR[kind]:
            ref_ = con.loc[f"loss@MLP@{ds}@test@{kind}@{lev}"]["diff"]
            dd += [abs(con.loc[f"loss@MLP-d{dep}@{ds}@test@{kind}@{lev}"]["diff"] - ref_) for dep in (1, 2, 3) if dep != dsel_]
    m(f"depth@{ds}@erase@maxdiff", f"{max(dd):.1f}")
    dc = [abs(con.loc[f"depth{dep}-selected@{ds}@{es}"]["diff"]) for dep in (1, 2, 3) if dep != dsel_ for es in ("test", "id")]
    m(f"depth@{ds}@clean@maxdiff", f"{max(dc):.2f}")

# ------------------------------------------------------------------ 7. tables
def tab(name, lines):
    with open(os.path.join(B_MS, f"table_{name}.tex"), "w") as fh:
        fh.write("% generated by code/img_report.py; do not edit by hand\n" + "\n".join(lines) + "\n")


def M(name):
    assert name in mac, f"macro {name} is not defined"
    return mac[name]


def ci(name):
    return f"{M(name)} [{M(name + '@lo')}, {M(name + '@hi')}]"


def bci(name):
    return f"{M('b@' + name + '@d')} [{M('b@' + name + '@lo')}, {M('b@' + name + '@hi')}]"


def rci(name):
    return f"{M('r@' + name + '@v')} [{M('r@' + name + '@lo')}, {M('r@' + name + '@hi')}]"


def block(ds, first, ncols):
    """Dataset label in the first column of the first row of a block."""
    return DSNAME[ds] if first else ""


# design
rows_ = [("Classes", "n@{ds}@classes", None), ("Official training split", "prov@{ds}@official@train", None), ("Official test split", "n@{ds}@test", "n@{ds}@test@perclass"),
         ("Training set", "n@{ds}@train", "n@{ds}@train@perclass"), ("Validation set", "n@{ds}@val", "n@{ds}@val@perclass"),
         ("In-distribution test set", "n@{ds}@id", "n@{ds}@id@perclass"), ("Stress subset of each test set", "n@{ds}@stress_test", "n@{ds}@stress@perclass"),
         ("E5, training images per source and fold", "n@{ds}@split@train", "n@{ds}@split@train@perclass"),
         ("E5, validation images per source and fold", "n@{ds}@split@val", "n@{ds}@split@val@perclass"),
         ("E5, images of one fold of the official test split", "n@{ds}@fold", None)]
lines = ["\\begin{tabular}{l" + "r" * len(DS) + "}", "\\toprule", "Image set & " + " & ".join(DSNAME[d_] + ("-Balanced" if d_ == "emnist" else "") for d_ in DS) + " \\\\", "\\midrule"]
for lab, a_, b_ in rows_:
    vals = []
    for ds in DS:
        if a_.format(ds=ds) not in mac:
            vals.append("")
            continue
        v = M(a_.format(ds=ds))
        vals.append(v + (f" ({M(b_.format(ds=ds))})" if b_ else ""))
    lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
tab("design", lines)

# models: grid, selected configuration, validation accuracy, cost
GRIDTXT = {"NC": "none", "LR": "$C\\in\\{0.001, 0.003, 0.01, 0.03, 0.1, 0.3\\}$", "kNN": "$k\\in\\{1, 3, 5, 7, 11, 21\\}$",
           "MLP": "1 or 2 layers of 128, 256 or 512", "CNN": "one architecture"}
lines = ["\\begin{tabular}{ll" + "lrr" * len(DS) + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSNAME[d_]}}}" for d_ in DS) + " \\\\",
         "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(DS))),
         "Model & Grid & " + " & ".join("selected & val. & CPU s" for _ in DS) + " \\\\", "\\midrule"]
for model in MODELS:
    vals = []
    for ds in DS:
        if model in ("LR", "kNN", "MLP"):
            vals += [M(f"sel@{ds}@{model}"), M(f"val@{ds}@{model}")]
        else:
            vals += ["", ""]
        vals.append(M(f"cpu@{ds}@{model}@f1") if model != "kNN" else "")
    lines.append(f"{SHOW[model]} & {GRIDTXT[model]} & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
tab("models", lines)

# reference accuracy on both test sets
lines = ["\\begin{tabular}{llrrrr}", "\\toprule", "Data & Model & In-distribution test set & Official test split & Difference & Error ratio \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        lines.append(f"{block(ds, i == 0, 6)} & {SHOW[model]} & {ci(f'acc@{ds}@{model}@id@f1')} & {ci(f'acc@{ds}@{model}@test@f1')} & "
                     f"{bci(f'id-test@{model}@{ds}@f1')} & {rci(f'test/id@{model}@{ds}@f1')} \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("reference", lines)

# learning curves
lines = ["\\begin{tabular}{lllrrrrr}", "\\toprule", "Data & Test set & Model & " + " & ".join(f"{fr_pct(f)}\\,\\%" for f in FRACS) + " \\\\", "\\midrule"]
for ds in DS:
    for j, (es, esname) in enumerate((("id", "In-distribution"), ("test", "Official"))):
        for i, model in enumerate(MODELS):
            vals = []
            for fr in FRACS:
                sd = M(f"sd@{ds}@{model}@{es}@f{fr}")
                det = fr == "1" and model in ("NC", "LR", "kNN")
                vals.append(M(f"acc@{ds}@{model}@{es}@f{fr}") + ("" if det else f" ({sd})"))
            lines.append(f"{block(ds, i == 0 and j == 0, 8)} & {esname if i == 0 else ''} & {SHOW[model]} & " + " & ".join(vals) + " \\\\")
        if j == 0:
            lines.append("\\cmidrule(l){2-8}")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("curves", lines)

# test-only corruption, two highest severities, official stress subset
SHOWN = [("gaussian", "0.3"), ("gaussian", "0.5"), ("saltpepper", "0.2"), ("saltpepper", "0.3"), ("patch", "12"), ("patch", "16"), ("pixelmask", "0.5"), ("pixelmask", "0.75")]
lines = ["\\begin{tabular}{llrrrrrrrrr}", "\\toprule",
         " & & & \\multicolumn{2}{c}{Gaussian, $\\sigma$} & \\multicolumn{2}{c}{Salt and pepper, $p$} & \\multicolumn{2}{c}{Patch, $s$} & \\multicolumn{2}{c}{Pixel mask, $m$} \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
         "Data & Model & Clean & " + " & ".join(lev for _, lev in SHOWN) + " \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        lines.append(f"{block(ds, i == 0, 11)} & {SHOW[model]} & {M(f'st@{ds}@{model}@test@clean')} & "
                     + " & ".join(M(f"st@{ds}@{model}@test@{k_}@{lev}") for k_, lev in SHOWN) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("stress", lines)

# test-only corruption, every severity, both stress subsets (appendix)
for st, stname in (("test", "official"), ("id", "id")):
    lines = ["\\begin{tabular}{ll" + "r" * (5 * len(DS)) + "}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{DSNAME[d_]}}}" for d_ in DS) + " \\\\",
             "".join(f"\\cmidrule(lr){{{3 + 5 * i}-{7 + 5 * i}}}" for i in range(len(DS))),
             "Corruption & Level & " + " & ".join(" & ".join(SHOW[m_] for m_ in MODELS) for _ in DS) + " \\\\", "\\midrule",
             "None & & " + " & ".join(M(f"st@{ds}@{model}@{st}@clean") for ds in DS for model in MODELS) + " \\\\"]
    for kind, levels in CORR.items():
        lines.append("\\midrule")
        for i, lev in enumerate(levels):
            lines.append(f"{CNAME[kind] if i == 0 else ''} & ${CSYM[kind]}={lev}$ & "
                         + " & ".join(M(f"st@{ds}@{model}@{st}@{kind}@{lev}") for ds in DS for model in MODELS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tab(f"stress_full_{stname}", lines)

# test-only against train-and-test
lines = ["\\begin{tabular}{ll" + "rrr" * len(TRAINTEST) + "}", "\\toprule",
         " & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{CNAME[k_]}, ${CSYM[k_]}={lev}$}}" for k_, lev in TRAINTEST) + " \\\\",
         "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(TRAINTEST))),
         "Data & Model & " + " & ".join("test only & retrained & change" for _ in TRAINTEST) + " \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        vals = []
        for kind, lev in TRAINTEST:
            vals += [M(f"st@{ds}@{model}@test@{kind}@{lev}"), M(f"tt@{ds}@{model}@test@{kind}@{lev}"), bci(f"tt-to@{model}@{ds}@test@{kind}@{lev}")]
        lines.append(f"{block(ds, i == 0, 11)} & {SHOW[model]} & " + " & ".join(vals) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("traintest", lines)

# control of E3 (round 1 of the review, R3): configurations re-tuned on the corrupted validation images (appendix)
RTN = {"kNN": lambda c: f"$k={c['k']}$", "LR": lambda c: f"$C={c['C']:g}$", "MLP": lambda c: "(" + ", ".join(str(h) for h in c["hidden"]) + ")"}
for ds in DS:
    rt_ = pd.read_csv(os.path.join(B_RES, f"retune_traintest_{ds}.csv"))
    rt_ = rt_[rt_.selected == 1]
    for kind, lev in TRAINTEST:
        for mo in ("kNN", "LR", "MLP"):
            r2 = rt_[(rt_.corruption == kind) & (rt_.level.map(lambda v: f"{v:g}") == lev) & (rt_.model == mo)].sort_values("seed")
            m(f"ttrsel@{ds}@{mo}@{kind}@{lev}", ", ".join(RTN[mo](json.loads(c_)) for c_ in r2.config))
lines = ["\\begin{tabular}{lll" + "rrr" * len(TRAINTEST) + "}", "\\toprule",
         " & & & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{CNAME[k_]}, ${CSYM[k_]}={lev}$}}" for k_, lev in TRAINTEST) + " \\\\",
         "".join(f"\\cmidrule(lr){{{4 + 3 * i}-{6 + 3 * i}}}" for i in range(len(TRAINTEST))),
         "Data & Model & & " + " & ".join("clean config. & re-tuned & change" for _ in TRAINTEST) + " \\\\", "\\midrule"]
for ds in DS:
    first = True
    for mo in ("kNN", "LR", "MLP"):
        vals = []
        for kind, lev in TRAINTEST:
            n_ = f"ttretuned-tt@{mo}@{ds}@test@{kind}@{lev}"
            vals += [M(f"tt@{ds}@{mo}@test@{kind}@{lev}"), M(f"ttr@{ds}@{mo}@retuned@test@{kind}@{lev}"),
                     "same in every seed" if all(con.loc[n_][c_] == 0 for c_ in ("diff", "lo", "hi")) else bci(n_)]
        lines.append(f"{block(ds, first, 12)} & {SHOW[mo]} & accuracy & " + " & ".join(vals) + " \\\\")
        first = False
        lines.append(" & & selected & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{M(f'ttrsel@{ds}@{mo}@{kind}@{lev}')}}}" for kind, lev in TRAINTEST) + " \\\\")
    for k_ in (1, 3, 5, 7, 11, 21):
        lines.append(f" & $k$NN & $k={k_}$ & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{M(f'ttr@{ds}@kNN@k={k_}@test@{kind}@{lev}')}}}" for kind, lev in TRAINTEST) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("ttretune", lines)
# the largest loss of kNN under additive noise, every severity and both datasets (round 4 of the review)
m("knnnoise@maxloss", fx(max(con.loc[f"loss@kNN@{ds}@test@{k_}@{lev}"]["diff"] for ds in DS for k_ in ("gaussian", "saltpepper") for lev in CORR[k_]), 1))
m("ttretune@maxabs@erase", fx(max(abs(con.loc[f"ttretuned-tt@{mo}@{ds}@test@{k_}@{lev}"]["diff"]) for ds in DS for mo in ("kNN", "LR", "MLP")
                                  for k_, lev in TRAINTEST if k_ != "gaussian"), 1))

# E5: the cross-split experiment
lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
         " & & \\multicolumn{3}{c}{Trained on the training split (P)} & \\multicolumn{3}{c}{Trained on the official test split (T)} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Data & Model & on P & on T & P $-$ T & on T & on P & T $-$ P \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        lines.append(f"{block(ds, i == 0, 8)} & {SHOW[model]} & {M(f'sp@{ds}@{model}@P@id')} & {M(f'sp@{ds}@{model}@P@test')} & {bci(f'split-gapP@{model}@{ds}')} & "
                     f"{M(f'sp@{ds}@{model}@T@test')} & {M(f'sp@{ds}@{model}@T@id')} & {bci(f'split-gapT@{model}@{ds}')} \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("split", lines)


# how different are the two splits
def auc_ci(k_):
    return f"{M(k_ + '@auc')} [{M(k_ + '@lo')}, {M(k_ + '@hi')}]"


K_MAIN = 8
rows_ = [("\\multicolumn{%d}{l}{\\emph{Domain classifier, area under the ROC curve (0.5: no difference)}}" % (1 + len(DS)), None),
         ("Official test split against training set, CNN", lambda ds: auc_ci(f"dom@{ds}@test@CNN")),
         ("Official test split against training set, LR on pixels", lambda ds: auc_ci(f"dom@{ds}@test@LR")),
         ("In-distribution test set against training set, CNN", lambda ds: auc_ci(f"dom@{ds}@id@CNN")),
         ("In-distribution test set against training set, LR on pixels", lambda ds: auc_ci(f"dom@{ds}@id@LR")),
         ("Whole official test split against training set, CNN", lambda ds: auc_ci(f"dom@{ds}@testall@CNN")),
         ("Eight image descriptors, LR, official test split", lambda ds: auc_ci(f"desc@{ds}@test@all")),
         ("Eight image descriptors, LR, in-distribution test set", lambda ds: auc_ci(f"desc@{ds}@id@all")),
         ("\\multicolumn{%d}{l}{\\emph{Images far from the reference set (\\%%; 5 expected)}}" % (1 + len(DS)), None),
         ("Official test images, reference: training set", lambda ds: M(f"nov@{ds}@fwd@far")),
         ("In-distribution test images, reference: official test split", lambda ds: M(f"nov@{ds}@rev@far")),
         ("\\multicolumn{%d}{l}{\\emph{Shares of the glyph variants, distance to the training images ($K=%d$)}}" % (1 + len(DS), K_MAIN), None),
         ("In-distribution test set", lambda ds: M(f"var@{ds}@K{K_MAIN}@tvid")),
         ("Official test split, at the size of the in-distribution test set", lambda ds: M(f"var@{ds}@K{K_MAIN}@tvtestid")),
         ("Official test split", lambda ds: M(f"var@{ds}@K{K_MAIN}@tvtest"))]
lines = ["\\begin{tabular}{l" + "r" * len(DS) + "}", "\\toprule", "Diagnostic & " + " & ".join(DSNAME[d_] for d_ in DS) + " \\\\", "\\midrule"]
for i, (lab, fn) in enumerate(rows_):
    if fn is None:
        if i:
            lines.append("\\midrule")
        lines.append(lab + " \\\\")
    else:
        lines.append(f"{lab} & " + " & ".join(fn(ds) for ds in DS) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
tab("shift", lines)

# the gap and the part that each description of the images accounts for
lines = ["\\begin{tabular}{llr" + "r" * (2 + len(VK)) + "}", "\\toprule",
         " & & & \\multicolumn{%d}{c}{Part of the gap that goes with} \\\\" % (2 + len(VK)), "\\cmidrule(lr){4-%d}" % (5 + len(VK)),
         "Data & Model & Gap & distance & domain score & " + " & ".join(f"variants, $K={K}$" for K in VK) + " \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        lines.append(f"{block(ds, i == 0, 9)} & {SHOW[model]} & {M(f'b@id-test@{model}@{ds}@f1@d')} & {M(f'dist@{ds}@{model}@expl')} & {M(f'sc@{ds}@{model}@expl')} & "
                     + " & ".join(f"{M(f'varg@{ds}@K{K}@{model}@expl')} [{M(f'varg@{ds}@K{K}@{model}@lo')}, {M(f'varg@{ds}@K{K}@{model}@hi')}]" for K in VK) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("gapparts", lines)

# sensitivity of the variant standardisation to the k-means initialisation (round 1 of the review, R7; appendix)
vinit = pd.read_csv(os.path.join(B_RES, "variants_init.csv"))
for (ds, K, model), g_ in vinit.groupby(["dataset", "K", "model"]):
    m(f"varinit@{ds}@K{K}@{model}@min", fx(g_.gap_explained_by_variants.min(), 1 if abs(g_.gap_explained_by_variants).max() >= 0.995 else 2))
    m(f"varinit@{ds}@K{K}@{model}@max", fx(g_.gap_explained_by_variants.max(), 1 if abs(g_.gap_explained_by_variants).max() >= 0.995 else 2))
    m(f"varinit@{ds}@K{K}@{model}@n", g_.init.nunique())
lines = ["\\begin{tabular}{ll" + "r" * len(VK) + "}", "\\toprule", " & & \\multicolumn{%d}{c}{Part of the gap explained, smallest to largest over %s initialisations} \\\\" % (len(VK), word(int(vinit.init.nunique()))),
         "\\cmidrule(l){3-%d}" % (2 + len(VK)), "Data & Model & " + " & ".join(f"$K={K}$" for K in VK) + " \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(MODELS):
        lines.append(f"{block(ds, i == 0, len(VK) + 2)} & {SHOW[model]} & " + " & ".join(f"{M(f'varinit@{ds}@K{K}@{model}@min')} to {M(f'varinit@{ds}@K{K}@{model}@max')}" for K in VK) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("varinit", lines)

# the neighbours of kNN under corruption
NBROWS = [("to", "clean", None, "Clean"), ("to", "gaussian", "0.5", "Gaussian noise, $\\sigma=0.5$"), ("to", "saltpepper", "0.3", "Salt and pepper, $p=0.3$"),
          ("to", "patch", "16", "Patch occlusion, $s=16$"), ("to", "pixelmask", "0.5", "Pixel masking, $m=0.5$"), ("to", "pixelmask", "0.75", "Pixel masking, $m=0.75$"),
          ("tt", "gaussian", "0.5", "Gaussian noise, $\\sigma=0.5$"), ("tt", "patch", "16", "Patch occlusion, $s=16$"), ("tt", "pixelmask", "0.5", "Pixel masking, $m=0.5$"),
          ("tc", "gaussian", "0.5", "Gaussian noise, $\\sigma=0.5$")]
SETNAME = {"to": "Test only", "tt": "Training and test", "tc": "Training only"}
lines = ["\\begin{tabular}{lllrrrrrrr}", "\\toprule",
         "Data & Corrupted & Corruption & Acc. & Kept & $\\rho$ & True & Ink, query & Ink, neighbour & Top class \\\\", "\\midrule"]
for ds in DS:
    prev = None
    for i, (sk, kind, lev, lab) in enumerate(NBROWS):
        k_ = f"nb@{ds}@{sk}@{kind}" + ("" if lev is None else f"@{lev}")
        if k_ + "@acc" not in mac:
            continue
        lines.append(f"{block(ds, i == 0, 10)} & {SETNAME[sk] if sk != prev else ''} & {lab} & {M(k_ + '@acc')} & {M(k_ + '@kept')} & {M(k_ + '@rho')} & {M(k_ + '@true')} & "
                     f"{M(k_ + '@qink')} & {M(k_ + '@nnink')} & {M(k_ + '@top')} \\\\")
        prev = sk
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("neighbours", lines)

# ablation of k
lines = ["\\begin{tabular}{lll" + "r" * len(KS) + "}", "\\toprule", "Data & Training set & Test set & " + " & ".join(f"$k={k}$" for k in KS) + " \\\\", "\\midrule"]
for ds in DS:
    first = True
    for fr in ("0.01", "1"):
        for es, esname in (("id", "In-distribution"), ("test", "Official")):
            lines.append(f"{block(ds, first, 9)} & {fr_pct(fr)}\\,\\% & {esname} & " + " & ".join(M(f"acc@{ds}@kNN@k={k}@{es}@f{fr}") for k in KS) + " \\\\")
            first = False
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("knn_k", lines)

# MLP depth
DEPCOLS = [("id", "In-distr."), ("test", "Official"), ("test@gaussian@0.5", "$\\sigma=0.5$"), ("test@patch@16", "$s=16$"), ("test@pixelmask@0.5", "$m=0.5$")]
lines = ["\\begin{tabular}{llrrrrr}", "\\toprule", " & & \\multicolumn{2}{c}{Clean test sets} & \\multicolumn{3}{c}{Test-only corruption} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
         "Data & Hidden layers & " + " & ".join(lab for _, lab in DEPCOLS) + " \\\\", "\\midrule"]
for ds in DS:
    width = sel[ds]["MLP"]["hidden"][0]
    for i, dep in enumerate((1, 2, 3)):
        lines.append(f"{block(ds, i == 0, 7)} & {dep} $\\times$ {width} & " + " & ".join(M(f"dep@{ds}@{dep}@{c_}") for c_, _ in DEPCOLS) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("depth", lines)

# gains of re-tuning at every training fraction (official test split)
lines = ["\\begin{tabular}{llrrrr}", "\\toprule", "Data & Model & " + " & ".join(f"{fr_pct(f)}\\,\\%" for f in FRACS[:-1]) + " \\\\", "\\midrule"]
for ds in DS:
    for i, model in enumerate(("LR", "kNN", "MLP")):
        same_ = lambda n_: all(con.loc[n_][c_] == 0 for c_ in ("diff", "lo", "hi"))  # noqa: E731  the fixed configuration was selected in every seed
        lines.append(f"{block(ds, i == 0, 6)} & {SHOW[model]} & " + " & ".join("same in every seed" if same_(f"retuned-fixed@{model}@{ds}@test@f{fr}")
                                                                              else bci(f"retuned-fixed@{model}@{ds}@test@f{fr}") for fr in FRACS[:-1]) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("retune", lines)

# image descriptors (appendix)
DROWS = [("ink", "Mean intensity"), ("bright", "Share of bright pixels"), ("soft", "Share of soft pixels"), ("frame", "Intensity of the frame"),
         ("height", "Height of the bounding box"), ("width", "Width of the bounding box"), ("grad", "Difference between neighbouring pixels"),
         ("comp", "Connected components"), ("all", "All eight, logistic regression")]
lines = ["\\begin{tabular}{l" + "rrr" * len(DS) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSNAME[d_]}}}" for d_ in DS) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(DS))),
         "Descriptor & " + " & ".join("diff. & AUC, official & AUC, control" for _ in DS) + " \\\\", "\\midrule"]
for k_, lab in DROWS:
    vals = []
    for ds in DS:
        vals += [M(f"desc@{ds}@test@{k_}@smd") if k_ != "all" else "", auc_ci(f"desc@{ds}@test@{k_}"), M(f"desc@{ds}@id@{k_}@auc")]
    if k_ == "all":
        lines.append("\\midrule")
    lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
tab("descriptors", lines)

# recall per class on both test sets, KMNIST (appendix)
if "kmnist" in DS:
    lines = ["\\begin{tabular}{l" + "rrr" * len(MODELS) + "}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{SHOW[m_]}}}" for m_ in MODELS) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(MODELS))),
             "Class & " + " & ".join("ID & off. & diff." for _ in MODELS) + " \\\\", "\\midrule"]
    for c_ in KMNIST_NAMES:
        lines.append(f"\\emph{{{c_}}} & " + " & ".join(f"{M(f'pc@kmnist@{m_}@{c_}@id')} & {M(f'pc@kmnist@{m_}@{c_}@test')} & {M(f'pc@kmnist@{m_}@{c_}@gap')}" for m_ in MODELS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tab("perclass", lines)

# the residual network with its batch-normalisation statistics re-estimated on the corrupted images (seed 0; R2 of the review)
for ds in DS:
    fbn = os.path.join(B_RES, f"strong_bn_{ds}.csv")
    bn_ = pd.read_csv(fbn)
    m(f"bn@{ds}@agree", fx(100 * bn_.agreement_official_test.iloc[0], 1))
    m(f"bn@{ds}@agreestress", fx(100 * bn_.agreement_with_stored.min(), 1))
    for r_ in bn_.itertuples():
        key = r_.set.replace("_", "@") if r_.set != "clean" else "clean"
        m(f"bn@{ds}@{key}@std", fx(r_.acc_standard, 1))
        m(f"bn@{ds}@{key}@adapted", fx(r_.acc_adapted, 1))
        m(f"bn@{ds}@{key}@gain", fx(r_.acc_adapted - r_.acc_standard, 1))
    cl_ = bn_.set_index("set").loc["clean", "acc_standard"]
    sh_ = [(r_.acc_adapted - r_.acc_standard) / (cl_ - r_.acc_standard) for r_ in bn_.itertuples() if r_.set in ("gaussian_0.5", "pixelmask_0.5")]
    m(f"bn@{ds}@sharemin", fx(100 * min(sh_), 0))
    m(f"bn@{ds}@sharemax", fx(100 * max(sh_), 0))

# the residual network next to the CNN (appendix)
RCOLS = [("id", None, "ID test"), ("test", None, "Official"), ("st", "clean", "Clean"), ("st", "gaussian@0.5", "$\\sigma=0.5$"), ("st", "saltpepper@0.3", "$p=0.3$"), ("st", "patch@16", "$s=16$"),
         ("st", "pixelmask@0.5", "$m=0.5$")]
lines = ["\\begin{tabular}{llrrrrrrr}", "\\toprule", " & & \\multicolumn{2}{c}{Clean test sets} & \\multicolumn{5}{c}{Official stress subset: clean and under test-only corruption} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}", "Data & Model & " + " & ".join(c_[2] for c_ in RCOLS) + " \\\\", "\\midrule"]
for ds in DS:
    for i, mo in enumerate(("CNN", "ResNet")):
        vals = [M(f"acc@{ds}@{mo}@{a_}@f1") if a_ != "st" else M(f"st@{ds}@{mo}@test@{b_}") for a_, b_, _ in RCOLS]
        lines.append(f"{block(ds, i == 0, 9)} & {'Residual network' if mo == 'ResNet' else SHOW[mo]} & " + " & ".join(vals) + " \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("strong", lines)

# the primary family (appendix)
lines = ["\\begin{tabular}{ll" + "r" * 4 + "}", "\\toprule", "Data & Group of contrasts & Contrasts & Interval excludes zero & Adjusted $p<0.05$ & Same sign in every seed \\\\", "\\midrule"]
for ds in DS:
    for i, (g, lab) in enumerate(GROUPS):
        lines.append(f"{block(ds, i == 0, 6)} & {lab} & {M(f'prim@{ds}@{g}@n')} & {M(f'prim@{ds}@{g}@nexcl')} & {M(f'prim@{ds}@{g}@nholm')} & {M(f'prim@{ds}@{g}@nsign')} \\\\")
    lines.append("\\midrule" if ds != DS[-1] else "\\bottomrule")
lines.append("\\end{tabular}")
tab("primary", lines)

TABLES = ["design", "models", "reference", "curves", "stress", "stress_full_official", "stress_full_id", "traintest", "split", "shift", "gapparts", "neighbours", "knn_k",
          "depth", "retune", "descriptors", "strong", "primary", "varinit", "ttretune"] + (["perclass"] if "kmnist" in DS else [])
for t_ in TABLES:
    assert os.path.getmtime(os.path.join(B_MS, f"table_{t_}.tex")) >= T_START - 1, t_

# ------------------------------------------------------------------ 8. statements of the text that the numbers must support
CHK = []


def claim(ok, what):
    if not bool(ok):
        CHK.append(what)


exec(open(os.path.join(HERE, "img_claims.py")).read()) if os.path.exists(os.path.join(HERE, "img_claims.py")) else None
if CHK:
    print("STATEMENTS NOT SUPPORTED BY THE NUMBERS:")
    for c_ in CHK:
        print("  -", c_)
assert not CHK or PARTIAL_OK, f"{len(CHK)} statements of the text are not supported"
assert not PARTIAL or PARTIAL_OK, f"datasets without complete results: {PARTIAL}"
if PARTIAL:
    print("DRAFT: datasets without complete results:", PARTIAL)

# ------------------------------------------------------------------ 9. write the macros
hdr = ["% generated by code/img_report.py from results/*; do not edit by hand",
       "% a result macro that is not defined stops the compilation instead of printing nothing",
       ("\\newcommand{\\Bget}[1]{\\ifcsname #1\\endcsname\\csname #1\\endcsname\\else"
        "\\PackageError{results}{Undefined result macro #1}{Rerun code/img_report.py}\\fi}") if not PARTIAL else
       "\\newcommand{\\Bget}[1]{\\ifcsname #1\\endcsname\\csname #1\\endcsname\\else\\textbf{??}\\fi}  % DRAFT with one dataset: undefined macros print ??",
       "\\newcommand{\\Bx}[1]{\\Bget{#1}}",
       "\\newcommand{\\Bacc}[3]{\\Bget{acc@#1@#2@#3@f1}}",
       "\\newcommand{\\Bcur}[4]{\\Bget{acc@#1@#2@#3@f#4}}",
       "\\newcommand{\\Bst}[4]{\\Bget{st@#1@#2@#3@#4}}",
       "\\newcommand{\\Btt}[4]{\\Bget{tt@#1@#2@#3@#4}}",
       "\\newcommand{\\Bd}[1]{\\Bget{b@#1@d}}",
       "\\newcommand{\\BCI}[1]{\\Bget{b@#1@d} [\\Bget{b@#1@lo}, \\Bget{b@#1@hi}]}",
       "\\newcommand{\\Bint}[1]{[\\Bget{b@#1@lo}, \\Bget{b@#1@hi}]}",
       "\\newcommand{\\BCIn}[1]{\\Bget{b@#1@nd} [\\Bget{b@#1@nlo}, \\Bget{b@#1@nhi}]}",
       "\\newcommand{\\Bdn}[1]{\\Bget{b@#1@nd}}",
       "\\newcommand{\\BR}[1]{\\Bget{r@#1@v} [\\Bget{r@#1@lo}, \\Bget{r@#1@hi}]}",
       "\\newcommand{\\Bauc}[1]{\\Bget{#1@auc} [\\Bget{#1@lo}, \\Bget{#1@hi}]}",
       "\\newcommand{\\Bcell}[1]{\\Bget{#1} [\\Bget{#1@lo}, \\Bget{#1@hi}]}"]
with open(os.path.join(B_MS, "results_macros.tex"), "w") as fh:
    fh.write("\n".join(hdr + ["\\expandafter\\def\\csname %s\\endcsname{%s}" % (k_, v_) for k_, v_ in sorted(mac.items())]) + "\n")
print("macros:", len(mac), "| tables:", len(TABLES), "| datasets:", DS, "| statements checked:", globals().get("N_CLAIMS", 0), "| failed:", len(CHK))
