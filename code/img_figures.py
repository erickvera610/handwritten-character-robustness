"""Figures of Paper B (second version of the protocol).

    python code/img_figures.py        (after img_bootstrap.py, img_shift.py, img_variants.py and img_mechanisms.py)

Exec at the top level of a cell after the figure-style helpers of the authoring environment are loaded, or run
stand-alone: plain matplotlib settings with the same sizes are used then, so fonts and spacing can differ
slightly from the published figures. Writes figures/fig_*.png and copies them into manuscript/.
Figures: fig_examples (the corruptions), fig_curves (E1), fig_split (both test sets and E5), fig_variants (what
differs between the splits), fig_scores (official test images by domain score), fig_corruptions (E2),
fig_traintest (E3) and fig_mechanisms (the analyses behind E2 and E3).
"""
import os
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_data as ID  # noqa: E402

if "apply_figure_style" not in globals():
    def apply_figure_style(sizes=(9, 8, 7), **_):
        plt.rcParams.update({"font.size": sizes[0], "axes.labelsize": sizes[0], "axes.titlesize": sizes[0],
                             "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                             "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})

    def render_check(fig, **_):
        return {}

    def panel_letter(ax, letter, dx=-0.18, dy=1.02, **_):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
B_CACHE = os.path.join(W, ".cache", "paperB")
B_FIG = os.path.join(ROOT, "figures")
B_RES = os.path.join(ROOT, "results")
B_MS = os.path.join(ROOT, "manuscript")
os.makedirs(B_FIG, exist_ok=True)
apply_figure_style(sizes=(9, 8, 7))

cells = pd.read_csv(os.path.join(B_RES, "boot_cells.csv"), dtype={"fraction": str, "tag": str})
C = cells.set_index(["dataset", "experiment", "fraction", "model", "tag", "evalset"])
met = pd.read_csv(os.path.join(B_RES, "metrics.csv"), dtype={"tag": str})
DS = [d_ for d_ in ("kmnist", "emnist") if ((cells.dataset == d_) & (cells.experiment == "split")).any() and ((cells.dataset == d_) & (cells.experiment == "traintest")).any()]
DSNAME = {"kmnist": "KMNIST", "emnist": "EMNIST-Balanced"}
MODELS = ["NC", "LR", "kNN", "MLP", "CNN"]
LBL = {"NC": "NC", "LR": "LR", "kNN": "$k$NN", "MLP": "MLP", "CNN": "CNN"}
COL = {"NC": "#6B6B6B", "LR": "#0072B2", "kNN": "#D55E00", "MLP": "#009E73", "CNN": "#AA4499"}
MARK = {"NC": "o", "LR": "s", "kNN": "^", "MLP": "D", "CNN": "P"}
LS = {"NC": ":", "LR": "-", "kNN": "-", "MLP": "-", "CNN": "--"}
FRACS = ["0.01", "0.05", "0.1", "0.25", "1"]
CORR = {"gaussian": ["0.1", "0.2", "0.3", "0.5"], "saltpepper": ["0.05", "0.1", "0.2", "0.3"], "patch": ["4", "8", "12", "16"], "pixelmask": ["0.1", "0.25", "0.5", "0.75"]}
CAX = {"gaussian": "Gaussian noise, $\\sigma$", "saltpepper": "Salt and pepper, $p$", "patch": "Patch side, $s$ (pixels)", "pixelmask": "Masked pixels, $m$"}
CSHORT = {"gaussian": "Gaussian noise", "saltpepper": "Salt and pepper", "patch": "Patch occlusion", "pixelmask": "Pixel masking"}
CSYM = {"gaussian": "\\sigma", "saltpepper": "p", "patch": "s", "pixelmask": "m"}
TRAINTEST = [("gaussian", "0.5"), ("patch", "16"), ("pixelmask", "0.5")]
KMNIST_NAMES = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
data = {d_: ID.load(d_, DATA) for d_ in DS}


def cv(ds, model, es, frac="1"):
    return C.loc[(ds, "curve", frac, model, f"f{frac}", es)]


def save(fig, name, final_w, crops=False):
    path = os.path.join(B_FIG, name)
    fig.savefig(path)
    found = render_check(fig, final_width_in=final_w, min_pt=7)
    print(name, "layout check:", {k: v for k, v in found.items() if v} or "nothing found")
    plt.close(fig)
    shutil.copy(path, os.path.join(B_MS, name))
    return path


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)


# ---------------------------------------------------------------- Figure: the corruptions
# Methods: fig_examples.png
# 1. One image of the fixed stress subset of the official test split per dataset (KMNIST: the first image of the class "ki";
#    EMNIST-Balanced: the first image of the class "A").
# 2. The image is shown clean and under each of the four corruptions at its four severities, produced by the functions and
#    the random seed (0) that the experiments use.
EX_CLASS = {"kmnist": 1, "emnist": 10}
fig = plt.figure(figsize=(7.2, 3.1))
gs = fig.add_gridspec(4, 5 * len(DS) + (len(DS) - 1), width_ratios=sum([[1] * 5 + [0.45] for _ in DS], [])[:-1], wspace=0.06, hspace=0.42, left=0.13, right=0.995, top=0.88, bottom=0.01)
for di, ds in enumerate(DS):
    d = data[ds]
    nc = len(d["classes"])
    stress = ID.stratified_subset(d["yte"], {"kmnist": 200, "emnist": 43}[ds] * nc, seed=0)
    x0 = d["xte"][stress][d["yte"][stress] == EX_CLASS[ds]][:1]
    for ci, kind in enumerate(CORR):
        ax = fig.add_subplot(gs[ci, 6 * di])
        ax.imshow(x0.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        bare(ax)
        if ci == 0:
            ax.set_title("clean", fontsize=7, pad=2, loc="center")
        if di == 0:
            ax.set_ylabel(CSHORT[kind].replace(" ", "\n"), rotation=0, ha="right", va="center", fontsize=8, labelpad=4)
        for li, lev in enumerate(ID.CORRUPTIONS[kind][1]):
            a = fig.add_subplot(gs[ci, 6 * di + li + 1])
            a.imshow(ID.corrupt(x0, kind, lev, 0, split=2).reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            bare(a)
            a.set_title(f"{lev:g}", fontsize=7, pad=2, loc="center")
    fig.text(0.13 + (di + 0.5) * (0.865 / len(DS)), 0.975, DSNAME[ds], ha="center", va="top", fontsize=9)
save(fig, "fig_examples.png", 7.2)

# ---------------------------------------------------------------- Figure: learning curves (E1)
# Methods: fig_curves.png
# 1. Every model is trained on 1, 5, 10, 25 and 100 % of the training set (a new stratified subset per seed, three seeds) with
#    the configuration selected once on the full training set; the CNN has one fixed architecture.
# 2. Accuracy on the in-distribution test set (held out from the official training split) and on the whole official test split.
# 3. Small points are the seeds; lines join the means over seeds.
fig, axes = plt.subplots(len(DS), 2, figsize=(7.2, 2.55 * len(DS)), sharey="row", squeeze=False)
for i, ds in enumerate(DS):
    for j, (es, esname) in enumerate((("id", "in-distribution test set"), ("test", "official test split"))):
        ax = axes[i, j]
        for mo in MODELS:
            sub = met[(met.dataset == ds) & (met.experiment == "curve") & (met.model == mo) & (met.evalset == es)]
            g = sub.groupby("fraction").accuracy.mean()
            ax.scatter(100 * sub.fraction, 100 * sub.accuracy, s=5, color=COL[mo], alpha=0.45, linewidths=0, zorder=2)
            ax.plot(100 * g.index, 100 * g.values, ls=LS[mo], marker=MARK[mo], ms=4, lw=1.3, color=COL[mo], label=LBL[mo], zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100])
        ax.set_xticklabels(["1", "5", "10", "25", "100"])
        ax.minorticks_off()
        ax.set_title(f"{DSNAME[ds]}, {esname}")
        if i == len(DS) - 1:
            ax.set_xlabel("Training set used (%)")
        if j == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.margins(0.05)
hs, ls_ = axes[0, 0].get_legend_handles_labels()
fig.legend(hs, ls_, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07 if len(DS) == 1 else -0.03), handlelength=2.4, columnspacing=1.6)
fig.subplots_adjust(wspace=0.08, hspace=0.42, bottom=0.2 if len(DS) == 1 else 0.11)
save(fig, "fig_curves.png", 7.2)

# ---------------------------------------------------------------- Figure: both test sets and the cross-split experiment
# Methods: fig_split.png
# 1. Top row: for every model and training fraction (1, 5, 10, 25, 100 %; mean over three seeds), accuracy on the
#    in-distribution test set against accuracy on the official test split; lines join the fractions of a model; bars are
#    95 % percentile intervals from 10,000 resamples of the evaluation images; the dashed line marks equal accuracy.
# 2. Bottom row (E5): every model trained with the same number of images per class on images of the official training split
#    (source P) and on images of the official test split (source T, five folds), and evaluated on held-out images of both
#    sources; filled markers: images of the training source; open markers: images of the other source; bars as above.
fig, axes = plt.subplots(2, len(DS), figsize=(7.2, 5.6), squeeze=False)
for j, ds in enumerate(DS):
    ax = axes[0, j]
    lo_all, hi_all = [], []
    for mo in MODELS:
        xi = [cv(ds, mo, "id", f) for f in FRACS]
        yi = [cv(ds, mo, "test", f) for f in FRACS]
        x, y = np.array([r.estimate for r in xi]), np.array([r.estimate for r in yi])
        ax.errorbar(x, y, xerr=[x - [r.lo for r in xi], [r.hi for r in xi] - x], yerr=[y - [r.lo for r in yi], [r.hi for r in yi] - y],
                    fmt="none", ecolor=COL[mo], elinewidth=0.6, alpha=0.7, zorder=2)
        ax.plot(x, y, ls="-", lw=0.9, color=COL[mo], marker=MARK[mo], ms=4, label=LBL[mo], zorder=3)
        lo_all += [x.min(), y.min()]
        hi_all += [x.max(), y.max()]
    lo_, hi_ = min(lo_all) - 4, min(100.0, max(hi_all) + 3)
    ax.plot([lo_, hi_], [lo_, hi_], ls="--", lw=0.8, color="#6B6B6B", zorder=1)
    ax.set_xlim(lo_, hi_)
    ax.set_ylim(lo_, hi_)
    ax.set_aspect("equal")
    ax.set_xlabel("Accuracy on the in-distribution test set (%)")
    if j == 0:
        ax.set_ylabel("Accuracy on the official test split (%)")
    ax.set_title(DSNAME[ds])
    if j == 0:
        ax.legend(loc="upper left", handlelength=1.6)
    ax.text(0.97, 0.05, "equal accuracy\non the dashed line", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    panel_letter(ax, "ab"[j], dx=-0.34)
    ax = axes[1, j]
    for k, mo in enumerate(MODELS):
        for off, src, own, other, mk, col in ((-0.17, "P", "id", "test", "o", "#0072B2"), (0.17, "T", "test", "id", "s", "#D55E00")):
            a = C.loc[(ds, "split", "1", f"{mo}@{src}", "cv", own)]
            b = C.loc[(ds, "split", "1", f"{mo}@{src}", "cv", other)]
            ax.plot([k + off, k + off], [a.estimate, b.estimate], color=col, lw=1.0, zorder=2)
            for r, filled in ((a, True), (b, False)):
                ax.errorbar([k + off], [r.estimate], yerr=[[r.estimate - r.lo], [r.hi - r.estimate]], fmt="none", ecolor=col, elinewidth=0.7, zorder=2)
                ax.plot([k + off], [r.estimate], marker=mk, ms=5, mfc=col if filled else "white", mec=col, mew=1.1, ls="none", zorder=3)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([LBL[m_] for m_ in MODELS])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    if j == 0:
        ax.set_ylabel("Accuracy (%)")
        hs = [plt.Line2D([], [], marker="o", ls="none", mfc="#0072B2", mec="#0072B2", ms=5, label="trained on P, tested on P"),
              plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="#0072B2", mew=1.1, ms=5, label="trained on P, tested on T"),
              plt.Line2D([], [], marker="s", ls="none", mfc="#D55E00", mec="#D55E00", ms=5, label="trained on T, tested on T"),
              plt.Line2D([], [], marker="s", ls="none", mfc="white", mec="#D55E00", mew=1.1, ms=5, label="trained on T, tested on P")]
        fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.4)
    ax.margins(y=0.08)
    panel_letter(ax, "cd"[j], dx=-0.16)
fig.subplots_adjust(wspace=0.22, hspace=0.34, bottom=0.1)
save(fig, "fig_split.png", 7.2)

# ---------------------------------------------------------------- Figure: what differs between the splits
# Methods: fig_variants.png
# 1. Glyph variants: within every class, half of the training images are grouped by k-means into 16 variants; the other
#    half of the training images, the in-distribution test images and the official test images are assigned to the nearest
#    centroid. One point per variant: its share among the training images of the class (second half) against its share in
#    the official test split (coloured) and in the in-distribution test set (grey); log scales, and variants absent from a
#    test set are drawn just above the lower edge of the panel.
# 2. Right panel: a CNN is trained to tell official test images from training images (five folds); every official test image
#    has its out-of-fold score, every in-distribution test image the mean score of the five fold models. Both sets are placed
#    in the deciles of the scores of the in-distribution test images, with one more bin beyond their 95th percentile; lines:
#    accuracy of the CNN and of kNN of the study (full training set, mean over seeds) per bin and test set; bars: share of the
#    official test images per bin (10 % per decile and 5 % in each of the last two bins for the in-distribution test set).
vc = pd.read_csv(os.path.join(B_RES, "variants_clusters.csv"), dtype={"class": str})
sa = pd.read_csv(os.path.join(B_RES, "shift_score_accuracy.csv"))
K_FIG = 16
fig, axes = plt.subplots(1, len(DS) + 1, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1] * len(DS) + [1.15]})
for j, ds in enumerate(DS):
    ax = axes[j]
    t = vc[(vc.dataset == ds) & (vc.K == K_FIG)]
    lim = [max(0.15, 100 * min(t.share_training.min(), t.share_test[t.share_test > 0].min(), t.share_id[t.share_id > 0].min()) * 0.7),
           100 * max(t.share_training.max(), t.share_test.max(), t.share_id.max()) * 1.4]
    FLOOR = lim[0] * 1.08 / 100  # variants absent from a test set (share 0) are drawn just above the lower edge of the panel
    ax.scatter(100 * t.share_training, 100 * t.share_id.clip(lower=FLOOR), s=7, color="#9A9A9A", linewidths=0, alpha=0.8, label="in-distribution test set", zorder=2)
    ax.scatter(100 * t.share_training, 100 * t.share_test.clip(lower=FLOOR), s=9, color="#D55E00", marker="^", linewidths=0, alpha=0.85, label="official test split", zorder=3)
    ax.plot(lim, lim, ls="--", lw=0.8, color="#6B6B6B", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ticks = [t_ for t_ in (0.3, 1, 3, 10, 30) if lim[0] <= t_ <= lim[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t_:g}" for t_ in ticks])
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t_:g}" for t_ in ticks])
    ax.minorticks_off()
    ax.set_aspect("equal")
    ax.set_xlabel("Share in training (%)")
    if j == 0:
        ax.set_ylabel("Share in a test set (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, handletextpad=0.2, borderpad=0.1, markerscale=1.4)
    ax.set_title(f"{DSNAME[ds]}: variants")
    panel_letter(ax, "ab"[j], dx=-0.24)
ax = axes[-1]
ds0 = DS[0]
xs = np.arange(11)
sh = sa[(sa.dataset == ds0) & (sa.model == "CNN") & (sa.source == "test")].set_index("bin").share.reindex(xs)
ax2 = ax.twinx()
ax2.bar(xs, 100 * sh.values, width=0.75, color="#D9D9D9", zorder=1)
ax2.set_ylabel("Official test images in the bin (%)", color="#6B6B6B")
ax2.tick_params(axis="y", colors="#6B6B6B")
ax2.set_ylim(0, 100 * sh.max() * 3.2)
ax2.spines["right"].set_visible(True)
ax2.spines["right"].set_color("#6B6B6B")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
for mo in ("CNN", "kNN"):
    for src, filled, ls_ in (("id", True, "-"), ("test", False, "--")):
        g = sa[(sa.dataset == ds0) & (sa.model == mo) & (sa.source == src)].set_index("bin").accuracy.reindex(xs)
        ax.plot(xs, 100 * g.values, ls=ls_, lw=1.2, color=COL[mo], marker=MARK[mo], ms=4, mfc=COL[mo] if filled else "white", mec=COL[mo],
                label=f"{LBL[mo]}, {'in-distribution' if src == 'id' else 'official'}")
ax.set_xticks([0, 2, 4, 6, 8, 10])
ax.set_xticklabels(["1", "3", "5", "7", "9", ">95 %"])
ax.set_xlabel("Bin of the domain score (deciles of the\nin-distribution test set)")
ax.set_ylabel("Accuracy (%)")
ax.set_title(f"{DSNAME[ds0]}: accuracy by score")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, handlelength=2.4, columnspacing=1.2, borderpad=0.1)
lo_acc = 100 * sa[(sa.dataset == ds0) & sa.model.isin(["CNN", "kNN"])].accuracy.min()
ax.set_ylim(lo_acc - 7, 100.8)
panel_letter(ax, "abc"[len(DS)], dx=-0.2)
fig.subplots_adjust(wspace=0.42)
save(fig, "fig_variants.png", 7.2)

# ---------------------------------------------------------------- Figure: official test images by domain score
# Methods: fig_scores.png
# 1. The CNN domain classifier of fig_variants.png (official test images against training images, five folds) gives every
#    official test image an out-of-fold score.
# 2. For every KMNIST class: the three official test images with the lowest scores (they look most like training images) and
#    the three with the highest scores (they look least like training images).
if "kmnist" in DS:
    ex = np.load(os.path.join(B_CACHE, "shift_examples_kmnist.npz"))
    fig = plt.figure(figsize=(7.2, 4.5))
    gs = fig.add_gridspec(7, 10, height_ratios=[1, 1, 1, 0.3, 1, 1, 1], wspace=0.06, hspace=0.06, left=0.1, right=0.995, top=0.95, bottom=0.01)
    for c in range(10):
        for r in range(3):
            for base, key in ((0, "lowscore"), (4, "highscore")):
                ax = fig.add_subplot(gs[base + r, c])
                ax.imshow(ex[f"{key}_{c}"][r].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
                bare(ax)
                if base == 0 and r == 0:
                    ax.set_title(KMNIST_NAMES[c], fontsize=9, pad=3, loc="center", fontstyle="italic")
    fig.text(0.085, 0.95 - 0.94 * 1.5 / 6.3, "lowest\nscores", ha="right", va="center", fontsize=8)
    fig.text(0.085, 0.01 + 0.94 * 1.5 / 6.3, "highest\nscores", ha="right", va="center", fontsize=8)
    save(fig, "fig_scores.png", 7.2)

# ---------------------------------------------------------------- Figure: test-only corruption (E2)
# Methods: fig_corruptions.png
# 1. Models trained on clean images (full training set, selected configurations) are evaluated on the fixed stress subset of
#    the official test split, clean (severity 0) and corrupted at test time only; three seeds (a seed changes the corruption
#    pattern and the initialisation of the networks).
# 2. Lines join the means over seeds; bands are 95 % percentile intervals from 10,000 resamples of the stress images.
fig, axes = plt.subplots(len(DS), 4, figsize=(7.2, 2.2 * len(DS) + 0.3), sharey="row", squeeze=False)
for i, ds in enumerate(DS):
    for j, (kind, levels) in enumerate(CORR.items()):
        ax = axes[i, j]
        xs = [0.0] + [float(v) for v in levels]
        for mo in MODELS:
            rs = [cv(ds, mo, "stress_test_clean")] + [cv(ds, mo, f"stress_test_{kind}_{lev}") for lev in levels]
            ax.fill_between(xs, [r.lo for r in rs], [r.hi for r in rs], color=COL[mo], alpha=0.15, linewidth=0, zorder=1)
            ax.plot(xs, [r.estimate for r in rs], ls=LS[mo], marker=MARK[mo], ms=3.5, lw=1.2, color=COL[mo], label=LBL[mo], zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        if i == len(DS) - 1:
            ax.set_xlabel(CAX[kind])
        if j == 0:
            ax.set_ylabel(f"{DSNAME[ds].split('-')[0]}\naccuracy (%)")
        ax.margins(0.05)
axes[0, 0].legend(loc="lower left", ncol=2, columnspacing=0.8, handlelength=2.0, borderpad=0.1)
fig.subplots_adjust(wspace=0.08, hspace=0.25)
save(fig, "fig_corruptions.png", 7.2)

# ---------------------------------------------------------------- Figure: test-only against train-and-test corruption (E3)
# Methods: fig_traintest.png
# 1. Stress subset of the official test split, three corruptions at one severity each.
# 2. Grey bar: accuracy of the model trained on clean images on the clean stress images. Open marker: the same model on the
#    corrupted stress images (test-only corruption). Filled marker: the model retrained on corrupted training and validation
#    images, on the same corrupted stress images. Means over three seeds; bars on the markers are 95 % percentile intervals
#    from 10,000 resamples of the stress images.
fig, axes = plt.subplots(len(DS), 3, figsize=(7.2, 2.2 * len(DS) + 0.3), sharey="row", squeeze=False)
for i, ds in enumerate(DS):
    for j, (kind, lev) in enumerate(TRAINTEST):
        ax = axes[i, j]
        for k, mo in enumerate(MODELS):
            cl = cv(ds, mo, "stress_test_clean")
            to = cv(ds, mo, f"stress_test_{kind}_{lev}")
            tt = C.loc[(ds, "traintest", "1", mo, f"{kind}_{lev}", f"stress_test_{kind}_{lev}")]
            ax.plot([k - 0.3, k + 0.3], [cl.estimate, cl.estimate], color="#8A8A8A", lw=2.2, solid_capstyle="butt", zorder=1)
            ax.annotate("", xy=(k, tt.estimate), xytext=(k, to.estimate), arrowprops=dict(arrowstyle="-", color=COL[mo], lw=1.0), zorder=2)
            for r, filled in ((to, False), (tt, True)):
                ax.errorbar([k], [r.estimate], yerr=[[r.estimate - r.lo], [r.hi - r.estimate]], fmt="none", ecolor=COL[mo], elinewidth=0.7, zorder=2)
                ax.plot([k], [r.estimate], marker=MARK[mo], ms=5.5, mfc=COL[mo] if filled else "white", mec=COL[mo], mew=1.1, ls="none", zorder=3)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([LBL[m_] for m_ in MODELS])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        if i == 0:
            ax.set_title(f"{CSHORT[kind]}, ${CSYM[kind]}={lev}$")
        if j == 0:
            ax.set_ylabel(f"{DSNAME[ds].split('-')[0]}\naccuracy (%)")
        ax.margins(y=0.08)
hs = [plt.Line2D([], [], color="#8A8A8A", lw=2.2, label="clean images"),
      plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="#3A3A3A", mew=1.1, ms=5.5, label="corrupted at test time only"),
      plt.Line2D([], [], marker="o", ls="none", mfc="#3A3A3A", mec="#3A3A3A", ms=5.5, label="retrained on corrupted images")]
fig.legend(handles=hs, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02 if len(DS) > 1 else -0.08), handletextpad=0.4, columnspacing=1.6)
fig.subplots_adjust(wspace=0.08, hspace=0.22, bottom=0.14 if len(DS) > 1 else 0.2)
save(fig, "fig_traintest.png", 7.2)

# ---------------------------------------------------------------- Figure: the analyses behind the corruption results
# Methods: fig_mechanisms.png
# 1. Left: stress subset of the official test split, corruption of seed 0, kNN on the clean training set. One point per
#    corruption and severity: mean intensity of the corrupted query images against the mean intensity of their nearest
#    training images; the cross marks the clean queries. Marker size grows with severity.
# 2. Middle: share of the stress images that receive the most frequent predicted class, under pixel masking at test time
#    (models trained on clean images, mean over three seeds). With balanced classes a share of one over the number of classes
#    means that no class is preferred.
# 3. Right: patch occlusion at test time, all four patch sizes and three seeds pooled: accuracy by the share of the ink of the
#    image that the patch erased.
nbr = pd.read_csv(os.path.join(B_RES, "knn_neighbours.csv"), dtype={"level": str})
conc = pd.read_csv(os.path.join(B_RES, "pred_concentration.csv"), dtype={"level": str})
occ = pd.read_csv(os.path.join(B_RES, "occlusion_ink.csv"))
KCOL = {"gaussian": "#0072B2", "saltpepper": "#56B4E9", "patch": "#D55E00", "pixelmask": "#AA4499"}
KMARK = {"gaussian": "o", "saltpepper": "s", "patch": "^", "pixelmask": "D"}
fig, axes = plt.subplots(len(DS), 3, figsize=(7.2, 2.35 * len(DS) + 0.25), squeeze=False)
for i, ds in enumerate(DS):
    nc = len(data[ds]["classes"])
    ax = axes[i, 0]
    t = nbr[(nbr.dataset == ds) & (nbr.setting == "test-only")]
    cl = t[t.corruption == "clean"].iloc[0]
    for kind in CORR:
        g = t[t.corruption == kind].copy()
        g["lv"] = g.level.astype(float)
        g = g.sort_values("lv")
        ax.plot(g.query_ink, g.nn_ink, color=KCOL[kind], lw=0.8, zorder=2)
        ax.scatter(g.query_ink, g.nn_ink, s=[10, 18, 28, 40], color=KCOL[kind], marker=KMARK[kind], linewidths=0, label=CSHORT[kind], zorder=3)
    ax.scatter([cl.query_ink], [cl.nn_ink], marker="x", s=38, color="black", linewidths=1.3, zorder=4, label="clean")
    lim = [0, max(t.query_ink.max(), t.nn_ink.max()) * 1.08]
    ax.plot([0, t.nn_ink.max() * 1.15], [0, t.nn_ink.max() * 1.15], ls="--", lw=0.8, color="#6B6B6B", zorder=1)
    ax.set_xlim(-0.01, lim[1] * 1.5)
    ax.set_ylim(-0.008, t.nn_ink.max() * 1.15)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("Query intensity (mean)")
    ax.set_ylabel(f"{DSNAME[ds].split('-')[0]}\nneighbour intensity")
    if i == 0:
        ax.legend(loc="lower right", ncol=1, handletextpad=0.1, borderpad=0.1, labelspacing=0.25, fontsize=7)
        ax.set_title("Nearest neighbours")
    panel_letter(ax, "abcdef"[3 * i], dx=-0.42)
    ax = axes[i, 1]
    xs = [0.0] + [float(v) for v in CORR["pixelmask"]]
    for mo in MODELS:
        g = conc[(conc.dataset == ds) & (conc.setting == "test-only") & (conc.model == mo) & conc.corruption.isin(["clean", "pixelmask"])].copy()
        g["lv"] = g.level.astype(float)
        g = g.sort_values("lv")
        ax.plot(g.lv, 100 * g.top_share, ls=LS[mo], marker=MARK[mo], ms=3.5, lw=1.2, color=COL[mo], label=LBL[mo])
    ax.axhline(100 / nc, ls="--", lw=0.8, color="#6B6B6B")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:g}" for v in xs])
    ax.set_xlabel("Masked pixels, $m$")
    ax.set_ylabel("Most frequent prediction (%)")
    if i == 0:
        ax.set_title("Pixel masking")
    panel_letter(ax, "abcdef"[3 * i + 1], dx=-0.36)
    ax = axes[i, 2]
    bins = ["<5%", "5-25%", "25-50%", ">50%"]
    o = occ[occ.dataset == ds].groupby(["model", "bin"], observed=True)[["n", "correct"]].sum()
    for mo in MODELS:
        ax.plot(range(4), [100 * o.loc[(mo, b_), "correct"] / o.loc[(mo, b_), "n"] for b_ in bins], ls=LS[mo], marker=MARK[mo], ms=3.5, lw=1.2, color=COL[mo], label=LBL[mo])
    ax.set_xticks(range(4))
    ax.set_xticklabels(["< 5", "5 to 25", "25 to 50", "> 50"])
    ax.set_xlabel("Ink erased by the patch (%)")
    ax.set_ylabel("Accuracy (%)")
    if i == 0:
        ax.set_title("Patch occlusion")
    panel_letter(ax, "abcdef"[3 * i + 2], dx=-0.32)
hs, ls_ = axes[0, 1].get_legend_handles_labels()
fig.legend(hs, ls_, loc="lower center", ncol=5, bbox_to_anchor=(0.62, -0.06 if len(DS) == 1 else -0.03), handlelength=2.2, columnspacing=1.4)
fig.subplots_adjust(wspace=0.5, hspace=0.42, bottom=0.2 if len(DS) == 1 else 0.11)
save(fig, "fig_mechanisms.png", 7.2)
print("figures written:", sorted(f for f in os.listdir(B_FIG) if f.startswith("fig_")))
