# Statements of the article that depend on the numbers (Paper B). This file is executed by code/img_report.py after the
# macros and tables are built, in its namespace: con (contrasts), rat (error ratios), C (cells), mac (macros), DS (the
# datasets with complete results), sel (selected configurations) and the result tables are available. Every call of
# claim(condition, text) names the section and the statement; the report stops if a condition is false.
N_CLAIMS = 0
_claim0 = claim


def claim(ok, what):  # noqa: F811
    global N_CLAIMS
    N_CLAIMS += 1
    _claim0(ok, what)


def d(name):
    return float(con.loc[name, "diff"])


def lo(name):
    return float(con.loc[name, "lo"])


def hi(name):
    return float(con.loc[name, "hi"])


def incl0(name):
    return lo(name) <= 0 <= hi(name)


def acc(ds, mo, es, fr="1"):
    return float(C.loc[(ds, "curve", fr, mo, f"f{fr}", es)].estimate)


def st(ds, mo, cond, sub="test"):
    return float(C.loc[(ds, "curve", "1", mo, "f1", f"stress_{sub}_{cond}")].estimate)


HAS_K, HAS_E = "kmnist" in DS, "emnist" in DS
NB = nbr.assign(lv=nbr.level.astype(float)).set_index(["dataset", "setting", "corruption", "lv"])
CN = conc.assign(lv=conc.level.astype(float)).set_index(["dataset", "setting", "model", "corruption", "lv"])

# ------------------------------------------------------------------ Sect. 5.1: two clean test sets
if HAS_K:
    ds = "kmnist"
    claim(all(lo(f"id-test@{mo}@{ds}@f1") > 0 for mo in MODELS), "5.1 KMNIST: every model is less accurate on the official test split (five intervals exclude zero)")
    claim(all(pf.set_index("name").loc[f"id-test@{mo}@{ds}@f1", "p_holm"] < 0.05 for mo in MODELS), "5.1 KMNIST: the five differences remain after the Holm adjustment")
    claim(mac[f"holm@max@id-test@{ds}"] == mac[f"holm@min@id-test@{ds}"], "5.1 KMNIST: the five adjusted p-values are equal (the text gives one value for each)")
    g_ = [d(f"id-test@{mo}@{ds}@f1") for mo in MODELS]
    claim(min(g_) == g_[MODELS.index("CNN")] and max(g_) == g_[MODELS.index("NC")], "5.1 KMNIST: the smallest difference is that of the CNN and the largest that of NC")
    for mo in ("LR", "kNN", "MLP"):
        v_ = float(mac[f"val@{ds}@{mo}"])
        claim(abs(v_ - acc(ds, mo, "id")) < abs(v_ - acc(ds, mo, "test")), f"5.1 KMNIST: the validation accuracy of {mo} agrees with the in-distribution test set, not with the official one")
    claim(all(lo(f"id-test@{mo}@{ds}@f{fr}") > 0 for mo in MODELS for fr in FRACS), "5.1 KMNIST: all 25 combinations of model and fraction lie below the line of equal accuracy")
    for mo in ("kNN", "MLP", "CNN"):
        gs_ = [d(f"id-test@{mo}@{ds}@f{fr}") for fr in FRACS]
        claim(all(a_ > b_ for a_, b_ in zip(gs_, gs_[1:])), f"5.1 KMNIST: the difference of {mo} shrinks in points as the training set grows")
        claim(rat.loc[f"test/id@{mo}@{ds}@f0.01"].ratio < rat.loc[f"test/id@{mo}@{ds}@f1"].ratio, f"5.1 KMNIST: the error ratio of {mo} grows with the training set")
    claim(all(1.4 <= rat.loc[f"test/id@{mo}@{ds}@f{fr}"].ratio <= 1.6 for mo in ("NC", "LR") for fr in FRACS), "5.1 KMNIST: the error ratio of NC and LR stays near 1.5 at every size")
    claim(all(2 <= rat.loc[f"test/id@{mo}@{ds}@f1"].ratio < 2.5 for mo in ("kNN", "MLP", "CNN")), "5.1 KMNIST: the error rate of the three stronger models is about twice as high (2 to 2.5 times)")
    claim(all(lo(f"id-test@kNN@k={k}@{ds}@f1") > 0 for k in KS if k != sel[ds]["kNN"]["k"]), "5.1 KMNIST: the difference is present for every k")
    claim(all(lo(f"id-test@{mo}@retuned@{ds}@f{fr}") > 0 for mo in ("LR", "kNN", "MLP") for fr in FRACS[:-1]), "5.1 KMNIST: the difference is present for the re-tuned models at every fraction")
    if f"id-test@ResNet@{ds}@f1" in con.index:
        claim(lo(f"id-test@ResNet@{ds}@f1") > 0 and rat.loc[f"test/id@ResNet@{ds}@f1"].lo > 1, "5.1 KMNIST: the difference is present for the residual network")
    else:
        claim(False, "5.1 KMNIST: the residual network has no results yet")
    oth_id = max((mo for mo in MODELS if mo != "CNN"), key=lambda mo: acc(ds, mo, "id"))
    oth_te = max((mo for mo in MODELS if mo != "CNN"), key=lambda mo: acc(ds, mo, "test"))
    claim(oth_id == "kNN" and oth_te == "MLP", "5.1 KMNIST: the next model after the CNN is kNN on the in-distribution test set and the MLP on the official test split")
    claim(hi(f"kNN-CNN@{ds}@id@f1") < 0 and hi(f"MLP-CNN@{ds}@test@f1") < 0, "5.1 KMNIST: the CNN is the most accurate model on both test sets")
    claim(incl0(f"kNN-MLP@{ds}@id@f1") and incl0(f"kNN-MLP@{ds}@test@f1"), "5.1 KMNIST: kNN and the MLP are not separated on either test set")
    claim(lo(f"gapdiff@NC-CNN@{ds}@f1") > 0 and lo(f"gapdiff@kNN-CNN@{ds}@f1") > 0, "5.1 KMNIST: the difference is larger for NC and for kNN than for the CNN")
if HAS_E:
    ds = "emnist"
    claim(all(incl0(f"id-test@{mo}@{ds}@f1") for mo in MODELS), "5.1 EMNIST: the five intervals of the difference between the test sets include zero")
    ga_ = [con.loc[f"id-test@{mo}@{ds}@f{fr}"] for mo in MODELS for fr in FRACS]
    claim(max(abs(r_["diff"]) for r_ in ga_) < 2.0 and sum(not (r_.lo <= 0 <= r_.hi) for r_ in ga_) <= 3, "5.1 EMNIST: the 25 combinations lie on the line of equal accuracy")
    if f"id-test@ResNet@{ds}@f1" in con.index:
        claim(abs(d(f"id-test@ResNet@{ds}@f1")) < 1.5, "5.1 EMNIST: the residual network is as accurate on both test sets")
    else:
        claim(False, "5.1 EMNIST: the residual network has no results yet")

# ------------------------------------------------------------------ Sect. 5.2: how the official test split of KMNIST differs
if HAS_K:
    ds = "kmnist"
    claim(all(lo(f"split-gapP@{mo}@{ds}") > 0 for mo in MODELS), "5.2 E5: every model trained on the training split loses on the official test split")
    claim(all(incl0(f"split-gapT@{mo}@{ds}") for mo in MODELS), "5.2 E5: no model trained on the official test split loses on held-out training images")
    gp_, gt_ = [d(f"split-gapP@{mo}@{ds}") for mo in MODELS], [d(f"split-gapT@{mo}@{ds}") for mo in MODELS]
    claim(min(gp_) == gp_[MODELS.index("CNN")] and max(gp_) == gp_[MODELS.index("NC")], "5.2 E5: the losses of the P models range from the CNN to NC")
    claim(min(gt_) == gt_[MODELS.index("CNN")] and max(gt_) == gt_[MODELS.index("kNN")], "5.2 E5: the losses of the T models range from the CNN to kNN")
    claim(all(lo(f"split-asym@{mo}@{ds}") > 0 for mo in MODELS), "5.2 E5: the asymmetry excludes zero for every model")
    claim(all(incl0(f"split-within@{mo}@{ds}") for mo in ("kNN", "MLP", "CNN")), "5.2 E5: kNN, the MLP and the CNN are as accurate within the official test split as within the training split")
    claim(all(lo(f"split-within@{mo}@{ds}") > 0 for mo in ("NC", "LR")), "5.2 E5: NC and LR are less accurate within the official test split")
    D_ = dom[dom.dataset == ds].set_index(["task", "classifier"])
    t_, c_ = D_.loc[("official test split vs training set", "CNN")], D_.loc[("in-distribution test set vs training set", "CNN")]
    claim(t_.ci95_lo > 0.6 and c_.ci95_lo <= 0.5 <= c_.ci95_hi, "5.2 the domain classifier separates the official test split and not the in-distribution test set")
    claim(D_.loc[("official test split (whole) vs training set", "CNN")].auc_within_class_min > 0.5, "5.2 the separation is present within every class")
    claim(float(nov[(nov.dataset == ds) & (nov.reference == "training set (full)")].share_far.iloc[0]) < 0.15, "5.2 the official test images are hardly farther from the training set")
    claim(all(dsum.loc[(ds, mo)].gap_explained_by_distance < 0.5 * dsum.loc[(ds, mo)].gap for mo in MODELS), "5.2 the distance accounts for less than half of the gap of every model")
    dt_ = desc[(desc.dataset == ds) & desc.task.str.startswith("official") & ~desc.descriptor.str.startswith("all")].set_index("descriptor")
    claim((dt_.auc - 0.5).abs().idxmax() == "connected components", "5.2 the best single descriptor is the number of connected components")
    claim(dt_.loc["mean intensity", "standardised_difference"] < 0 and dt_.loc["height of the bounding box", "standardised_difference"] > 0
          and dt_.loc["width of the bounding box", "standardised_difference"] < 0 and dt_.loc["connected components", "standardised_difference"] > 0,
          "5.2 the official test images have less ink, taller and narrower bounding boxes and more components")
    claim(0.2 < vtv.loc[(ds, 8)].tv_test < 0.3 and vtv.loc[(ds, 8)].tv_id < 0.1 and vtv.loc[(ds, 8)].tv_test_at_id_size > 2 * vtv.loc[(ds, 8)].tv_id,
          "5.2 with eight variants a quarter of the images would have to change their variant; the in-distribution test set is at the level of sampling noise")
    claim(all(vdif.loc[(ds, 16, mo)].acc_id_over < vdif.loc[(ds, 16, mo)].acc_id_under and vdif.loc[(ds, 16, mo)].spearman < 0 and vdif.loc[(ds, 16, mo)].p < 0.05 for mo in MODELS),
          "5.2 the variants that the official test split holds more of are the harder ones for every model on held-out training images")
    claim(all(vgap.loc[(ds, 4, mo)].gap_explained_by_variants > 0.5 * vgap.loc[(ds, 4, mo)].gap for mo in ("NC", "LR")), "5.2 most of the gap of the linear models goes with four variants per class")
    claim(all(vgap.loc[(ds, a_, mo)].gap_explained_by_variants < vgap.loc[(ds, b_, mo)].gap_explained_by_variants for mo in MODELS for a_, b_ in zip(VK, VK[1:])),
          "5.2 the part of the gap that the mixture accounts for grows with the number of variants for every model")
    claim(all(vgap.loc[(ds, k_, mo)].explained_lo > 0 for mo in MODELS for k_ in VK), "5.2 the part that the mixture accounts for excludes zero for every model and number of variants")
    for mo in ("CNN", "kNN"):
        for src in ("id", "test"):
            a_ = sacc[(sacc.dataset == ds) & (sacc.model == mo) & (sacc.source == src)].set_index("bin").accuracy
            claim(a_[0] > a_[10] and a_[[0, 1, 2]].mean() > a_[[8, 9, 10]].mean(), f"5.2 accuracy of {mo} falls with the domain score on the {src} test set")
    claim(ssum.loc[(ds, "CNN")].share_test_beyond_p95 > 0.15, "5.2 far more than 5 % of the official test images have a score beyond the 95th percentile of the in-distribution test images")
if HAS_E:
    ds = "emnist"
    claim(sum(incl0(f"split-gap{s_}@{mo}@{ds}") for s_ in "PT" for mo in MODELS) >= 9, "5.2 EMNIST: the gaps of E5 include zero")
    D_ = dom[dom.dataset == ds].set_index(["task", "classifier"])
    claim(D_.loc[("official test split vs training set", "CNN")].auc < 0.53, "5.2 EMNIST: the domain classifier stays at chance")
    claim(vtv.loc[(ds, 8)].tv_test_at_id_size < 1.3 * vtv.loc[(ds, 8)].tv_id, "5.2 EMNIST: the variant shares of the official test split are as close to the training images as those of the in-distribution test set")
    claim(0.03 < float(nov[(nov.dataset == ds) & (nov.reference == "training set (full)")].share_far.iloc[0]) < 0.08, "5.2 EMNIST: about 5 % of the official test images are far from the training set")

# ------------------------------------------------------------------ Sect. 5.3: training-set size
for ds in DS:
    claim(abs(acc(ds, "NC", "test", "0.05") - acc(ds, "NC", "test", "1")) < 2.5, f"5.3 {ds}: NC is close to its final accuracy with 5 % of the training set")
    claim(all(acc(ds, mo, "test", "1") - acc(ds, mo, "test", "0.25") > 2 for mo in ("kNN", "MLP", "CNN")), f"5.3 {ds}: no curve of the three stronger models is flat at the full training set")
    claim(all(acc(ds, "CNN", es, fr) > max(acc(ds, mo, es, fr) for mo in MODELS if mo != "CNN") for es in ("test", "id") for fr in FRACS), f"5.3 {ds}: the CNN is the most accurate model at every fraction on both test sets")
    lead_ = [acc(ds, "CNN", "test", fr) - max(acc(ds, mo, "test", fr) for mo in MODELS if mo != "CNN") for fr in FRACS]
    claim(min(lead_[:3]) > max(lead_[3:]), f"5.3 {ds}: the lead of the CNN is larger with 10 % of the training set or less than with more")
    for mo in (("LR", "kNN") if ds == "kmnist" else ("kNN",)):
        claim(lo(f"retuned-fixed@{mo}@{ds}@test@f0.01") > 0 and d(f"retuned-fixed@{mo}@{ds}@test@f0.01") > d(f"retuned-fixed@{mo}@{ds}@test@f0.25"),
              f"5.3 {ds}: re-tuning {mo} helps at 1 % and more than at 25 %")
    if ds == "emnist":
        claim(d(f"retuned-fixed@LR@{ds}@test@f0.01") == 0 and lo(f"retuned-fixed@LR@{ds}@test@f0.01") == 0 and abs(d(f"retuned-fixed@LR@{ds}@test@f0.25")) < 1,
              "5.3 EMNIST: re-tuning LR selects the fixed C at 1 % and changes accuracy by less than one point at 25 %")
    claim(all(hi(f"{mo}-CNN@retuned@{ds}@{es}@f{fr}") < 0 for mo in ("LR", "kNN", "MLP") for es in ("test", "id") for fr in FRACS[:-1]),
          f"5.3 {ds}: with re-tuning the CNN stays ahead of every other model at every fraction")
if HAS_K:
    ds = "kmnist"
    claim(hi(f"kNN-MLP@{ds}@test@f0.01") < 0 and incl0(f"kNN-MLP@{ds}@id@f0.01"), "5.3 KMNIST, 1 %: the MLP is ahead of kNN on the official test split and not on the in-distribution test set")
    claim(hi(f"retuned-fixed@MLP@{ds}@test@f0.01") < 0, "5.3 KMNIST: the re-tuned MLP is less accurate than the fixed one at 1 %")
    claim(lo(f"kNN-MLP@retuned@{ds}@test@f0.01") > 0 and lo(f"kNN-MLP@retuned@{ds}@id@f0.01") > 0 and int(mac[f"seedsign@kNN-MLP@retuned@{ds}@test@f0.01"]) == 0,
          "5.3 KMNIST, 1 %, re-tuned: kNN is ahead of the MLP on both test sets in the pooled estimate, but on the official test split the sign changes between seeds")
    claim(int(mac[f"seedsign@kNN-MLP@fixed@{ds}@test@f0.01"]) == -1 and int(mac[f"seedsign@kNN-MLP@fixed@{ds}@id@f0.01"]) == 0
          and int(mac[f"seedsign@kNN-MLP@retuned@{ds}@id@f0.01"]) == 1 and int(mac[f"seedsign@kNN-MLP@retuned@{ds}@test@f0.01"]) == 0,
          "5.3 KMNIST, 1 %: one test set separates kNN and the MLP in every seed (official with fixed, in-distribution with re-tuned configurations)")
if HAS_E:
    ds = "emnist"
    claim(acc(ds, "kNN", "test", "0.01") < acc(ds, "NC", "test", "0.01"), "5.3 EMNIST, 1 %: kNN with the fixed k is below NC")

# ------------------------------------------------------------------ Sect. 5.4: corruption at test time
for ds in DS:
    L = lambda mo, kind, lev: d(f"loss@{mo}@{ds}@test@{kind}@{lev}")  # noqa: E731
    claim(L("kNN", "gaussian", "0.5") < 5 and L("NC", "gaussian", "0.5") < (5 if ds == "kmnist" else 15), f"5.4 {ds}: kNN barely notices Gaussian noise; NC loses little on KMNIST and more on EMNIST")
    if ds == "emnist":
        if HAS_K:
            claim(lo(f"loss@NC@{ds}@test@gaussian@0.5") > hi("loss@NC@kmnist@test@gaussian@0.5"), "5.4 NC loses more under Gaussian noise on EMNIST than on KMNIST")
    claim(L("MLP", "gaussian", "0.5") > 20 and L("CNN", "gaussian", "0.5") > 20, f"5.4 {ds}: the networks lose far more under Gaussian noise")
    claim(L("kNN", "gaussian", "0.5") < L("LR", "gaussian", "0.5") < min(L("MLP", "gaussian", "0.5"), L("CNN", "gaussian", "0.5")), f"5.4 {ds}: LR lies between under Gaussian noise")
    claim(lo(f"kNN-CNN@{ds}@stress_test@gaussian@0.5") > 0, f"5.4 {ds}: at sigma = 0.5 kNN is more accurate than the CNN")
    claim(L("kNN", "saltpepper", "0.3") < 5 and L("CNN", "saltpepper", "0.3") > 20, f"5.4 {ds}: salt-and-pepper noise gives the same pattern")
    claim(L("kNN", "pixelmask", "0.5") > max(L(mo, "pixelmask", "0.5") for mo in MODELS if mo != "kNN"), f"5.4 {ds}: pixel masking costs kNN more than any other model")
    claim(lo(f"LR-kNN@{ds}@stress_test@pixelmask@0.5") > 0 if ds == "kmnist" else incl0(f"LR-kNN@{ds}@stress_test@pixelmask@0.5"),
          f"5.4 {ds}: under pixel masking with m = 0.5 kNN falls below LR (KMNIST) or to its level (EMNIST)")
    claim(min(L(mo, "patch", "16") for mo in MODELS) > 15, f"5.4 {ds}: no model is robust to the largest patch")
    claim(hi(f"kNN-CNN@{ds}@stress_test@patch@16") < 0, f"5.4 {ds}: the CNN keeps a lead over kNN under the largest patch")
    claim(hi(f"kNN-MLP@{ds}@stress_test@patch@16") < 0 if ds == "kmnist" else incl0(f"kNN-MLP@{ds}@stress_test@patch@16"),
          f"5.4 {ds}: under the largest patch the MLP is ahead of kNN on KMNIST and not separated from it on EMNIST")
if HAS_K:
    ds = "kmnist"
    ls_ = {mo: d(f"loss@{mo}@{ds}@test@patch@16") for mo in MODELS}
    claim(min(ls_, key=ls_.get) == "NC" and max(ls_, key=ls_.get) == "kNN", "5.4 KMNIST: the losses under the largest patch range from NC to kNN")
    ld_ = {(mo, k_, lev): con.loc[f"lossdiff-split@{mo}@{ds}@{k_}@{lev}"] for mo in MODELS for k_, levs in CORR.items() for lev in levs}
    best_ = max(ld_, key=lambda k_: ld_[k_]["diff"])
    claim(best_ == ("kNN", "pixelmask", "0.5") and ld_[best_].lo > 0, "5.4 KMNIST: the largest difference between the losses on the two stress subsets is that of kNN under pixel masking with m = 0.5")
    claim(sum(ld_[("CNN", k_, lev)].lo > 0 for k_, levs in CORR.items() for lev in levs) >= 8 and not any(ld_[("CNN", k_, lev)].hi < 0 for k_, levs in CORR.items() for lev in levs),
          "5.4 KMNIST: the loss of the CNN is larger on the official stress subset in most conditions and smaller in none")
    claim(not any(ld_[(mo, k_, lev)].hi < 0 for mo in ("CNN", "MLP", "kNN") for k_, levs in CORR.items() for lev in levs),
          "5.4 KMNIST: none of CNN, MLP and kNN loses less on the official stress subset")
    claim(any(ld_[("NC", k_, lev)].hi < 0 for k_, levs in CORR.items() for lev in levs) and any(ld_[("LR", k_, lev)].hi < 0 for k_, levs in CORR.items() for lev in levs),
          "5.4 KMNIST: NC and LR lose less on the official stress subset in some conditions")

# ------------------------------------------------------------------ Sect. 5.5: corruption in training and test images
for ds in DS:
    G = lambda mo, kind, lev: con.loc[f"tt-to@{mo}@{ds}@test@{kind}@{lev}"]  # noqa: E731
    claim(G("MLP", "gaussian", "0.5").lo > 10 and G("CNN", "gaussian", "0.5").lo > 10, f"5.5 {ds}: the networks recover under Gaussian noise when trained on noisy images")
    claim(G("kNN", "gaussian", "0.5").hi < 0, f"5.5 {ds}: noisy training images make kNN worse")
    claim(hi(f"kNN-CNN@{ds}@stress_test@tt@gaussian@0.5") < 0, f"5.5 {ds}: after retraining the CNN leads kNN under Gaussian noise")
    claim(all(G(mo, "patch", "16").lo > 0 for mo in MODELS) and all(d(f"clean-tt@{mo}@{ds}@test@patch@16") > 5 for mo in MODELS),
          f"5.5 {ds}: every model gains from occluded training images and stays well below its clean accuracy")
    claim(abs(G("kNN", "pixelmask", "0.5")["diff"]) < 3, f"5.5 {ds}: kNN does not recover from pixel masking")
    claim(all(hi(f"ttk-to@kNN@k={k_}@{ds}@test@gaussian@0.5") < 0 for k_ in KS) and d(f"ttk-to@kNN@k=21@{ds}@test@gaussian@0.5") > d(f"ttk-to@kNN@k=1@{ds}@test@gaussian@0.5"),
          f"5.5 {ds}: with noisy training images kNN is worse than with clean ones at every k, and a larger k loses less")
    claim(hi(f"kNN-CNN@retuned@{ds}@stress_test@tt@gaussian@0.5") < 0 and lo(f"ttretuned-tt@kNN@{ds}@test@gaussian@0.5") > 0,
          f"5.5 {ds}: re-tuning on noisy validation images helps kNN a little and leaves it behind the CNN")
    claim(max(d(f"ttretuned-tt@{mo}@{ds}@test@gaussian@0.5") for mo in ("kNN", "LR", "MLP")) <= d("ttretuned-tt@LR@emnist@test@gaussian@0.5") + 1e-9
          and abs(d(f"ttretuned-tt@MLP@{ds}@test@gaussian@0.5")) < 0.5, f"5.5 {ds}: LR gains at most the EMNIST value from re-tuning under noise, and the MLP almost nothing")
    claim(float(mac["ttretune@maxabs@erase"]) < 1.0, "5.5: under occlusion and masking re-tuning changes no model by a point or more")
    tc_ = {(mo, k_, lev): -d(f"ttclean-clean@{mo}@{ds}@test@{k_}@{lev}") for k_, lev in TRAINTEST for mo in MODELS}
    claim(min(tc_.values()) > 0, f"5.5 {ds}: every retrained model is less accurate on clean images")
    claim(max(tc_, key=tc_.get) == ("kNN", "gaussian", "0.5") if ds == "kmnist" else max(tc_, key=tc_.get) == ("kNN", "patch", "16"),
          f"5.5 {ds}: the largest loss on clean images is that of kNN (noisy training images on KMNIST, occluded ones on EMNIST)")

# ------------------------------------------------------------------ Sect. 5.6: why the models react as they do
for ds in DS:
    cl_, gn_, pm_ = NB.loc[(ds, "test-only", "clean", 0.0)], NB.loc[(ds, "test-only", "gaussian", 0.5)], NB.loc[(ds, "test-only", "pixelmask", 0.5)]
    claim(gn_.rank_correlation > 0.9 and abs(gn_.nn3_true_label - cl_.nn3_true_label) < 0.05 and gn_.nn_distance > 1.3 * cl_.nn_distance,
          f"5.6 {ds}: under noise the distances grow, their order survives and the neighbours carry the true label as often")
    claim(pm_.nn_ink < (0.5 if ds == "kmnist" else 0.6) * cl_.nn_ink and pm_.nn3_kept < 0.1 and pm_.top_share > 2 * cl_.top_share,
          f"5.6 {ds}: under masking the neighbours are sparse images and the predictions concentrate (to a smaller degree on EMNIST)")
    claim(CN.loc[(ds, "test-only", "CNN", "pixelmask", 0.5)].top_share < CN.loc[(ds, "test-only", "kNN", "pixelmask", 0.5)].top_share, f"5.6 {ds}: the predictions of the CNN stay spread under masking")
    claim(NB.loc[(ds, "train-and-test", "pixelmask", 0.5)].nn_ink < pm_.nn_ink, f"5.6 {ds}: with masked training images the neighbours are sparser still")
    tc1_, tt1_ = NB.loc[(ds, "corrupted training set, clean queries", "gaussian", 0.5)], NB.loc[(ds, "train-and-test", "gaussian", 0.5)]
    claim(tc1_.accuracy < cl_.accuracy - 5 and tt1_.rank_correlation < gn_.rank_correlation and tt1_.nn3_kept < gn_.nn3_kept, f"5.6 {ds}: noise in the stored images harms kNN")
    o_ = occ[occ.dataset == ds].groupby(["model", "bin"], observed=True)[["n", "correct"]].sum()
    a_ = lambda mo, b_: 100 * o_.loc[(mo, b_), "correct"] / o_.loc[(mo, b_), "n"]  # noqa: E731
    claim(all(a_(mo, "<5%") > a_(mo, "5-25%") > a_(mo, "25-50%") > a_(mo, ">50%") for mo in MODELS), f"5.6 {ds}: accuracy under occlusion follows the erased ink for every model")

# ------------------------------------------------------------------ Sect. 5.7: ablations and checks
if HAS_K:
    ds = "kmnist"
    claim(sel[ds]["kNN"]["k"] == 3 and incl0(f"k1-selected@{ds}@id@f1") and lo(f"k1-selected@{ds}@test@f1") > 0, "5.7 KMNIST: k = 1 and the selected k are not separated in-distribution, and k = 1 is better on the official test split")
    claim(d(f"id-test@kNN@k=1@{ds}@f1") < d(f"id-test@kNN@{ds}@f1"), "Discussion: the gap of KMNIST is smaller for k = 1 than for the selected k")
if HAS_E:
    claim(float(mac["kbest@emnist@maxgap"]) < 1.0, "5.7 EMNIST: the selected k is the best or within a point of the best on both test sets")
for ds in DS:
    ks_ = sel[ds]["kNN"]["k"]
    kl_ = lambda k, kind, lev: d(f"loss@kNN@{ds}@test@{kind}@{lev}" if k == ks_ else f"loss@kNN@k={k}@{ds}@test@{kind}@{lev}")  # noqa: E731
    claim(kl_(1, "gaussian", "0.5") > kl_(21, "gaussian", "0.5"), f"5.7 {ds}: under noise a larger k loses less")
    claim(max(kl_(k, "pixelmask", "0.5") for k in KS) - min(kl_(k, "pixelmask", "0.5") for k in KS) < 4, f"5.7 {ds}: under masking k makes no difference")
    claim(float(mac[f"depth@{ds}@clean@maxdiff"]) < 1.0, f"5.7 {ds}: one, two and three layers differ by less than a point on clean images")
    claim(float(mac[f"depth@{ds}@erase@maxdiff"]) < 2.0 if ds == "kmnist" else float(mac[f"depth@{ds}@erase@maxdiff"]) > 4.0,
          f"5.7 {ds}: under occlusion and masking depth matters little on KMNIST and up to several points on EMNIST")
    dsel_ = len(sel[ds]["MLP"]["hidden"])
    dl_ = [d(f"loss@MLP@{ds}@test@gaussian@0.5" if dep == dsel_ else f"loss@MLP-d{dep}@{ds}@test@gaussian@0.5") for dep in (1, 2, 3)]
    claim(dl_[0] < dl_[1] < dl_[2], f"5.7 {ds}: the loss under Gaussian noise grows with the depth of the MLP")
    if f"loss@ResNet@{ds}@test@gaussian@0.5" in con.index:
        claim(lo(f"ResNet-CNN@{ds}@test@f1") > 0 and lo(f"ResNet-CNN@{ds}@id@f1") > 0, f"5.7 {ds}: the residual network is the most accurate model on clean images")
        claim(d(f"loss@ResNet@{ds}@test@gaussian@0.5") > 20, f"5.7 {ds}: the residual network loses much of its accuracy under Gaussian noise")
        claim(all(lo(f"loss@ResNet@{ds}@test@{k_}@{lev}") > max(hi(f"loss@{mo}@{ds}@test@{k_}@{lev}") for mo in ("MLP", "CNN")) for k_, lev in (("gaussian", "0.5"), ("pixelmask", "0.5"))),
              f"5.7 {ds}: the residual network loses more than both small networks under noise and under masking")
        g_ = lambda k_, w_: float(mac[f"bn@{ds}@{k_}@{w_}"])  # noqa: E731
        claim(g_("gaussian@0.5", "adapted") - g_("gaussian@0.5", "std") > 15 and g_("pixelmask@0.5", "adapted") - g_("pixelmask@0.5", "std") > 10
              and abs(g_("clean", "adapted") - g_("clean", "std")) < 1 and float(mac[f"bn@{ds}@agree"]) == 100.0 and float(mac[f"bn@{ds}@agreestress"]) == 100.0,
              f"5.7 {ds}: re-estimated normalisation statistics recover a large part of the loss of the residual network (same network, clean accuracy unchanged)")
        claim(30 <= float(mac[f"bn@{ds}@sharemin"]) and float(mac[f"bn@{ds}@sharemax"]) <= 55, f"5.7 {ds}: adaptation recovers between a third and a half of the loss under noise and masking")
        claim(g_("pixelmask@0.5", "adapted") < float(mac[f"st@{ds}@CNN@test@pixelmask@0.5"]), f"5.7 {ds}: with adapted statistics the residual network is still below the CNN under masking")
    else:
        claim(False, f"5.7 {ds}: the residual network has no results yet")

# ------------------------------------------------------------------ Appendix and counts
claim(int(mac["prim@all@nflip"]) == 0, "Appendix E: no primary contrast whose interval excludes zero changes its sign in a seed")
for ds in DS:
    claim(int(mac[f"hitcap@{ds}"]) == 0, f"4 {ds}: no network run reached the limit of 30 evaluations")
    claim(int(mac[f"lrmaxiter@{ds}"]) < 1000, f"4 {ds}: no logistic regression reached the limit of 1,000 iterations")
    claim(int(mac[f"lrext@{ds}@n"]) == 0, f"4 {ds}: the grid of C needed no extension")
    claim(int(mac[f"mlpext@{ds}@run"]) == 1, f"4 {ds}: the larger MLP was scored as a check")

# ------------------------------------------------------------------ round 1 of the review: glyph-variant share and initialisations
if HAS_K:
    sh_ = [float(mac[f"varg@kmnist@K{K}@CNN@share"]) for K in (8, 16, 32)]
    claim(sh_[0] < sh_[1] < sh_[2], "5.2 KMNIST: the share of the gap of the CNN that the variant mixture accounts for grows with K")
    claim(float(mac["varinit@kmnist@K32@CNN@max"]) - float(mac["varinit@kmnist@K32@CNN@min"]) < 0.5, "Appendix B: the initialisation moves the explained part of the CNN by little")

# ------------------------------------------------------------------ round 2 of the review
for ds in DS:
    G2 = lambda mo, kind, lev: con.loc[f"tt-to@{mo}@{ds}@test@{kind}@{lev}"]  # noqa: E731
    if ds == "kmnist":
        claim(abs(G2("MLP", "pixelmask", "0.5")["diff"]) < 2 and abs(G2("CNN", "pixelmask", "0.5")["diff"]) < 5, "5.5 KMNIST: under masking the small networks change little after retraining")
    else:
        claim(G2("CNN", "pixelmask", "0.5")["diff"] > 0.75 * d(f"loss@CNN@{ds}@test@pixelmask@0.5") and G2("MLP", "pixelmask", "0.5").lo > 0,
              "5.5 EMNIST: under masking the CNN recovers most of its loss and the MLP gains a little")
    claim(G2("kNN", "patch", "16").lo > 10 and all(G2(mo, "patch", "16")["diff"] >= G2("kNN", "patch", "16")["diff"] - 1 for mo in ("MLP", "CNN")),
          f"6 {ds}: under occlusion kNN recovers part of its loss and the networks as much or more")
    claim(abs(float(mac[f"bn@{ds}@clean@adapted"]) - float(mac[f"bn@{ds}@clean@std"])) <= 0.5, f"5.7 {ds}: adaptation leaves clean accuracy within half a point")

# ------------------------------------------------------------------ round 3 of the review
for ds in DS:
    st_ = lambda mo: float(mac[f"st@{ds}@{mo}@test@gaussian@0.5"])  # noqa: E731
    claim(all(st_("kNN") > st_(mo) for mo in MODELS if mo != "kNN") and d(f"loss@kNN@{ds}@test@gaussian@0.5") < 3,
          f"6 {ds}: under test-time noise kNN keeps the highest accuracy and loses little")
if HAS_K:
    claim(incl0("lossdiff@NC-kNN@kmnist@test@gaussian@0.5") and float(mac["st@kmnist@NC@test@clean"]) < float(mac["st@kmnist@kNN@test@clean"]) - 20,
          "6 KMNIST: NC loses as little as kNN under noise, from a much lower level")

# ------------------------------------------------------------------ round 4 of the review
STRONG = [("gaussian", "0.3"), ("gaussian", "0.5"), ("saltpepper", "0.2"), ("saltpepper", "0.3")]
for ds in DS:
    stv = lambda mo, k_, lev: float(mac[f"st@{ds}@{mo}@test@{k_}@{lev}"])  # noqa: E731
    claim(all(stv("kNN", k_, lev) > max(stv(mo, k_, lev) for mo in MODELS if mo != "kNN") for k_, lev in STRONG),
          f"6 {ds}: under strong test-time noise (sigma >= 0.3, p >= 0.2) kNN keeps the highest accuracy")
    claim(hi(f"kNN-CNN@{ds}@stress_test@gaussian@0.1") < 0 and (hi(f"kNN-CNN@{ds}@stress_test@saltpepper@0.05") < 0 if ds == "emnist" else incl0(f"kNN-CNN@{ds}@stress_test@saltpepper@0.05")),
          f"6 {ds}: at sigma = 0.1 the CNN is ahead of kNN (interval), and at p = 0.05 ahead on EMNIST and not separated on KMNIST")
    claim(all(lo(f"kNN-{mo}@{ds}@stress_test@{k_}@{lev}" if MODELS.index("kNN") < MODELS.index(mo) else f"{mo}-kNN@{ds}@stress_test@{k_}@{lev}") > 0
              if MODELS.index("kNN") < MODELS.index(mo) else hi(f"{mo}-kNN@{ds}@stress_test@{k_}@{lev}") < 0
              for mo in MODELS if mo != "kNN" for k_, lev in STRONG), f"6 {ds}: under strong noise kNN is ahead of every model (interval)")
    claim(all(d(f"loss@{mo}@{ds}@test@{k_}@{CORR[k_][-1]}") > 30 for mo in ("MLP", "CNN") for k_ in ("gaussian", "saltpepper"))
          and all(d(f"loss@kNN@{ds}@test@{k_}@{lev}") < 3 for k_ in ("gaussian", "saltpepper") for lev in CORR[k_]),
          f"3 {ds}: under additive noise kNN loses less than three points at every severity and each small network more than 30 at the highest")
    claim(all(d(f"loss@kNN@{ds}@test@pixelmask@0.5") > 1.5 * d(f"loss@{mo}@{ds}@test@pixelmask@0.5") for mo in ("MLP", "CNN")),
          f"3 {ds}: under masking kNN loses far more than the small networks")
