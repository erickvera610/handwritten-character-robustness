"""Why does the residual network fail under corruption? A check of batch normalisation (Paper B, one dataset per process).

    DATASET=kmnist python code/run_strong_bn.py        (after code/run_strong.py)

The residual network of code/run_strong.py normalises every layer with statistics of the clean training images
(batch normalisation, running estimates used at test time). A corruption that changes the ink and background
statistics of the input moves the activations away from these estimates. The check: the network of seed 0 is trained
again with the same recipe and seed (its validation trace and its predictions are compared with the stored run, so
that it is the same network), and every corrupted stress subset of the official test split is classified twice:
  * standard: the stored running statistics (as in the study);
  * adapted: the running statistics of every batch-normalisation layer are re-estimated on the corrupted images of
    the subset itself (one pass, cumulative average, no labels, weights unchanged), as in test-time adaptation of
    batch normalisation (Schneider et al., 2020). The clean subset is adapted the same way as a control.
If adapting the statistics restores most of the accuracy, the loss comes from the normalisation statistics and not
from the learned features. Output: results/strong_bn_<dataset>.csv (one row per stress set).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
# the network, its training recipe and the prediction helper of code/run_strong.py (its definitions only)
_src = open(os.path.join(HERE, "run_strong.py"), encoding="utf-8").read().split("\nt0 = time.time()")[0]
exec(compile(_src, os.path.join(HERE, "run_strong.py"), "exec"))  # noqa: S102  defines ResNet8, shifted, predict, ID, IX, ...

SEED = 0
t0 = time.time()
d = ID.load(ds, DATA)  # noqa: F821
nc = len(d["classes"])
xt, yt = torch.from_numpy(d["xtr"]), torch.from_numpy(d["ytr"])
steps = EPOCHS * int(np.ceil(len(xt) / BATCH))  # noqa: F821
torch.manual_seed(SEED)
gen = torch.Generator().manual_seed(10_000 + SEED)
net = ResNet8(nc)  # noqa: F821
opt = torch.optim.SGD(net.parameters(), lr=PEAK_LR, momentum=0.9, nesterov=True, weight_decay=WEIGHT_DECAY)  # noqa: F821
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=PEAK_LR, total_steps=steps)  # noqa: F821
for ep in range(EPOCHS):  # noqa: F821
    net.train()
    order = torch.randperm(len(xt), generator=gen)
    for s in range(0, len(order), BATCH):  # noqa: F821
        b = order[s:s + BATCH]  # noqa: F821
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(shifted(xt[b], gen)), yt[b]).backward()  # noqa: F821
        opt.step()
        sched.step()
    print(ds, "epoch", ep + 1, round(time.time() - t0), "s", flush=True)  # noqa: F821
state = {k: v.clone() for k, v in net.state_dict().items()}
stored = np.load(IX.pred_path(B_CACHE, ds, "strong", SEED, "f1"))  # noqa: F821
same = float(np.mean(predict(net, d["xte"]) == stored["ResNet__test"]))  # noqa: F821
print(ds, "agreement with the stored run on the official test split", round(same, 4), flush=True)  # noqa: F821


def adapted_predict(x):
    net.load_state_dict(state)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # cumulative average over the pass
    net.train()
    with torch.no_grad():
        for s in range(0, len(x), 500):
            net(torch.from_numpy(x[s:s + 500]))
    p = predict(net, x)  # noqa: F821
    net.load_state_dict(state)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 0.1
    return p


rows = []
for name, (xs, ys) in IX.stress_sets(d, ds, SEED).items():  # noqa: F821
    if not name.startswith("stress_test_"):
        continue
    net.load_state_dict(state)
    p_std = predict(net, xs)  # noqa: F821
    p_ad = adapted_predict(xs)
    kind = name[len("stress_test_"):]
    rows.append({"dataset": ds, "set": kind, "n": len(ys), "acc_standard": 100 * float(np.mean(p_std == ys)),  # noqa: F821
                 "acc_adapted": 100 * float(np.mean(p_ad == ys)),
                 "agreement_with_stored": float(np.mean(p_std == stored[f"ResNet__{name}"])),
                 "agreement_official_test": same})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(B_RES, f"strong_bn_{ds}.csv"), index=False)  # noqa: F821
print(ds, "STRONG BN DONE", round(time.time() - t0), "s", flush=True)  # noqa: F821
