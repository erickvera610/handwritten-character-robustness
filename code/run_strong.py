"""A stronger reference network for Paper B, one dataset per process.

    DATASET=kmnist python code/run_strong.py        (after code/run_images.py)

Question: does the gap between the in-distribution test set and the official test split persist for a network
that is closer to the published accuracy level than the small CNN of the study? A residual network with eight
weight layers (a 3 x 3 stem with 16 channels, three residual blocks with 16, 32 and 64 channels, the second and
third with stride 2, batch normalisation, global average pooling and a linear layer; 77,754 parameters for ten
classes) is trained on the full training set with one fixed recipe, chosen before any run and not tuned:
stochastic gradient descent with Nesterov momentum 0.9, weight decay 5e-4, batches of 128, twelve passes over
the training set, a one-cycle learning-rate schedule with a peak of 0.1, and random shifts of up to two pixels
in each direction as the only augmentation. There is no early stopping: the weights after the last update are
used, and the validation accuracy is only recorded. Three seeds.
The network is evaluated on the validation set, the in-distribution test set, the official test split and the
clean and corrupted stress subsets (the corruption patterns of the same seed as in code/run_images.py).
Rows go to results/runs_<dataset>.csv (experiment strong, model ResNet) and the predicted labels to
$CS_WORKDIR/.cache/paperB/preds/<dataset>__strong__s<seed>__f1.npz. Finished seeds are skipped.
"""
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.environ["PAPER_B_DIR"], "code")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import img_data as ID  # noqa: E402
import img_experiments as IX  # noqa: E402

W = os.environ["CS_WORKDIR"]
DATA = os.path.join(W, ".cache", "data")
B_RES = os.path.join(ROOT, "results")
B_CACHE = os.path.join(W, ".cache", "paperB")
ds = os.environ["DATASET"]
RUNS = os.path.join(B_RES, f"runs_{ds}.csv")
WIDTHS, EPOCHS, BATCH, PEAK_LR, WEIGHT_DECAY, SHIFT = (16, 32, 64), 12, 128, 0.1, 5e-4, 2
torch.set_num_threads(int(os.environ.get("B_THREADS", "1")))


class Block(nn.Module):
    def __init__(self, n_in, n_out, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(n_in, n_out, 3, stride, 1, bias=False), nn.BatchNorm2d(n_out)
        self.c2, self.b2 = nn.Conv2d(n_out, n_out, 3, 1, 1, bias=False), nn.BatchNorm2d(n_out)
        self.short = None if stride == 1 and n_in == n_out else nn.Sequential(nn.Conv2d(n_in, n_out, 1, stride, bias=False), nn.BatchNorm2d(n_out))

    def forward(self, x):
        y = self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))
        return torch.relu(y + (x if self.short is None else self.short(x)))


class ResNet8(nn.Module):
    def __init__(self, n_out, widths=WIDTHS):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU())
        self.blocks = nn.Sequential(Block(widths[0], widths[0], 1), Block(widths[0], widths[1], 2), Block(widths[1], widths[2], 2))
        self.fc = nn.Linear(widths[2], n_out)

    def forward(self, x):
        return self.fc(self.blocks(self.stem(x.view(-1, 1, 28, 28))).mean(dim=(2, 3)))


def shifted(xb, gen):
    """Every image moved by an independent offset of -SHIFT .. SHIFT pixels in each direction (zero padding)."""
    n = len(xb)
    pad = nn.functional.pad(xb.view(n, 28, 28), (SHIFT, SHIFT, SHIFT, SHIFT))
    oy = torch.randint(0, 2 * SHIFT + 1, (n,), generator=gen)
    ox = torch.randint(0, 2 * SHIFT + 1, (n,), generator=gen)
    rows = (oy[:, None] + torch.arange(28))[:, :, None]
    cols = (ox[:, None] + torch.arange(28))[:, None, :]
    return pad[torch.arange(n)[:, None, None], rows, cols]


def predict(net, x, bs=2000):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(x), bs):
            out.append(net(torch.from_numpy(x[s:s + bs])).argmax(1).numpy())
    return np.concatenate(out)


t0 = time.time()
d = ID.load(ds, DATA)
nc = len(d["classes"])
xt, yt = torch.from_numpy(d["xtr"]), torch.from_numpy(d["ytr"])
steps = EPOCHS * int(np.ceil(len(xt) / BATCH))
for seed in IX.SEEDS:
    out = IX.pred_path(B_CACHE, ds, "strong", seed, "f1")
    if os.path.exists(out):
        continue
    t1, c1 = time.time(), time.process_time()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    net = ResNet8(nc)
    opt = torch.optim.SGD(net.parameters(), lr=PEAK_LR, momentum=0.9, nesterov=True, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=PEAK_LR, total_steps=steps)
    trace = []
    for ep in range(EPOCHS):
        net.train()
        order = torch.randperm(len(xt), generator=gen)
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            opt.zero_grad()
            nn.functional.cross_entropy(net(shifted(xt[b], gen)), yt[b]).backward()
            opt.step()
            sched.step()
        trace.append(round(float((predict(net, d["xva"]) == d["yva"]).mean()), 4))
        print(ds, "seed", seed, "epoch", ep + 1, "validation accuracy", trace[-1], round(time.time() - t1), "s", flush=True)
    secs, cpu = time.time() - t1, time.process_time() - c1
    preds = {"ResNet__val": predict(net, d["xva"]), "ResNet__id": predict(net, d["xid"]), "ResNet__test": predict(net, d["xte"])}
    for name, (xs, _) in IX.stress_sets(d, ds, seed).items():
        preds[f"ResNet__{name}"] = predict(net, xs)
    IX.save_preds(preds, out)
    info = {"fit_cpu": cpu, "epochs": EPOCHS, "updates": steps, "evals": EPOCHS, "best_eval": int(np.argmax(trace)) + 1, "period": steps // EPOCHS, "hit_cap": 0, "val_acc": trace[-1]}
    cfg = {"widths": list(WIDTHS), "epochs": EPOCHS, "peak_lr": PEAK_LR, "weight_decay": WEIGHT_DECAY, "shift": SHIFT, "validation_trace": trace}
    IX.append([IX.run_row(ds, "strong", 1.0, seed, "ResNet", cfg, secs, info, len(xt), len(d["xva"]))], RUNS)
    print(ds, "seed", seed, "done", round(time.time() - t0), "s | id", round(IX.acc(d["yid"], preds["ResNet__id"]), 4), "| official test",
          round(IX.acc(d["yte"], preds["ResNet__test"]), 4), "| parameters", sum(p.numel() for p in net.parameters()), flush=True)
print(ds, "STRONG DONE", round(time.time() - t0), "s", flush=True)
