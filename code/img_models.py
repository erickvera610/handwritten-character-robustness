"""Classifiers for Paper B.

  * NC   nearest class centroid (baseline)
  * LR   multinomial logistic regression (required classical model)
  * kNN  k-nearest neighbours, Euclidean distance on raw pixels (track model)
  * MLP  1-3 hidden-layer perceptron (required neural model)
  * CNN  small LeNet-style convolutional network (reference extension,
         one fixed architecture)
Six hyperparameter configurations for LR, kNN and MLP.
Every run uses one thread (B_THREADS, OPENBLAS_NUM_THREADS, OMP_NUM_THREADS).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid, NearestNeighbors
from torch import nn

torch.set_num_threads(int(os.environ.get("B_THREADS", "1")))

GRIDS = {
    "LR": [{"C": c} for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)],
    "kNN": [{"k": k} for k in (1, 3, 5, 7, 11, 21)],
    "MLP": [{"hidden": h} for h in ((128,), (256,), (512,), (128, 128), (256, 256), (512, 512))],
}
MLP_EXTENSION = {"hidden": (1024, 1024)}  # tried when the largest architecture of the grid is selected
K_MAX = 21
LR_MAX_ITER = 1000


def schedule(n_train, batch=128):
    """Training budget of the networks, defined in optimiser updates so that small training sets are not
    under-trained: batches of 128, validation accuracy every `period` updates (one epoch, but at least 200
    updates), early stopping after three evaluations without improvement, at most 30 evaluations."""
    per_epoch = int(np.ceil(n_train / batch))
    return {"batch": batch, "period": max(per_epoch, 200), "max_periods": 30, "patience": 3}


# ----------------------------------------------------------------------------
class KNNVoter:
    """One neighbour search (K_MAX neighbours) serves every k <= K_MAX.

    Majority vote with uniform weights; ties go to the smallest class index,
    as in scikit-learn's KNeighborsClassifier.
    """

    def __init__(self, xtr, ytr, n_classes):
        self.nn = NearestNeighbors(n_neighbors=K_MAX, algorithm="brute", n_jobs=1).fit(xtr)
        self.ytr, self.c = ytr, n_classes

    def neighbours(self, x, chunk=4000):
        out = []
        for s in range(0, len(x), chunk):
            out.append(self.nn.kneighbors(x[s:s + chunk], return_distance=False))
        return self.ytr[np.vstack(out)]

    def vote(self, nlab, k):
        votes = np.zeros((len(nlab), self.c), dtype=np.int32)
        rows = np.repeat(np.arange(len(nlab)), k)
        np.add.at(votes, (rows, nlab[:, :k].ravel()), 1)
        return votes.argmax(axis=1)


# ----------------------------------------------------------------------------
class MLPNet(nn.Module):
    def __init__(self, n_in, hidden, n_out, dropout=0.2):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNNNet(nn.Module):
    """LeNet-style: conv5-16, pool, conv5-32, pool, fc128, dropout, out."""

    def __init__(self, n_out):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2))
        self.h = nn.Sequential(nn.Flatten(), nn.Linear(32 * 4 * 4, 128), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):
        return self.h(self.f(x.view(-1, 1, 28, 28)))


class TorchClassifier:
    """Adam (learning rate 1e-3), budget and early stopping as in `schedule`; the weights of the evaluation with
    the best validation accuracy are kept."""

    def __init__(self, kind, n_classes, seed, hidden=None, lr=1e-3):
        self.kind, self.c, self.seed, self.hidden, self.lr = kind, n_classes, seed, hidden, lr

    def fit(self, xtr, ytr, xva, yva):
        sch = schedule(len(xtr))
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = MLPNet(784, self.hidden, self.c) if self.kind == "MLP" else CNNNet(self.c)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()
        xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr)
        best, best_state, bad = -1.0, None, 0
        self.updates, self.evals, self.best_eval, self.trace = 0, 0, 0, []
        order, pos = torch.from_numpy(rng.permutation(len(xtr))), 0
        stop = False
        while not stop:
            self.model.train()
            for _ in range(sch["period"]):
                if pos >= len(order):  # a new pass over the training set, reshuffled
                    order, pos = torch.from_numpy(rng.permutation(len(xtr))), 0
                b = order[pos:pos + sch["batch"]]
                pos += sch["batch"]
                opt.zero_grad()
                loss = loss_fn(self.model(xt[b]), yt[b])
                loss.backward()
                opt.step()
                self.updates += 1
            acc = float((self.predict(xva) == yva).mean())
            self.evals += 1
            self.trace.append(round(acc, 4))
            if acc > best + 1e-4:
                best, bad, self.best_eval = acc, 0, self.evals
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
            stop = bad >= sch["patience"] or self.evals >= sch["max_periods"]
        self.model.load_state_dict(best_state)
        self.val_acc = best
        self.period, self.hit_cap = sch["period"], self.evals >= sch["max_periods"] and bad < sch["patience"]
        self.epochs = self.updates * sch["batch"] / len(xtr)
        return self

    def predict(self, x, bs=4096):
        self.model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(x), bs):
                out.append(self.model(torch.from_numpy(x[s:s + bs])).argmax(1).numpy())
        return np.concatenate(out)


# ----------------------------------------------------------------------------
def fit(name, cfg, seed, xtr, ytr, xva, yva, n_classes):
    """Return (predict function, wall-clock seconds, info). info holds the process CPU seconds of the fit and, for
    the networks, the updates, evaluations and passes over the training set that were run."""
    t0, c0 = time.time(), time.process_time()
    info = {}
    if name == "NC":
        m = NearestCentroid().fit(xtr, ytr)
        pred = m.predict
    elif name == "LR":
        m = LogisticRegression(C=cfg["C"], max_iter=LR_MAX_ITER, tol=1e-4).fit(xtr, ytr)
        info["n_iter"] = int(np.max(m.n_iter_))
        pred = m.predict
    elif name == "kNN":
        m = KNNVoter(xtr, ytr, n_classes)
        k = cfg["k"]
        pred = lambda x, m=m, k=k: m.vote(m.neighbours(x), k)
        info["voter"] = m
    elif name in ("MLP", "CNN"):
        m = TorchClassifier(name, n_classes, seed, hidden=cfg.get("hidden")).fit(xtr, ytr, xva, yva)
        info.update({"epochs": m.epochs, "updates": m.updates, "evals": m.evals, "best_eval": m.best_eval,
                     "period": m.period, "hit_cap": int(m.hit_cap), "val_acc": m.val_acc})
        pred = m.predict
    else:
        raise ValueError(name)
    info["fit_cpu"] = time.process_time() - c0
    return pred, time.time() - t0, info
