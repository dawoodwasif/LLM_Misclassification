"""Shared utilities for the CSUR revision experiments on FEVER.

Label ids follow pietrolesci/nli_fever: 0=SUPPORTS, 1=NOT ENOUGH INFO, 2=REFUTES.
(The paper's tables use 0=SUP, 1=REF, 2=NEI; we always write class *names* to
outputs so the two orderings can never be confused.)
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np
import torch
from torch.nn import functional as F

CLASS_NAMES = {0: "SUPPORTS", 1: "NEI", 2: "REFUTES"}
REFUTES_ID = 2


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_fever_splits(n_train: int, n_val: int, n_test: int, seed: int = 0):
    """Train subset from nli_fever/train; val and test are disjoint subsets of nli_fever/dev.

    nli_fever's column names are swapped: `premise` holds the short claim and
    `hypothesis` holds the retrieved evidence. We feed (evidence, claim) as the pair.
    """
    from datasets import load_dataset

    ds = load_dataset("pietrolesci/nli_fever")
    train = ds["train"].filter(lambda e: e["label"] in (0, 1, 2))
    dev = ds["dev"].filter(lambda e: e["label"] in (0, 1, 2))
    rng = np.random.default_rng(seed)
    tr_idx = rng.permutation(len(train))[:n_train]
    dv_idx = rng.permutation(len(dev))
    return (
        train.select(tr_idx.tolist()),
        dev.select(dv_idx[:n_val].tolist()),
        dev.select(dv_idx[n_val:n_val + n_test].tolist()),
    )


def tokenize(ds, tokenizer, max_len: int):
    def f(b):
        t = tokenizer(b["hypothesis"], b["premise"], truncation="only_first", max_length=max_len)
        t["labels"] = b["label"]
        return t

    return ds.map(f, batched=True, remove_columns=ds.column_names)


def make_loader(tok_ds, tokenizer, bs: int, shuffle: bool = False):
    from transformers import DataCollatorWithPadding

    return torch.utils.data.DataLoader(
        tok_ds, batch_size=bs, shuffle=shuffle, collate_fn=DataCollatorWithPadding(tokenizer)
    )


def _inputs(batch, device):
    return {k: v.to(device) for k, v in batch.items() if k != "labels"}


# --------------------------------------------------------------------------
# Indicators
# --------------------------------------------------------------------------
@torch.no_grad()
def collect_logits(model, loader, device="cpu"):
    model.eval()
    L, Y = [], []
    for b in loader:
        L.append(model(**_inputs(b, device)).logits.float().cpu())
        Y.append(b["labels"])
    return torch.cat(L), torch.cat(Y)


def output_space_scores(logits: torch.Tensor) -> Dict[str, np.ndarray]:
    """All returned scores are oriented so that HIGHER = MORE LIKELY MISCLASSIFIED."""
    p = F.softmax(logits, -1)
    top2 = torch.topk(p, 2, -1).values
    lse = torch.logsumexp(logits, -1)
    return {
        "msp": p.max(-1).values.numpy(),                                    # raw confidence (for HC counts)
        "risk_msp": (1 - p.max(-1).values).numpy(),
        "risk_margin": (-(top2[:, 0] - top2[:, 1])).numpy(),
        "risk_entropy": (-(p * p.clamp_min(1e-12).log()).sum(-1)).numpy(),
        # Energy E(x) = -logsumexp(z) (Liu et al., 2020): higher energy = lower density = riskier.
        "risk_energy": (-lse).numpy(),
        "logsumexp": lse.numpy(),                                           # = -E, the "negative energy" ID score
        "max_logit": logits.max(-1).values.numpy(),
        "pred": p.argmax(-1).numpy(),
    }


@torch.no_grad()
def mc_dropout(model, loader, T: int = 10, device="cpu"):
    """MCD-Var = variance of the max-prob across passes; MCD-MI = mutual information (BALD)."""
    model.train()  # enables dropout
    var, mi = [], []
    for b in loader:
        x = _inputs(b, device)
        P = torch.stack([F.softmax(model(**x).logits.float(), -1) for _ in range(T)])  # [T,B,C]
        pm = P.mean(0)
        H = -(pm * pm.clamp_min(1e-12).log()).sum(-1)
        Hs = -(P * P.clamp_min(1e-12).log()).sum(-1).mean(0)
        var.append(P.max(-1).values.var(0).cpu())
        mi.append((H - Hs).cpu())
    model.eval()
    return torch.cat(var).numpy(), torch.cat(mi).numpy()


def gran(model, loader, use_gold: bool, device="cpu"):
    """GraN: per-token-averaged L2 norm of d CE(f(x), target) / d input-embeddings.

    target = predicted label (GraN-Pred, deployable) or gold label (GraN-Gold, oracle).
    Computed in eval mode (dropout off) so the score is deterministic.
    Also returns the logit-space gradient norm ||softmax(z) - onehot(target)||_2, which is the
    part of the input gradient that does not depend on the network Jacobian.
    """
    model.eval()
    emb = model.get_input_embeddings()
    out, out_logit = [], []
    for b in loader:
        x = _inputs(b, device)
        ids = x.pop("input_ids")
        e = emb(ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=e, **x).logits.float()
        tgt = b["labels"].to(device) if use_gold else logits.argmax(-1).detach()
        # sum of per-example losses -> per-example gradients are independent
        loss = F.cross_entropy(logits, tgt, reduction="sum")
        g = torch.autograd.grad(loss, e)[0]
        m = x["attention_mask"].float()
        out.append(((g.norm(dim=-1) * m).sum(-1) / m.sum(-1).clamp_min(1)).detach().cpu())
        p = F.softmax(logits.detach(), -1)
        out_logit.append((p - F.one_hot(tgt, p.size(-1)).float()).norm(dim=-1).cpu())
    return torch.cat(out).numpy(), torch.cat(out_logit).numpy()


# --------------------------------------------------------------------------
# Post-hoc calibration (fit on validation logits, applied to test logits)
# --------------------------------------------------------------------------
def _lbfgs(params, closure, iters=200):
    opt = torch.optim.LBFGS(params, lr=0.1, max_iter=iters, line_search_fn="strong_wolfe")
    opt.step(closure)


def fit_temperature(logits, y):
    logT = torch.zeros((), requires_grad=True)

    def c():
        if logT.grad is not None:
            logT.grad.zero_()
        l = F.cross_entropy(logits / logT.exp(), y)
        l.backward()
        return l

    _lbfgs([logT], c)
    T = float(logT.exp())
    return lambda z: z / T, {"T": T}


def fit_vector_scaling(logits, y):
    C = logits.size(1)
    w = torch.ones(C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)

    def c():
        for t in (w, b):
            if t.grad is not None:
                t.grad.zero_()
        l = F.cross_entropy(logits * w + b, y)
        l.backward()
        return l

    _lbfgs([w, b], c)
    W, B = w.detach().clone(), b.detach().clone()
    return lambda z: z * W + B, {"w": W.tolist(), "b": B.tolist()}


def fit_dirichlet(logits, y, lam: float = 1e-2):
    """Dirichlet calibration (Kull et al., 2019): z' = W log softmax(z) + b, with ODIR regularisation."""
    C = logits.size(1)
    W = torch.eye(C, requires_grad=True)
    b = torch.zeros(C, requires_grad=True)
    lp = F.log_softmax(logits, -1)
    off = ~torch.eye(C, dtype=torch.bool)

    def c():
        for t in (W, b):
            if t.grad is not None:
                t.grad.zero_()
        l = F.cross_entropy(lp @ W.T + b, y) + lam * (W[off] ** 2).mean() + lam * (b ** 2).mean()
        l.backward()
        return l

    _lbfgs([W, b], c)
    Wd, bd = W.detach().clone(), b.detach().clone()
    return lambda z: F.log_softmax(z, -1) @ Wd.T + bd, {"W": Wd.tolist(), "b": bd.tolist()}


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    tot = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        if m.any():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(tot)


def nll(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(F.cross_entropy(logits, y))


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
