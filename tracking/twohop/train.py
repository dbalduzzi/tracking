"""Experiment 8 (explaining a chain of statements): training the networks: cross-entropy at the answer
positions only; AdamW at 1e-3 with 200 warm-up steps and weight decay 0.01, batches of 64 fresh episodes,
gradients clipped at 1, 26,000 steps, checkpoints at CKPTS (under CACHE/exp8/models/); accuracy by number of
hops on 512 held-out episodes every 250 steps (exp8/train)."""

import time

import numpy as np
import torch

from .. import settings
from ..transformer import Transformer
from . import data as D

CKPTS = settings.by_mode((0, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 14000,
                          20000, 26000), (0, 100, 300, 600))
BATCH = 64
LR = 1e-3


def tag(cond, arch, L, seed):
    """A network's name, such as 'chain_attn3_s0'."""
    return f"{cond}_{arch}{L}_s{seed}"


def model_path(cond, arch, L, seed, step):
    """Where checkpoint `step` of a network is saved."""
    return settings.path("exp8", "models", f"{tag(cond, arch, L, seed)}_{step}.pt")


def load(cond, arch, L, seed, step):
    """A checkpoint, in evaluation mode, without gradients."""
    model = Transformer(D.VOCAB, D.T, n_layers=L, mlp=(arch == "mlp"))
    model.load_state_dict(torch.load(model_path(cond, arch, L, seed, step), weights_only=True))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def evalset(cond, n=512):
    """The held-out episodes' tokens and their questions (episode, position, hops, answer)."""
    rng = np.random.default_rng([999, D.CONDS.index(cond)])
    episodes = [D.episode(cond, rng) for _ in range(n)]
    X = np.full((n, D.T), D.SEP, dtype=np.int64)
    rows = []
    for b, e in enumerate(episodes):
        X[b, :len(e["toks"])] = e["toks"]
        for pos, k, a, ans in e["qs"]:
            rows.append((b, pos, k, ans))
    return torch.as_tensor(X), rows


def evaluate(model, X, rows):
    """The loss and accuracy on the questions of each number of hops."""
    with torch.no_grad():
        logits = model(X)
    out = {}
    for k in (1, 2, 3):
        questions = [x for x in rows if x[2] == k]
        if questions:
            b, pos, y = (torch.tensor([x[i] for x in questions]) for i in (0, 1, 3))
            out[f"nll{k}"] = float(torch.nn.functional.cross_entropy(logits[b, pos], y))
            out[f"acc{k}"] = float((logits[b, pos].argmax(-1) == y).float().mean())
    return out


def train(cond, arch, L, seed, steps=CKPTS[-1]):
    """Train one network (arch 'attn' or 'mlp', L layers), saving its checkpoints; returns its history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, D.CONDS.index(cond), L, 7])
    Xe, rows = evalset(cond)
    model = Transformer(D.VOCAB, D.T, n_layers=L, mlp=(arch == "mlp"))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    hist = []
    t0 = time.time()
    for it in range(steps + 1):
        if it in CKPTS or it == steps:
            torch.save(model.state_dict(), model_path(cond, arch, L, seed, it))
        if it % 250 == 0 or it == steps:
            hist.append(dict(evaluate(model, Xe, rows), step=it))
        if it == steps:
            break
        X, before_answer = D.batch(cond, rng, BATCH)
        X, before_answer = torch.as_tensor(X), torch.as_tensor(before_answer)
        for group in opt.param_groups:
            group["lr"] = LR * min(1.0, (it + 1) / 200)
        logprobs = model(X)[:, :-1].log_softmax(-1)
        nll = -logprobs.gather(-1, X[:, 1:, None])[..., 0]
        mask = before_answer[:, :-1].float()
        loss = (nll * mask).sum() / mask.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return dict(cond=cond, arch=arch, L=L, seed=seed, hist=hist, seconds=time.time() - t0)
