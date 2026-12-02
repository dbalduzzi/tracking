"""Experiment 1 (induction heads): training the small networks.

The loss is next-token cross-entropy at the positions after triggers only, so the network is trained to
predict each trigger's continuation. AdamW at 1e-3 with 200 warm-up steps and weight decay 0.01, batches
of 32 fresh sequences, gradients clipped at 1. Checkpoints are kept at CKPTS (and every 2,000 steps
beyond them in the longer runs) under CACHE/exp1/models/; `train` returns the test loss every 100 steps.
"""

import time

import numpy as np
import torch

from .. import settings
from . import data as D
from ..transformer import Transformer

CKPTS = (0, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000)
BATCH = 32
LR = 1e-3


def checkpoints(steps):
    """The checkpoints of a run of `steps` updates."""
    extra = range(max(CKPTS) + 2000, steps + 1, 2000)
    return sorted({c for c in CKPTS if c <= steps} | set(extra) | {steps})


def model_path(cond, arch, seed, step):
    """Where checkpoint `step` of a run is saved."""
    return settings.path("exp1", "models", f"{cond}_{arch}_s{seed}_{step}.pt")


def loss_on(model, x):
    """Mean next-token cross-entropy at the positions after triggers."""
    logits = model(x)
    after_trigger = x[:, :-1] < D.N_KEYS
    logprobs = logits[:, :-1].log_softmax(-1)
    nll = -logprobs.gather(-1, x[:, 1:, None])[..., 0]
    return (nll * after_trigger).sum() / after_trigger.sum()


def train(cond, arch, seed, steps):
    """Train one network (arch 'attn', attention-only, or 'mlp'), saving its checkpoints; returns the test
    loss every 100 steps and the time taken."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, D.CONDS.index(cond), 7])
    test = torch.as_tensor(D.batch(cond, np.random.default_rng([999, D.CONDS.index(cond)]), 256))
    model = Transformer(D.VOCAB, D.T, mlp=(arch == "mlp"))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    keep = set(checkpoints(steps))
    hist = []
    t0 = time.time()
    for it in range(steps + 1):
        if it in keep:
            torch.save(model.state_dict(), model_path(cond, arch, seed, it))
        if it % 100 == 0:
            with torch.no_grad():
                hist.append((it, float(loss_on(model, test))))
        if it == steps:
            break
        x = torch.as_tensor(D.batch(cond, rng, BATCH))
        for group in opt.param_groups:
            group["lr"] = LR * min(1.0, (it + 1) / 200)
        loss = loss_on(model, x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return dict(cond=cond, arch=arch, seed=seed, steps=steps, hist=hist, seconds=time.time() - t0)


def load(cond, arch, seed, step):
    """A checkpoint, in evaluation mode, without gradients."""
    model = Transformer(D.VOCAB, D.T, mlp=(arch == "mlp"))
    model.load_state_dict(torch.load(model_path(cond, arch, seed, step), weights_only=True))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
