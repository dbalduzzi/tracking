"""Experiment 4 (not every centre tracks): training the networks on the interleaved streams (also used by
Experiment 7).

Variants: base (2 blocks, layer norm, MLP, noise 0.5); noln; nomlp; L1; L3 (one or three blocks);
lownoise (observation noise 0.05); walks (the oscillator replaced by a second random walk). Adam at 1e-3,
a cosine to 1e-4, 10,000 steps of 32 fresh sequences, float32, gradients clipped at 1. The initial and
final parameters are saved (float64) with a validation log: per source, the network's mean squared error
against the optimal (Kalman) prediction's, over the second half of each sequence (cached as exp4/train).
"""

import math
import time

import numpy as np
import torch

from .. import settings
from . import model as M
from . import task as tk
from .sites import model_path

BATCH = 32

VARIANTS = dict(
    base=dict(),
    noln=dict(ln=False),
    nomlp=dict(mlp=False),
    L1=dict(L=1),
    L3=dict(L=3),
    lownoise=dict(task="lownoise"),
    walks=dict(task="walks"),
)


def val_set(task, n=512):
    """The validation sequences and the optimal filter's prediction of every value."""
    rng = np.random.default_rng(99)
    data = tk.sample(rng, n, task)
    kalman_mean = np.zeros_like(data["x"])
    for b in range(n):
        kalman_mean[b] = tk.kalman(data["src"][b], data["x"][b], task)[0]
    return data, kalman_mean


def evaluate(params, cfg, data, kalman_mean):
    """Per source, the network's and the filter's mean squared error over the second half of each sequence."""
    with torch.no_grad():
        y = M.predict(params, cfg, torch.as_tensor(data["src"]),
                      torch.as_tensor(data["x"], dtype=torch.float32)).double().numpy()
    out = {}
    half = slice(tk.NOBS // 2, tk.NOBS)
    for s in range(tk.NSRC):
        select = data["src"][:, half] == s
        network = ((y[:, half] - data["x"][:, half]) ** 2)[select].mean()
        kalman = ((kalman_mean[:, half] - data["x"][:, half]) ** 2)[select].mean()
        out[tk.NAMES[s]] = dict(mse=float(network), kalman=float(kalman))
    return out


STEPS = settings.by_mode(10000, 1000)


def train(variant, seed, steps=STEPS):
    """Train one network; returns its validation log."""
    cfg = M.default_cfg(**VARIANTS[variant])
    params = M.init_params(cfg, seed)
    init = M.to_dtype(params, torch.float64)
    tensors = M.params_list(params)
    for t in tensors:
        t.requires_grad_(True)
    opt = torch.optim.Adam(tensors, lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(seed * 7919 + 13)
    d_val, km_val = val_set(cfg["task"])
    log = []
    t0 = time.time()
    for it in range(steps + 1):
        if it % 2000 == 0:
            errors = evaluate(params, cfg, d_val, km_val)
            log.append(dict(step=it, **errors))
        if it == steps:
            break
        batch = tk.sample(rng, BATCH, cfg["task"])
        src = torch.as_tensor(batch["src"])
        x = torch.as_tensor(batch["x"], dtype=torch.float32)
        y = M.predict(params, cfg, src, x)
        loss = ((y - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tensors, 1.0)
        opt.step()
        sched.step()
    final = M.to_dtype(params, torch.float64)
    torch.save(dict(cfg=cfg, variant=variant, seed=seed, steps=steps, init=init, final=final, log=log),
               model_path(variant, seed))
    return dict(variant=variant, seed=seed, steps=steps, log=log, seconds=time.time() - t0)
