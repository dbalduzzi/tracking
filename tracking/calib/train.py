"""Experiment 2 (attention as the optimal gain): training the networks: AdamW at 2e-3 (500 warm-up steps,
then a cosine to 5% of it) for 20,000 steps of 256 fresh sequences, on the squared error of the readout
against the target latent, gradients clipped at 1. The network at initialisation is kept as the untrained
control. Each network is saved under CACHE/exp2/models/; `train` returns its test error against the optimal
estimator's (exp2/train)."""

import time

import torch

from .. import settings
from . import tasks
from .model import Transformer

ARCHS = {"1L1H": dict(L=1, H=1), "1L2H": dict(L=1, H=2), "2L2H": dict(L=2, H=2)}
STEPS = settings.by_mode(20000, 1000)
BATCH = 256
LR = 2e-3
WARM = settings.by_mode(500, 100)


def init_seed(task, arch, seed):
    """The torch seed of a network's initialisation."""
    return 1000 * seed + 10 * tasks.TASKS.index(task) + list(ARCHS).index(arch)


def path(task, arch, seed, init=False):
    """Where a trained network (or, with init, its initialisation) is saved."""
    return settings.path("exp2", "models", f"{task}_{arch}_s{seed}{'_init' if init else ''}.pt")


def load(task, arch, seed, init=False, dtype=torch.float64):
    """A trained network (or the untrained control), in float64, without gradients."""
    saved = torch.load(path(task, arch, seed, init), weights_only=False)
    net = Transformer(**saved["cfg"])
    net.load_state_dict(saved["state"])
    net = net.to(dtype).eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


def train(task, arch, seed):
    """Train one network; returns its test error against the optimal estimator's every 2,000 steps."""
    torch.manual_seed(init_seed(task, arch, seed))
    net = Transformer(T=tasks.N + 1, **ARCHS[arch])
    torch.save(dict(cfg=net.cfg, state=net.state_dict(), task=task, arch=arch, seed=seed),
               path(task, arch, seed, True))
    test = tasks.draw(task, 4096, torch.Generator().manual_seed(999))
    opt_mse = float(tasks.optimal(task, test["y"], test["sigma"])["mse"].mean())
    test32 = {k: v.float() for k, v in test.items()}
    generator = torch.Generator().manual_seed(init_seed(task, arch, seed) + 7)
    adam = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)

    def lr_at(step):
        """The learning rate at a step: a linear warm-up, then a cosine down to 5% of LR."""
        if step < WARM:
            return LR * (step + 1) / WARM
        x = (step - WARM) / max(1, STEPS - WARM)
        return LR * (0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(x * 3.14159265)).item()))

    log, ema, t0 = [], None, time.time()
    for step in range(STEPS):
        for group in adam.param_groups:
            group["lr"] = lr_at(step)
        batch = tasks.draw(task, BATCH, generator, dtype=torch.float32)
        loss = ((net(batch["feats"]) - batch["target"]) ** 2).mean()
        adam.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        adam.step()
        ema = loss.item() if ema is None else 0.99 * ema + 0.01 * loss.item()
        if (step + 1) % 2000 == 0 or step == STEPS - 1:
            with torch.no_grad():
                mse = float(((net(test32["feats"]) - test32["target"]) ** 2).mean())
            log.append(dict(step=step + 1, train=ema, test=mse, ratio=mse / opt_mse))
    torch.save(dict(cfg=net.cfg, state=net.state_dict(), task=task, arch=arch, seed=seed, log=log,
                    opt_mse=opt_mse), path(task, arch, seed))
    return dict(log=log, opt_mse=opt_mse, uniform_mse=tasks.uniform_mse(task), seconds=time.time() - t0)
