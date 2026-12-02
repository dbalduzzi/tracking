"""Experiment 4 with a gated recurrent network (§6.2, "A gated recurrent network"): the network and its
training.

A one-layer gated recurrent unit network with H = 64 units, in PyTorch's equations, the update gate z as the
forget gate f and 1 − z as the input gate (coupled, as the paper's gated cell):
  r = σ(W_ir u + b_ir + W_hr h + b_hr),  z = σ(W_iz u + b_iz + W_hz h + b_hz),
  n = tanh(W_in u + b_in + r ⊙ (W_hn h + b_hn)),  h' = z ⊙ h + (1 − z) ⊙ n.
The token u is 7-d: a one-hot over the six kinds of token, Q(A), Q(B), Q(N), V(A), V(B), V(N), and the reading x
in the seventh coordinate (0 at announcements). Each reading is predicted by a linear readout w·h + b of the
state after its announcement.

Training is Experiment 4's (streams/train.py) on the base task, for 20,000 steps (twice the transformers', since
recurrent networks train more slowly): Adam at 1e-3 with a cosine to 1e-4, 32 fresh sequences per step,
gradients clipped at 1, float32, the squared error at every announcement. It uses torch.nn.GRU; the measurements
(gru_frames.py) use `cell` below in float64, which reproduces it (`cell_check`: the largest difference of the
predictions on 16 validation sequences). The initial and final parameters are saved as float64 tensors, in
PyTorch's gate order r, z, n, at exp4/gru/models/gru_s<seed>.pt.
"""

import math
import time

import numpy as np
import torch

from .. import settings
from . import task as tk
from .train import val_set

H = 64  # units
DIN = 7  # the token's size: six kinds of token and the reading
STEPS = settings.by_mode(20000, 1000)
BATCH = 32
F64 = torch.float64


def model_path(seed):
    """Where a network's initial and final parameters are saved."""
    return settings.path("exp4", "gru", "models", f"gru_s{seed}.pt")


def load(seed, which="final"):
    """A network's parameters (float64), at the end of training ('final') or at initialisation ('init')."""
    return torch.load(model_path(seed), weights_only=False)[which]


def tokens(src, x, dtype=torch.float32):
    """The tokens (B, T, 7) of sequences with sources src (B, NOBS) and readings x (B, NOBS)."""
    src = torch.as_tensor(src)
    x = torch.as_tensor(x, dtype=dtype)
    n_seq = src.shape[0]
    announce = torch.nn.functional.one_hot(src, DIN).to(dtype)
    reading = (torch.nn.functional.one_hot(src + 3, DIN).to(dtype)
               + x[..., None] * torch.eye(DIN, dtype=dtype)[6])
    return torch.stack([announce, reading], 2).reshape(n_seq, tk.T, DIN)  # out of place, for torch.func


class Net(torch.nn.Module):
    """The network for training: torch.nn.GRU and the linear readout at every announcement."""

    def __init__(self):
        super().__init__()
        self.gru = torch.nn.GRU(DIN, H, batch_first=True)
        self.out = torch.nn.Linear(H, 1)

    def forward(self, src, x):
        h, _ = self.gru(tokens(src, x))
        return self.out(h[:, 0::2]).squeeze(-1)


def to_params(net, dtype=F64):
    """The network's parameters as a dict of tensors: per gate g in r, z, n, Wig, Whg, big, bhg; the readout w,
    b."""
    g = net.gru
    W_in, W_h = g.weight_ih_l0.detach().to(dtype), g.weight_hh_l0.detach().to(dtype)
    b_in, b_h = g.bias_ih_l0.detach().to(dtype), g.bias_hh_l0.detach().to(dtype)
    p = {}
    for k, name in enumerate("rzn"):
        rows = slice(k * H, (k + 1) * H)
        p["Wi" + name], p["Wh" + name] = W_in[rows], W_h[rows]
        p["bi" + name], p["bh" + name] = b_in[rows], b_h[rows]
    p["w"] = net.out.weight.detach().to(dtype)[0]
    p["b"] = net.out.bias.detach().to(dtype)[0]
    return p


def gates(p, u, h, zbias=None):
    """One step's reset gate r, update gate z, candidate n and z's pre-activation, for inputs u (..., 7) and
    states h (..., H); zbias is added to z's pre-activation."""
    r = torch.sigmoid(u @ p["Wir"].T + p["bir"] + h @ p["Whr"].T + p["bhr"])
    zpre = u @ p["Wiz"].T + p["biz"] + h @ p["Whz"].T + p["bhz"]
    if zbias is not None:
        zpre = zpre + zbias
    z = torch.sigmoid(zpre)
    n = torch.tanh(u @ p["Win"].T + p["bin"] + r * (h @ p["Whn"].T + p["bhn"]))
    return r, z, n, zpre


def cell(p, u, h, clamp=None):
    """One step, h' = z h + (1 − z) n; clamp (units, values): those units' new states set to the values."""
    _, z, n, _ = gates(p, u, h)
    h_new = z * h + (1 - z) * n
    if clamp is not None:
        units, values = clamp
        mask = torch.zeros(H, dtype=h_new.dtype)
        mask[units] = 1.0
        full = torch.zeros(H, dtype=h_new.dtype)
        full[units] = values
        h_new = h_new * (1 - mask) + full * mask
    return h_new


def run(p, u, upto=None, clamp=None):
    """The states after each step (B, n, H) for tokens u (B, T, 7), the first `upto` steps only if given; with
    clamp, the clamped units hold their values from the start."""
    n_seq, T, _ = u.shape
    n = T if upto is None else upto
    h = torch.zeros(n_seq, H, dtype=u.dtype)
    if clamp is not None:
        h = h.clone()
        h[:, clamp[0]] = torch.as_tensor(clamp[1], dtype=u.dtype)
    out = []
    for t in range(n):
        h = cell(p, u[:, t], h, clamp)
        out.append(h)
    return torch.stack(out, 1)


def predict(p, src, x, clamp=None):
    """The predictions at every announcement (B, NOBS), float64."""
    u = tokens(src, x, F64)
    states = run(p, u, clamp=clamp)
    return states[:, 0::2] @ p["w"] + p["b"]


def evaluate(net, data, kalman_mean):
    """Per stream, the network's and the optimal filter's mean squared error over the second half of each
    sequence."""
    with torch.no_grad():
        y = net(torch.as_tensor(data["src"]), torch.as_tensor(data["x"], dtype=torch.float32)).double().numpy()
    half = slice(tk.NOBS // 2, tk.NOBS)
    out = {}
    for s in range(tk.NSRC):
        select = data["src"][:, half] == s
        out[tk.NAMES[s]] = dict(mse=float(((y[:, half] - data["x"][:, half]) ** 2)[select].mean()),
                                kalman=float(((kalman_mean[:, half] - data["x"][:, half]) ** 2)[select].mean()))
    return out


def train(seed, steps=STEPS):
    """Train one network and save its parameters; returns its validation log (every 2,000 steps and at the end)
    and the float64 cell's largest difference from torch.nn.GRU. Torch's global random state is restored
    afterwards (a single run executes in the calling process)."""
    with torch.random.fork_rng(devices=[]):
        return _train(seed, steps)


def _train(seed, steps):
    """train(), with torch's global random state free to change."""
    torch.manual_seed(1000 + seed)
    net = Net()
    init = to_params(net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(seed * 7919 + 13)
    d_val, km_val = val_set("base")
    log = []
    t0 = time.time()
    for it in range(steps + 1):
        if it % 2000 == 0 or it == steps:
            log.append(dict(step=it, seconds=time.time() - t0, **evaluate(net, d_val, km_val)))
        if it == steps:
            break
        batch = tk.sample(rng, BATCH, "base")
        x = torch.as_tensor(batch["x"], dtype=torch.float32)
        y = net(torch.as_tensor(batch["src"]), x)
        loss = ((y - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    final = to_params(net)
    with torch.no_grad():
        y32 = net(torch.as_tensor(d_val["src"][:16]), torch.as_tensor(d_val["x"][:16], dtype=torch.float32))
        y64 = predict(final, d_val["src"][:16], d_val["x"][:16])
    check = float((y32.double() - y64).abs().max())
    torch.save(dict(seed=seed, steps=steps, init=init, final=final, log=log, cell_check=check),
               model_path(seed))
    return dict(seed=seed, steps=steps, log=log, cell_check=check, seconds=time.time() - t0)
