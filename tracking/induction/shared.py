"""Experiment 1, attention against knowing: the shared world, where every trigger shares one continuation.

In a sequence of the shared world one latent continuation m is drawn; every continuation, after any trigger,
is m with probability P_SHARED and otherwise uniform over the 32 values. The items that carry the cause are
then all the continuations, not only the trigger's own, and each is weakly informative. Vocabulary, lengths
and the event process are those of data.py; the training is train.py's (attention-only, 6,000 steps), with
the checkpoints under CACHE/exp1/shared_models/.

The cause, for the measurements (knowing.py): the shared latent changed to another value from the start of
the sequence, the other draws replayed.
"""

import time

import numpy as np
import torch

from .. import settings
from ..transformer import Transformer
from . import data as D
from .train import loss_on

P_SHARED = 0.3
NV = D.N_VALS
CKPTS = (0, 1000, 2000, 3000, 4000, 6000)


def sequence(rng, T=D.T):
    """One sequence with its draws kept: dict(toks, m, occ). occ lists every continuation, after any trigger,
    in order, with its trigger `key`, the positions of the trigger and of the continuation, and its draws
    (`flag`: it is m; `rnd`: its value otherwise)."""
    keys = rng.choice(D.N_KEYS, D.N_ACTIVE, replace=False)
    m = int(rng.integers(NV))
    toks, occ = [], []
    while len(toks) < T:
        if rng.random() < D.P_PAIR:
            key = int(keys[rng.integers(D.N_ACTIVE)])
            occ.append(dict(key=key, kpos=len(toks), cpos=len(toks) + 1,
                            flag=bool(rng.random() < P_SHARED), rnd=int(rng.integers(NV))))
            toks += [int(D.KEYS[key]), -1]
        else:
            toks.append(int(D.FILLS[rng.integers(D.N_FILL)]))
    toks = np.array(toks[:T])
    occ = [o for o in occ if o["kpos"] < T]
    seq = dict(toks=toks, m=m, occ=occ)
    fill(seq, m)
    return seq


def fill(seq, m):
    """Write the continuations for the shared latent m into seq['toks'] (in place); returns the tokens."""
    toks = seq["toks"]
    for o in seq["occ"]:
        if o["cpos"] < len(toks):
            toks[o["cpos"]] = int(D.VALS[m if o["flag"] else o["rnd"]])
    return toks


def intervened(seq, v):
    """A copy of the tokens with the shared latent set to v from the start, the other draws replayed."""
    return fill(dict(toks=seq["toks"].copy(), occ=seq["occ"]), v)


def batch(rng, B):
    """B training sequences: a token array (B, T)."""
    return np.stack([sequence(rng)["toks"] for _ in range(B)])


def emission():
    """L[c, u] = P(continuation c | shared latent u)."""
    return P_SHARED * np.eye(NV) + (1 - P_SHARED) / NV


def predictive(hist, eps=1e-3):
    """The optimal predictive distribution of the next continuation given every earlier continuation (value
    indices, any trigger's), with the uniform mixed in at eps."""
    L = emission()
    post = np.full(NV, 1.0 / NV)
    for c in hist:
        post = post * L[c]
        post /= post.sum()
    pred = L @ post
    return (1 - eps) * pred + eps / NV


def expected_response(old, v):
    """The input's expected response ∂_u x (the code's R): the change of E[one-hot of any later
    continuation] when the shared latent goes from old to v."""
    R = np.zeros(NV)
    if old != v:
        R[v] += P_SHARED
        R[old] -= P_SHARED
    return R


def model_path(seed, step):
    """Where checkpoint `step` of the shared world's network `seed` is saved."""
    return settings.path("exp1", "shared_models", f"shared_attn_s{seed}_{step}.pt")


def train(seed, steps):
    """Train one attention-only network on the shared world as train.py trains Experiment 1's (AdamW at 1e-3,
    200 warm-up steps, weight decay 0.01, batches of 32, gradients clipped at 1), saving the checkpoints in
    CKPTS and the last; returns the test loss every 100 steps and the time taken."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, 4242, 7])
    test = torch.as_tensor(batch(np.random.default_rng([999, 4242]), 256))
    model = Transformer(D.VOCAB, D.T, mlp=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    hist = []
    t0 = time.time()
    for it in range(steps + 1):
        if it in CKPTS or it == steps:
            torch.save(model.state_dict(), model_path(seed, it))
        if it % 100 == 0:
            with torch.no_grad():
                hist.append((it, float(loss_on(model, test))))
        if it == steps:
            break
        x = torch.as_tensor(batch(rng, 32))
        for group in opt.param_groups:
            group["lr"] = 1e-3 * min(1.0, (it + 1) / 200)
        loss = loss_on(model, x)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return dict(seed=seed, steps=steps, hist=hist, seconds=time.time() - t0)


def load(seed, step):
    """A checkpoint of the shared world's network, in evaluation mode, without gradients."""
    model = Transformer(D.VOCAB, D.T, mlp=False)
    model.load_state_dict(torch.load(model_path(seed, step), weights_only=True))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
