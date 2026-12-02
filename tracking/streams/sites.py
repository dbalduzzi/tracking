"""Experiment 4 (not every centre tracks) and Experiment 7 (when heads' frames compose): the sites and causes
for the measurements, and the network as a function of one token's value.

A site is (sequence b, source S, the query i = 2 o_q of an observation of S, and the token j =
2 o_j + 1, the most recent value of S before it). All of S's other values in the prefix are earlier
than j, so a centre for token j made from the rest of the context is a prediction of x_j from S's
past (plus whatever the other sources and the tags contribute).

Causes: innovations. For S, its innovations at own times m_j - lag, lag = 0..3 (lag 0 enters at j
itself, reaches no earlier token, so no centre can follow it); for each other source, its
innovations at lags 0..2 before its latest value in the prefix. Each cause direction e (B's
innovations are 2-d) moves the values by an impulse vector delta (NOBS,); R_j = delta[o_j] is the
move of the incoming token, R_next = delta[o_q] that of the value the network predicts.
"""

import numpy as np
import torch

from .. import settings
from . import model as M
from . import task as tk

F64 = torch.float64
OWN_LAGS = (0, 1, 2, 3)
OTHER_LAGS = (0, 1, 2)


def model_path(variant, seed):
    """Where a network's initial and final parameters are saved."""
    return settings.path("exp4", "models", f"{variant}_s{seed}.pt")


def load(variant, seed, which="final"):
    """A network's parameters (float64), at the end of training ('final') or at initialisation ('init'),
    and its configuration."""
    checkpoint = torch.load(model_path(variant, seed), weights_only=False)
    return checkpoint[which], checkpoint["cfg"]


N_EVAL = 200


def eval_set(task, n_seq, seed=2024):
    """The first n_seq of a fixed draw of N_EVAL sequences (the same sequences for every n_seq)."""
    rng = np.random.default_rng(seed)
    data = tk.sample(rng, N_EVAL, task)
    return {k: v[:n_seq] for k, v in data.items()}


def make_sites(data, task, n_seq=None, seed=7, min_own=5):
    """One site per sequence and source S: a random observation o_q of S with own index >= min_own, the
    token j of S's latest value before it, the optimal filter's predictions, and the causes (module
    docstring) with the optimal predictions' responses to them. Each site is a dict; its key 'S' is the
    source."""
    rng = np.random.default_rng(seed)
    n_seq = data["src"].shape[0] if n_seq is None else n_seq
    sites = []
    for b in range(n_seq):
        src, own = data["src"][b], data["own"][b]
        kalman_mean, kalman_var = tk.kalman(src, data["x"][b], task)
        for source in range(tk.NSRC):
            eligible = [o for o in range(tk.NOBS) if src[o] == source and own[o] >= min_own]
            if not eligible:
                continue
            oq = int(rng.choice(eligible))
            oj = max(o for o in range(oq) if src[o] == source)
            site = dict(b=b, S=source, oq=oq, oj=oj, i=2 * oq, j=2 * oj + 1, mj=int(own[oj]),
                        x_j=float(data["x"][b, oj]), kal_j=float(kalman_mean[oj]),
                        kal_var_j=float(kalman_var[oj]),
                        kal_next=float(kalman_mean[oq]), x_next=float(data["x"][b, oq]))
            causes = []
            for cause_source in range(tk.NSRC):
                if cause_source == source:
                    base_m, lags, oref = int(own[oj]), OWN_LAGS, oj
                else:
                    prev = [o for o in range(oq) if src[o] == cause_source]
                    if not prev:
                        continue
                    oref = prev[-1]
                    base_m, lags = int(own[oref]), OTHER_LAGS
                for lag in lags:
                    m = base_m - lag
                    if m < 1:
                        continue
                    for e in range(tk.innovation_dim(cause_source, task)):
                        direction = np.zeros(tk.innovation_dim(cause_source, task))
                        direction[e] = 1.0
                        delta = tk.impulse(src, own, cause_source, m, direction, task)
                        causes.append(dict(src=cause_source, lag=lag, e=e, delta=delta,
                                           R_j=float(delta[oj]), R_next=float(delta[oq])))
            site["causes"] = causes
            # the optimal (Kalman) prediction of x_j and of x_next: their responses to each cause
            wj = tk.kalman_coefficients(src, oj, task)
            wq = tk.kalman_coefficients(src, oq, task)
            site["E_opt_j"] = [float(wj @ c["delta"]) for c in causes]
            site["E_opt_next"] = [float(wq @ c["delta"]) for c in causes]
            sites.append(site)
    return sites


class Net:
    """The network on one sequence's prefix, as a function of token j's value and of the causes."""

    def __init__(self, params, cfg, data, site):
        self.params, self.cfg = params, cfg
        b = site["b"]
        self.src = torch.as_tensor(data["src"][b : b + 1])
        self.x = torch.as_tensor(data["x"][b], dtype=F64)
        self.site = site
        self.i, self.j, self.oj = site["i"], site["j"], site["oj"]
        self.n_tok = self.i + 1
        self.deltas = torch.as_tensor(np.stack([c["delta"] for c in site["causes"]]), dtype=F64) \
            if site["causes"] else torch.zeros(0, tk.NOBS, dtype=F64)
        self.n_c = self.deltas.shape[0]
        self.e_oj = torch.eye(tk.NOBS, dtype=F64)[self.oj]

    def values(self, xj, eps):
        """The values with the causes moved by eps and token j's value set to xj (xj (Bn,))."""
        xv = self.x + eps @ self.deltas
        xv = xv[None, :] * (1 - self.e_oj) + xj[:, None] * self.e_oj
        return xv

    def run(self, xj, eps, capture=None, **kw):
        """Residual stream (Bn, n_tok, D) with token j at xj (Bn,), causes at eps."""
        xv = self.values(xj, eps)
        src = self.src.expand(xv.shape[0], -1)
        h = M.embed(self.params, src, xv, self.n_tok)
        return M.blocks(self.params, self.cfg, h, capture=capture, **kw)

    def pred(self, xj, eps, **kw):
        """The prediction at i (Bn,)."""
        h = self.run(xj, eps, **kw)
        return M.readout(self.params, h[:, self.i])

    def zero_eps(self):
        """The causes at rest: a zero for each."""
        return torch.zeros(self.n_c, dtype=F64)
