"""Follow-up to Experiment 8 (code exp7; in the paper, Appendix A.4, "A weight, not a probe"): the
network's frame through a cued reliability.

Question. Experiment 8 measured a network-level centre through a probe, a bias the analyst adds to the logit
from the query to the token in every head of every block (Definition 2: a probe, not a weight, since nothing
in the network moves those logits together). Here the network is given a weight whose settings it met in training: each
reading's noise level, as a cue on the reading token. The optimal filter's gain on a reading then depends on
the cue, so a trained network should move its heads' attention to the token with the cue. The cue is a weight
of the network (an input variable), and its frame can be measured at the output with the release's numerical
procedure (jacframe.frame, Appendix "Probes across heads"), over the cue's range.

Task. Experiment 2's interleaved streams (streams/task.py, 'base'): walk, damped oscillator, noise; but every
observation of the walk and of the oscillator has its own noise sd sigma_m, drawn log-uniformly on
[SIG_LO, SIG_HI], and every reading token carries the cue c_m = log(sigma_m / SIG_MID) as a real feature (the
noise stream's readings carry a cue drawn the same way, which says nothing about them). Token: value 2m+1:
Ev[s] + x wx + c wc + pos; wc a new embedding vector. The optimal filter (Kalman) uses the known sigma_m.

Networks. Experiment 2's transformer (streams/model.py: 2 blocks x 4 heads, width 64, pre-LN, MLP 128), the
parameters of streams/model.init_params plus wc; trained as streams/train.py (Adam 1e-3, a cosine to 1e-4,
batches of 32 fresh sequences, clipped at 1), STEPS steps, seeds SEEDS. Validation: per stream, the network's
mean squared error over the second half of each sequence against the cued filter's, a cue-blind filter's (sigma
fixed at the root mean square), and the network's with every cue set to its middle (cue removed).

Measurement (sites as streams/sites.make_sites: per sequence and stream, an announcement with >= 5 earlier
observations of the stream; the token j is the stream's latest reading; causes the streams' innovations):
  cue     the frame for the weight c_j (token j's cue) of the prediction at i, as a function of x_j:
          jacframe.frame at the present c_j, LEVELS levels over the cue's range, Sigma the filter's
          predictive variance of x_j; the steps extended as Experiment 8's (frames.jacframe_steps). Where
          there is a frame, the centre's response to each cause by the implicit function theorem (as
          streams/frames.py, with the secants taken about the present cue).
  q       the old probe: streams/frames.measure_site(net, 'q'), a bias on the logit i -> j in every head.
  heads   every head's closed-form centre and its response (streams/heads_map.head_centres) and the
          first-order terms (heads_map.first_order: g_h = dp/dmu_h, A_h = d2p/dmu_h dx_j per head's logit).
  cue_fo  d_h = d logit_h(i -> j) / d c_j per head, at the present cue and at each level (are the ratios
          fixed?); g_c = dp/dc_j and A_c = d2p/dc_j dx_j (the one-step centre x_j - g_c/A_c); and each head's
          value leakage: the move of v_j with c_j, along the token's direction, in token units per cue unit.
Combinations of the heads' centres (Proposition affine): by pull, sum A_h x_h / sum A_h (the probe's), and by
the cue's pull, sum d_h A_h x_h / sum d_h A_h (what the cue's frame would be if the cue acted only through the
logits i -> j).
Control: every network at initialisation (with its initial wc).

Cached under followup/cued_compose/ (train, measure; networks in followup/cued_compose/models). Run from the
release folder:
  TRACKING_CACHE=../tracking_cache OMP_NUM_THREADS=1 python -m tracking.followups.cued_compose pilot|full|report
"""

import math
import sys
import time

import numpy as np
import torch
from torch.func import grad, jacfwd

from jacframe import frame as jframe

from .. import settings
from ..frames import jacframe_steps
from ..streams import frames as FR
from ..streams import heads_map as HM
from ..streams import model as M
from ..streams import sites as SI
from ..streams import task as tk

F64 = torch.float64
NAME = "followup/cued_compose"
SIG_LO, SIG_HI = 0.2, 1.0
SIG_MID = math.sqrt(SIG_LO * SIG_HI)
C_RANGE = (math.log(SIG_LO / SIG_MID), math.log(SIG_HI / SIG_MID))  # the cue's range, (-0.80, 0.80)
WC_SCALE = 0.3  # wc's initial scale, as wx's
BATCH = 32
STEPS = 10000
SEEDS = (0, 1, 2, 3, 4)
N_SEQ = 20  # measured sequences per network (as Experiment 8's)
N_LEVELS = 8
KNOW_LAGS = (1, 2, 3)
LEV_SHARE = 0.05  # a head counts in a combination where |A_h| is at least this share of sum |A_h|


# ------------------------------------------------------------------ the task
def sample(rng, n):
    """n sequences of the base task with per-observation noise: dict(src, x, own, sig, cue), each (n, NOBS)."""
    specs = tk.sources("base")
    src = rng.integers(0, tk.NSRC, size=(n, tk.NOBS))
    sig = np.exp(rng.uniform(math.log(SIG_LO), math.log(SIG_HI), size=(n, tk.NOBS)))
    x = np.zeros((n, tk.NOBS))
    own = np.zeros((n, tk.NOBS), dtype=int)
    z = [rng.normal(size=(n, spec["A"].shape[0])) for spec in specs]
    count = np.zeros((n, tk.NSRC), dtype=int)
    all_rows = np.arange(n)
    for m in range(tk.NOBS):
        source_now = src[:, m]
        for s, spec in enumerate(specs):
            rows = all_rows[source_now == s]
            if len(rows) == 0:
                continue
            advance = rows[(count[rows, s] > 0) | (s == 2)]
            if len(advance):
                xi = rng.normal(size=(len(advance), spec["B"].shape[1]))
                z[s][advance] = z[s][advance] @ spec["A"].T + xi @ spec["B"].T
            noise_sd = sig[rows, m] if s < 2 else 0.0
            x[rows, m] = z[s][rows] @ spec["C"] + noise_sd * rng.normal(size=len(rows))
            own[rows, m] = count[rows, s]
            count[rows, s] += 1
    return dict(src=src, x=x, own=own, sig=sig, cue=np.log(sig / SIG_MID))


def kalman(src_b, x_b, sig_b):
    """streams/task.kalman with the noise sd of each observation given (sig_b (NOBS,); the noise stream has
    none): the optimal prediction of each value and the variance of its error."""
    specs = tk.sources("base")
    mean, var = np.zeros(tk.NOBS), np.zeros(tk.NOBS)
    states = [(np.zeros(spec["A"].shape[0]), np.eye(spec["A"].shape[0])) for spec in specs]
    seen = [False] * 3
    for m in range(tk.NOBS):
        s = src_b[m]
        spec = specs[s]
        z_mean, z_cov = states[s]
        if seen[s] or s == 2:
            z_mean = spec["A"] @ z_mean
            z_cov = spec["A"] @ z_cov @ spec["A"].T + spec["B"] @ spec["B"].T
        C = spec["C"]
        r = sig_b[m] ** 2 if s < 2 else 0.0
        mean[m] = C @ z_mean
        var[m] = C @ z_cov @ C + r
        gain = z_cov @ C / var[m]
        z_mean = z_mean + gain * (x_b[m] - mean[m])
        z_cov = z_cov - np.outer(gain, C @ z_cov)
        states[s] = (z_mean, z_cov)
        seen[s] = True
    return mean, var


def kalman_coefficients(src_b, sig_b, upto):
    """The cued filter's prediction of observation `upto` as weights on the earlier values of its source."""
    w = np.zeros(tk.NOBS)
    for o in range(upto):
        if src_b[o] == src_b[upto]:
            unit = np.zeros(tk.NOBS)
            unit[o] = 1.0
            w[o] = kalman(src_b, unit, sig_b)[0][upto]
    return w


def steady_gain(sigma, source=0):
    """The filter's steady-state gain on the newest reading of the walk (0) or the oscillator (1)."""
    spec = tk.sources("base")[source]
    P = np.eye(spec["A"].shape[0])
    C = spec["C"]
    for _ in range(500):
        P = spec["A"] @ P @ spec["A"].T + spec["B"] @ spec["B"].T
        k = P @ C / (C @ P @ C + sigma**2)
        gain = float(C @ k)
        P = P - np.outer(k, C @ P)
    return gain


# ------------------------------------------------------------------ the network
def init_params(seed):
    """Experiment 2's initial parameters, and wc drawn from its own generator."""
    params = M.init_params(M.default_cfg(), seed)
    generator = torch.Generator().manual_seed(5000 + seed)
    params["wc"] = (torch.randn(M.D, generator=generator, dtype=F64) * WC_SCALE).to(params["wx"].dtype)
    return params


def embed(params, src, x, cue, n_tok=None):
    """Tokens with the cue on the reading tokens: model.embed plus c wc at the odd positions."""
    h = M.embed(params, src, x)
    Bn = src.shape[0]
    zero = torch.zeros_like(cue)
    add = torch.stack([zero, cue], 2).reshape(Bn, tk.T)[..., None] * params["wc"]
    h = h + add
    return h if n_tok is None else h[:, :n_tok]


def predict(params, cfg, src, x, cue, **kw):
    """Predictions at every announcement token: (B, NOBS)."""
    h = M.blocks(params, cfg, embed(params, src, x, cue), **kw)
    return M.readout(params, h[:, 0::2])


def model_path(seed):
    """Where a network's initial and final parameters are saved."""
    return settings.path(NAME, "models", f"s{seed}.pt")


def val_set(n=512):
    """Validation sequences with the cued and the cue-blind filters' predictions."""
    rng = np.random.default_rng(99)
    data = sample(rng, n)
    blind = math.sqrt((SIG_HI**2 - SIG_LO**2) / (2 * math.log(SIG_HI / SIG_LO)))  # rms sigma
    cued, fixed = np.zeros_like(data["x"]), np.zeros_like(data["x"])
    for b in range(n):
        cued[b] = kalman(data["src"][b], data["x"][b], data["sig"][b])[0]
        fixed[b] = kalman(data["src"][b], data["x"][b], np.full(tk.NOBS, blind))[0]
    return data, cued, fixed


def evaluate(params, cfg, val):
    """Per stream, mean squared errors over the second half of each sequence: the network's, with the cues
    removed (set to the middle), the cued filter's and the cue-blind filter's."""
    data, cued, fixed = val
    src = torch.as_tensor(data["src"])
    x = torch.as_tensor(data["x"], dtype=params["wx"].dtype)
    cue = torch.as_tensor(data["cue"], dtype=params["wx"].dtype)
    with torch.no_grad():
        y = predict(params, cfg, src, x, cue).double().numpy()
        y0 = predict(params, cfg, src, x, torch.zeros_like(cue)).double().numpy()
    half = slice(tk.NOBS // 2, tk.NOBS)
    out = {}
    for s in range(tk.NSRC):
        sel = data["src"][:, half] == s
        target = data["x"][:, half]
        out[tk.NAMES[s]] = dict(mse=float(((y[:, half] - target) ** 2)[sel].mean()),
                                no_cue=float(((y0[:, half] - target) ** 2)[sel].mean()),
                                kalman=float(((cued[:, half] - target) ** 2)[sel].mean()),
                                blind=float(((fixed[:, half] - target) ** 2)[sel].mean()))
    return out


def train(seed, steps):
    """Train one network; save it; return its validation log."""
    cfg = M.default_cfg()
    params = init_params(seed)
    init = M.to_dtype(params, F64)
    tensors = M.params_list(params) + [params["wc"]]
    for t in tensors:
        t.requires_grad_(True)
    opt = torch.optim.Adam(tensors, lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    rng = np.random.default_rng(seed * 7919 + 17)
    val = val_set()
    log, t0 = [], time.time()
    for it in range(steps + 1):
        if it % 2000 == 0 or it == steps:
            log.append(dict(step=it, **evaluate(params, cfg, val)))
        if it == steps:
            break
        batch = sample(rng, BATCH)
        y = predict(params, cfg, torch.as_tensor(batch["src"]),
                    torch.as_tensor(batch["x"], dtype=torch.float32),
                    torch.as_tensor(batch["cue"], dtype=torch.float32))
        loss = ((y - torch.as_tensor(batch["x"], dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tensors, 1.0)
        opt.step()
        sched.step()
    final = M.to_dtype(params, F64)
    torch.save(dict(cfg=cfg, seed=seed, steps=steps, init=init, final=final, log=log), model_path(seed))
    return dict(seed=seed, steps=steps, log=log, seconds=time.time() - t0)


# ------------------------------------------------------------------ sites and the network on one prefix
def eval_set(n_seq, seed=2024):
    """The first n_seq of a fixed draw of 200 evaluation sequences."""
    data = sample(np.random.default_rng(seed), 200)
    return {k: v[:n_seq] for k, v in data.items()}


def make_sites(data, seed=7, min_own=5):
    """As streams/sites.make_sites, with the cued filter; each site also carries the token's cue."""
    rng = np.random.default_rng(seed)
    sites = []
    for b in range(data["src"].shape[0]):
        src, own, sig = data["src"][b], data["own"][b], data["sig"][b]
        kalman_mean, kalman_var = kalman(src, data["x"][b], sig)
        for source in range(tk.NSRC):
            eligible = [o for o in range(tk.NOBS) if src[o] == source and own[o] >= min_own]
            if not eligible:
                continue
            oq = int(rng.choice(eligible))
            oj = max(o for o in range(oq) if src[o] == source)
            site = dict(b=b, S=source, oq=oq, oj=oj, i=2 * oq, j=2 * oj + 1, mj=int(own[oj]),
                        x_j=float(data["x"][b, oj]), c_j=float(data["cue"][b, oj]),
                        sig_j=float(sig[oj]), kal_j=float(kalman_mean[oj]), kal_var_j=float(kalman_var[oj]),
                        kal_next=float(kalman_mean[oq]), x_next=float(data["x"][b, oq]))
            causes = []
            for cause_source in range(tk.NSRC):
                if cause_source == source:
                    base_m, lags = int(own[oj]), SI.OWN_LAGS
                else:
                    prev = [o for o in range(oq) if src[o] == cause_source]
                    if not prev:
                        continue
                    base_m, lags = int(own[prev[-1]]), SI.OTHER_LAGS
                for lag in lags:
                    m = base_m - lag
                    if m < 1:
                        continue
                    for e in range(tk.innovation_dim(cause_source)):
                        direction = np.zeros(tk.innovation_dim(cause_source))
                        direction[e] = 1.0
                        delta = tk.impulse(src, own, cause_source, m, direction)
                        causes.append(dict(src=cause_source, lag=lag, e=e, delta=delta,
                                           R_j=float(delta[oj]), R_next=float(delta[oq])))
            site["causes"] = causes
            wj = kalman_coefficients(src, sig, oj)
            wq = kalman_coefficients(src, sig, oq)
            site["E_opt_j"] = [float(wj @ c["delta"]) for c in causes]
            site["E_opt_next"] = [float(wq @ c["delta"]) for c in causes]
            # the filter's gain on token j's value in its prediction at i
            site["kal_gain_j"] = float(wq[oj])
            sites.append(site)
    return sites


class CuedNet(SI.Net):
    """streams/sites.Net with the cues; `cue_j` (a scalar or (Bn,)) sets token j's cue."""

    def __init__(self, params, cfg, data, site):
        super().__init__(params, cfg, data, site)
        self.cue = torch.as_tensor(data["cue"][site["b"]], dtype=F64)

    def cues(self, n, cue_j=None):
        """The cues (n, NOBS), token j's set to cue_j if given."""
        c = self.cue[None, :].expand(n, -1)
        if cue_j is None:
            return c
        cue_j = torch.as_tensor(cue_j, dtype=F64).reshape(-1)
        return c * (1 - self.e_oj) + cue_j[:, None] * self.e_oj

    def run(self, xj, eps, capture=None, cue_j=None, **kw):
        xv = self.values(xj, eps)
        src = self.src.expand(xv.shape[0], -1)
        h = embed(self.params, src, xv, self.cues(xv.shape[0], cue_j), self.n_tok)
        return M.blocks(self.params, self.cfg, h, capture=capture, **kw)

    def pred(self, xj, eps, cue_j=None, **kw):
        h = self.run(xj, eps, cue_j=cue_j, **kw)
        return M.readout(self.params, h[:, self.i])


# ------------------------------------------------------------------ the measurements
def cue_levels(c0):
    """The cue's levels: N_LEVELS over its range, less those within jacframe's NEAR of the present cue."""
    return jframe.levels_over(c0, C_RANGE, N_LEVELS)


def cue_system(net):
    """F(x, z): the prediction at i with token j's value x and its cue z['mu'], the causes z['eps']."""

    def F(x, z):
        eps = z.get("eps", net.zero_eps())
        return net.pred(x.reshape(1), eps, cue_j=z["mu"]).reshape(1)

    return F


def measure_cue_frame(net):
    """The frame for the cue at the output (jacframe.frame), and the centre's response to each cause."""
    F = cue_system(net)
    c0 = net.site["c_j"]
    Sigma = torch.tensor([[net.site["kal_var_j"]]], dtype=F64)
    x0 = torch.tensor([net.site["x_j"]], dtype=F64)

    def state_at(m):
        return dict(mu=torch.as_tensor(float(m), dtype=F64))

    with jacframe_steps(**FR.STEPS):
        with torch.no_grad():
            frame = jframe.frame(F, state_at, x0, c0, Sigma, trained_range=C_RANGE)
    out = dict(kind=frame["kind"], d=int(frame["d"]), omega=float(frame["omega"]))
    if frame["d"] == 0:
        return out
    out.update(x_hat=float(frame["x_hat"][0]), reach=float(frame["reach"]),
               lev_centre=float(frame.get("lev_centre", float("nan"))),
               hold=float(frame.get("hold", float("nan"))), settle=float(frame["settle"]),
               omega_top=float(frame["omega_top"]))
    if frame["kind"] == "frame" and net.n_c > 0:
        out["Lxx"], out["dx"] = _centre_response(F, frame["x_hat"].clone(), net.zero_eps(), c0)
    return out


def _centre_response(F, x_hat, eps0, c0):
    """d x_hat / d eps by the implicit function theorem at the minimum of sum_k ||G_k||^2, the secants about
    the present cue c0 (streams/frames._centre_response, there about a zero bias)."""
    levels = cue_levels(c0)

    def gain_spread(x, eps):
        f0 = F(x, dict(mu=torch.tensor(c0, dtype=F64), eps=eps))
        total = 0.0
        for m in levels:
            slope = (F(x, dict(mu=torch.tensor(m, dtype=F64), eps=eps)) - f0) / (m - c0)
            total = total + (slope**2).sum()
        return total

    Lxx, Lxe = jacfwd(grad(gain_spread, argnums=0), argnums=(0, 1))(x_hat, eps0)
    return float(Lxx[0, 0]), [float(v) for v in (-Lxe[0] / Lxx[0, 0])]


def cue_first_order(net, heads, metrics):
    """d_h = d logit_h(i -> j)/d c_j per head (at the present cue and at each level), d a_j/d c_j, the
    prediction's g_c and A_c, and each head's value leakage (the move of v_j with the cue along the token's
    direction, in token units per cue unit)."""
    i, j = net.i, net.j
    eps0 = net.zero_eps()
    xj0 = torch.tensor(net.site["x_j"], dtype=F64)
    c0 = torch.tensor(net.site["c_j"], dtype=F64)

    def logits_at(c):
        cap = []
        net.run(xj0.reshape(1), eps0, capture=cap, cue_j=c)
        lg = [cap[l]["q"][0, h, i] @ cap[l]["k"][0, h, j] / math.sqrt(M.DH) for l, h in heads]
        att = [cap[l]["att"][0, h, i, j] for l, h in heads]
        return torch.stack(lg), torch.stack(att)

    d, da = jacfwd(logits_at)(c0)
    d_levels = [[float(v) for v in jacfwd(lambda c: logits_at(c)[0])(torch.tensor(m, dtype=F64))]
                for m in [C_RANGE[0] + (C_RANGE[1] - C_RANGE[0]) * (k + 0.5) / N_LEVELS
                          for k in range(N_LEVELS)]]

    def pred(c, x):
        return net.pred(x.reshape(1), eps0, cue_j=c)[0]

    gc = jacfwd(pred, argnums=0)(c0, xj0)
    Ac = jacfwd(jacfwd(pred, argnums=0), argnums=1)(c0, xj0)

    def vj_at(c, x):
        cap = []
        net.run(x.reshape(1), eps0, capture=cap, cue_j=c)
        return torch.stack([cap[l]["v"][0, h, j] for l, h in heads])

    dv_c = jacfwd(vj_at, argnums=0)(c0, xj0)  # (nH, dh)
    dv_x = jacfwd(vj_at, argnums=1)(c0, xj0)  # (nH, dh)
    leak = [float((dv_x[hh] @ metrics[hh] @ dv_c[hh]) / max(float(dv_x[hh] @ metrics[hh] @ dv_x[hh]), 1e-300))
            for hh in range(len(heads))]
    return dict(d=[float(v) for v in d], da=[float(v) for v in da], d_levels=d_levels,
                gc=float(gc), Ac=float(Ac), leak=leak)


def measure(seed, which, n_seq):
    """Every site's measurements for one network (final or init)."""
    with settings.default_dtype(F64):
        checkpoint = torch.load(model_path(seed), weights_only=False)
        params, cfg = checkpoint[which], checkpoint["cfg"]
        data = eval_set(n_seq)
        sites = make_sites(data)
        heads = HM.heads_of(cfg)
        metrics = HM.value_metric(params, heads)
        with torch.no_grad():
            preds = predict(params, cfg, torch.as_tensor(data["src"]), torch.as_tensor(data["x"], dtype=F64),
                            torch.as_tensor(data["cue"], dtype=F64)).numpy()
        rows = []
        for site in sites:
            net = CuedNet(params, cfg, data, site)
            row = dict({k: v for k, v in site.items() if k != "causes"},
                       causes=[{k: v for k, v in c.items() if k != "delta"} for c in site["causes"]])
            row["pred_j"] = float(preds[site["b"], site["oj"]])
            row["pred_i"] = float(preds[site["b"], site["oq"]])
            row["heads"] = HM.head_centres(net, heads, metrics)
            row["E_next"] = HM.prediction_response(net)
            row["fo"] = HM.first_order(net, heads)
            row["cue_fo"] = cue_first_order(net, heads, metrics)
            row["cue"] = measure_cue_frame(net)
            row["q"] = FR.measure_site(net, "q")
            rows.append(row)
    return dict(seed=seed, which=which, rows=rows)


# ------------------------------------------------------------------ which paths carry the cue
PATH_GROUPS = ("ij", "row_j", "col_j", "row_i", "rest")
"""Logit groups: i -> j; from token j's own query (j -> any key, itself included); from the other queries
to j; from i to keys other than j; every other logit. The rest of the cue's effect (values, MLPs, the
residual stream) is what no logit carries."""


def _blocks_full(params, cfg, h, B):
    """streams/model.blocks without its interventions, with an additive bias B (L, NH, T, T) on every logit;
    returns the residual stream and the logits (L, NH, T, T)."""
    Bn, T, _ = h.shape
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    neg = torch.tensor(-1e9, dtype=h.dtype)
    all_logits = []
    for l, layer in enumerate(params["layers"]):
        u = M.ln(h, layer["g1"], cfg["ln"])
        qq, kk, vv = torch.split(u @ layer["Wqkv"], M.D, -1)
        heads = lambda t: t.reshape(Bn, T, M.NH, M.DH).permute(0, 2, 1, 3)
        qh, kh, vh = heads(qq), heads(kk), heads(vv)
        logits = torch.einsum("bhtd,bhsd->bhts", qh, kh) / math.sqrt(M.DH) + B[l][None]
        all_logits.append(logits[0])
        att = torch.softmax(torch.where(mask, logits, neg), -1)
        o = torch.einsum("bhts,bhsd->bhtd", att, vh)
        h = h + o.permute(0, 2, 1, 3).reshape(Bn, T, M.D) @ layer["Wo"]
        if cfg["mlp"]:
            hid = M.ln(h, layer["g2"], cfg["ln"]) @ layer["W1"] + layer["b1"]
            h = h + torch.nn.functional.gelu(hid, approximate="tanh") @ layer["W2"]
    return h, torch.stack(all_logits)


def path_terms(net):
    """The cue's first-order effect on the prediction (g_c) and on its slope in x_j (A_c), split by the
    logits it passes through: per group of PATH_GROUPS and block, sum over logits L of dp/dL dL/dc_j (and its
    derivative in x_j); and the totals."""
    i, j, n = net.i, net.j, net.n_tok
    eps0 = net.zero_eps()
    c0 = torch.tensor(net.site["c_j"], dtype=F64)
    L = net.cfg["L"]
    B0 = torch.zeros(L, M.NH, n, n, dtype=F64)
    masks = {g: torch.zeros(n, n, dtype=F64) for g in PATH_GROUPS}
    masks["ij"][i, j] = 1
    masks["row_j"][j, :] = 1
    masks["col_j"][:, j] = 1
    masks["col_j"][i, j] = masks["col_j"][j, j] = 0
    masks["row_i"][i, :] = 1
    masks["row_i"][i, j] = 0
    masks["rest"] = 1 - masks["ij"] - masks["row_j"] - masks["col_j"] - masks["row_i"]

    def stream(x, c, B):
        xv = net.values(x.reshape(1), eps0)
        h = embed(net.params, net.src, xv, net.cues(1, c), n)
        return _blocks_full(net.params, net.cfg, h, B)

    def p(x, c, B):
        return M.readout(net.params, stream(x, c, B)[0][0, i])

    def by_group(x):
        dpdB = torch.func.jacrev(p, argnums=2)(x, c0, B0)  # (L, NH, n, n)
        dLdc = jacfwd(lambda c: stream(x, c, B0)[1], argnums=0)(c0)
        prod = (dpdB * dLdc).sum(1)  # (L, n, n)
        return torch.stack([torch.stack([(prod[l] * masks[g]).sum() for g in PATH_GROUPS]) for l in range(L)])

    x0 = torch.tensor(net.site["x_j"], dtype=F64)
    g_groups = by_group(x0)
    A_groups = jacfwd(by_group)(x0)
    gc = jacfwd(lambda c: p(x0, c, B0))(c0)
    Ac = jacfwd(lambda x: jacfwd(lambda c: p(x, c, B0))(c0))(x0)
    return dict(groups=list(PATH_GROUPS), g=[[float(v) for v in row] for row in g_groups],
                A=[[float(v) for v in row] for row in A_groups], gc=float(gc), Ac=float(Ac))


def measure_paths(seed, which, n_seq):
    """path_terms at every site of one network (the sites of `measure`)."""
    with settings.default_dtype(F64):
        checkpoint = torch.load(model_path(seed), weights_only=False)
        params, cfg = checkpoint[which], checkpoint["cfg"]
        data = eval_set(n_seq)
        rows = []
        for site in make_sites(data):
            net = CuedNet(params, cfg, data, site)
            rows.append(dict(b=site["b"], S=site["S"], **path_terms(net)))
    return dict(seed=seed, which=which, rows=rows)


# ------------------------------------------------------------------ running
def run_train(seeds, steps, procs=4):
    return settings.run_tasks(train, [(s, steps) for s in seeds], f"{NAME}/train", procs=procs)


def run_measure(seeds, whiches, n_seq, procs=4):
    return settings.run_tasks(measure, [(s, w, n_seq) for s in seeds for w in whiches], f"{NAME}/measure",
                              procs=procs)


if __name__ == "__main__":
    settings.configure()
    what = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if what == "pilot":
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
        print(run_train([100], steps, procs=1)[0]["log"])
    elif what == "train":
        print([r["log"][-1] for r in run_train(SEEDS, STEPS)])
    elif what == "measure":
        n_seq = int(sys.argv[2]) if len(sys.argv) > 2 else N_SEQ
        run_measure(SEEDS, ("final", "init"), n_seq)
    elif what == "paths":
        n_seq = int(sys.argv[2]) if len(sys.argv) > 2 else N_SEQ
        settings.run_tasks(measure_paths, [(s, w, n_seq) for s in SEEDS for w in ("final", "init")],
                           f"{NAME}/paths", procs=4)
    elif what == "report":
        from . import cued_compose_report
        cued_compose_report.main()
