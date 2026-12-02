"""Experiment 2 (attention as the optimal gain): the measurements of one network (task, arch, seed), trained
and untrained; `measure` returns them, cached as exp2/measure. Experiment 3 (icl.py) reuses the tools.

A. Calibration (NCAL sequences). At the readout query, per head: attention a_j on each measurement
   token j against the optimal coefficients w*_j (tasks.optimal), both renormalised over the N measurement
   tokens: Pearson correlation per sequence; KL(w* || a) per sequence (and KL(w* || uniform) as the
   baseline); the slope of the logit s_j (= log a_j + const) on log precision -2 log sigma_j and on
   log w*_j, within sequences (demeaned per sequence, pooled); the readout's attention to itself
   against the prior's optimal share 1 - sum w*. The network gain g_j = d theta_hat / d y_j (autograd)
   against w*_j. Saturation: the share of (head, token) with a_j (1 - a_j) < 0.01, split into closed
   (a_j < 1/2) and open (a_j > 1/2) gains. The test error variance against the optimal estimator's.
B. Knowing (NCEN sequences, every token j). Per head, at the readout query, the held value v_-j (the
   renormalised average of the other positions' values). Mapped to token j's measurement y_j (the
   network's input at j, token j's cue and position held):
     centre_val  argmin_y ||v_j(y) - v_-j||  (the head's own output as the response);
     centre_out  the y with r_h . (v_j(y) - v_-j) = 0, r_h = d theta_hat / d o_h the head's readout
                 direction (the network's output as the response, the head's logit as the weight),
   v_j(y) the head's value at j with y_j = y (in layer 2, the layer-1 residual at j recomputed), by a
   grid and Gauss-Newton steps. Compared with the optimal leave-one-out prediction loo_j = E[y_j|y_-j]
   (also loo_target_j and sm_j): R^2, the median distance in spreads sqrt(Var(y_j|y_-j)), and the
   error variance of the centre about theta_j against the optimum's P_j. Definition 3's kappa with
   the latent as the cause: the causes are theta (static), or theta_0 and the walk's innovations
   (drift); the input's response ∂_s y_j (R) and the centre's ∂_s centre_j (Ehat), u_s the cause, by central
   differences (the whole network recomputed); kappa_bar = 1 - sum (R - Ehat)^2 / sum R^2 pooled over causes
   and sequences,
   with the references' kappa_bar (loo, sm, the uniform average of the others).
   The gain's calibration (§3.4, 'The gain'): the gain a_j implies an error variance
   sigma_j^2 a_j/(1 - a_j) for the centre; the actual is the mean (centre - theta_j)^2, in ten bins of the
   implied; the mean log ratio over bins (0 when calibrated, negative when overconfident). It is stored
   under the key 'k2c_cal'.
C. Composition (NF sequences x tokens FTOK). jacframe.frame (the numerical measurement of Appendix A.4,
   its steps extended to 40), input y_j, response theta_hat, Sigma = Var(y_j | y_-j):
     all     the network-level weight, a bias on every logit towards j (every head, layer, query);
     head    one head's logit from the readout query to j (checks centre_out).
   Kind, wander, centre, and the centre's distance from loo_j in spreads.
"""

import math

import torch

from jacframe import frame as jframe

from .. import settings
from ..frames import jacframe_steps
from . import tasks
from . import train

NCAL, NCEN = settings.by_mode(4000, 400), settings.by_mode(400, 40)
FTOK = (0, 3, 6, 9, 11)
GRID = torch.linspace(-10, 10, 81, dtype=torch.float64)
HH = 1e-5  # the step of the central differences in the Gauss-Newton search
YMAX = 30.0  # the search's bound on a centre; one within 1 of it counts as not found
WARM_ITERS = 10
DELTA = 0.02  # the step of the central differences in the causes
VALUE_STEP = 1e-4  # the step of the central difference for a head's value gain r . dv/dy
SATURATED_LEVERAGE = 0.01  # a gain a_j counts as saturated where its leverage a_j (1 − a_j) is below this
OPEN = 0.99  # a gain counts as open (attention wholly on one token) above this
WITH_LEVERAGE = 0.95  # 'leverage': the share of tokens with a gain at most this
LEVELS = jframe.levels_over(0.0, (-3.0, 3.0), 8)
JF_STEPS = dict(CENTRE_STEPS=40, ZERO_STEPS=40)  # jacframe's Gauss-Newton steps, extended


def row_correlation(a, b):
    """The Pearson correlation of each row of a with the same row of b."""
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-300)


def within_slope(yv, xv):
    """Pooled OLS slope of yv on xv after demeaning both within each row."""
    yd = yv - yv.mean(1, keepdim=True)
    xd = xv - xv.mean(1, keepdim=True)
    return float((xd * yd).sum() / (xd * xd).sum())


def kl(p, q):
    """KL(p || q) per row."""
    return (p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log())).sum(1)


def median(x):
    """The median of a tensor, as a float."""
    return float(x.median())


def r2(est, ref):
    """R² of est against ref."""
    return float(1 - ((est - ref) ** 2).sum() / ((ref - ref.mean()) ** 2).sum())


def run_captured(net, feats):
    """The network's estimate and its per-layer capture (model.py), without gradients."""
    cap = []
    with torch.no_grad():
        out = net(feats, capture=cap)
    return out, cap


def network_gain(net, feats):
    """The network's gain g_j = d theta_hat / d y_j on each measurement token (B, n), by autograd."""
    inputs = feats.clone().requires_grad_(True)
    out = net(inputs)
    (grad,) = torch.autograd.grad(out.sum(), inputs)
    return grad[:, :-1, 0]


def readout_dirs(net, feats):
    """r_h = d theta_hat / d o_h at the readout, per (layer, head): (B, dh)."""
    B = feats.shape[0]
    deltas = {(l, h): torch.zeros(B, net.dh, requires_grad=True) for l in range(net.n_layers)
              for h in range(net.n_heads)}
    out = net(feats, add_o=deltas)
    keys = list(deltas)
    grads = torch.autograd.grad(out.sum(), [deltas[k] for k in keys])
    return dict(zip(keys, grads))


def value_fn(net, feats, l, h):
    """value_at(y): y (B, n, K) candidate measurements for each token j -> (B, n, K, dh), head (l, h)'s
    value at position j with token j's measurement replaced (everything else as in feats)."""
    B, T, _ = feats.shape
    n = T - 1
    _, _, _, _, Wv, bv = net.head_parameters(l, h)
    if l == 0:

        def value_at(y):
            """Layer 0: the value of each token from its own features."""
            n_candidates = y.shape[-1]
            candidate_feats = feats[:, :n, None, :].expand(B, n, n_candidates, feats.shape[-1]).clone()
            candidate_feats[..., 0] = y
            emb = net.embed(candidate_feats) + net.pos[:n][None, :, None, :]
            u = net.layers[0]["ln1"](emb)
            return u @ Wv.T + bv

        return value_at

    def value_at(y):
        """A later layer: the residual stream at j recomputed with token j's measurement replaced."""
        n_candidates = y.shape[-1]
        out = torch.empty(B, n, n_candidates, net.dh)
        for j in range(n):
            feats_j = feats[:, None].expand(B, n_candidates, T, feats.shape[-1]).clone()
            feats_j[:, :, j, 0] = y[:, j, :]
            feats_j = feats_j.reshape(B * n_candidates, T, feats.shape[-1])
            residual = net.blocks(net.embed_tokens(feats_j[:, : j + 1]), upto=l)
            u = net.layers[l]["ln1"](residual[:, j])
            out[:, j] = (u @ Wv.T + bv).reshape(B, n_candidates, net.dh)
        return out

    return value_at


def held(cap, l, h):
    """The held value v_-j for every measurement token j at the readout query: (B, n, dh); and the
    readout query's attention a (B, T)."""
    att = cap[l]["att"][:, h, -1, :]
    values = cap[l]["v"][:, h]
    o = (att[:, :, None] * values).sum(1)
    n = att.shape[1] - 1
    a_j = att[:, :n, None]
    return (o[:, None, :] - a_j * values[:, :n]) / (1 - a_j), att


def solve(value_at, c, r=None, y0=None, iters=20):
    """Per (sequence, token): y minimising ||value_at(y) - c||^2 (r None) or (r . (value_at(y) - c))^2. A
    grid, then Gauss-Newton steps with a backtracking choice among step lengths. Returns (y, cost, last
    step)."""
    B, n, _ = c.shape

    def residual(Y):
        """The residual at candidate measurements Y (B, n, K)."""
        d = value_at(Y) - c[:, :, None, :]
        if r is not None:
            d = (d * r[:, None, None, :]).sum(-1, keepdim=True)
        return d

    if y0 is None:
        grid = GRID.expand(B, n, len(GRID))
        cost = (residual(grid) ** 2).sum(-1)
        y = grid.gather(-1, cost.argmin(-1, keepdim=True))[..., 0]
    else:
        y = y0.clone()
    step_lengths = torch.tensor([1.0, 0.5, 0.25, 0.125, 1 / 16, 1 / 64, 0.0])
    last = torch.zeros_like(y)
    for _ in range(iters):
        R = residual(torch.stack([y, y + HH, y - HH], -1))
        r0, Jy = R[..., 0, :], (R[..., 1, :] - R[..., 2, :]) / (2 * HH)
        step = (-(Jy * r0).sum(-1) / (Jy * Jy).sum(-1).clamp_min(1e-300)).clamp(-2, 2)
        trial = y[..., None] + step_lengths * step[..., None]
        trial_cost = (residual(trial) ** 2).sum(-1)
        best = trial_cost.argmin(-1, keepdim=True)
        y_new = trial.gather(-1, best)[..., 0].clamp(-YMAX, YMAX)
        last = (y_new - y).abs()
        y = y_new
        if float(last.max()) < 1e-11:
            break
    cost = (residual(y[..., None]) ** 2).sum(-1)[..., 0]
    return y, cost, last


def centres(net, feats, y0=None):
    """Every head's centre_val and centre_out at the readout query, per token: dict (l, h) -> dict."""
    _, cap = run_captured(net, feats)
    directions = readout_dirs(net, feats)
    out = {}
    with torch.no_grad():
        for l in range(net.n_layers):
            for h in range(net.n_heads):
                c, att = held(cap, l, h)
                value_at = value_fn(net, feats, l, h)
                start = None if y0 is None else y0[(l, h)]
                iters = 20 if start is None else WARM_ITERS  # warm-started from the unperturbed centre
                y_val, cost_val, last_val = solve(value_at, c, None, None if start is None else start["val"],
                                                  iters=iters)
                y_out, cost_out, last_out = solve(value_at, c, directions[(l, h)],
                                                  None if start is None else start["out"], iters=iters)
                own = feats[:, :-1, 0]
                d_own = value_at(own[..., None])[..., 0, :] - c
                gap = (d_own**2).sum(-1)
                gap_out = ((d_own * directions[(l, h)][:, None, :]).sum(-1)) ** 2
                if start is None:
                    # Algorithm 1's convention: the root reached from the arriving input; the grid's best
                    # root only where none is reached from there (the projected equation can have several)
                    y_near, cost_near, last_near = solve(value_at, c, directions[(l, h)], own.clone(),
                                                         iters=20)
                    near = (cost_near <= 1e-6 * gap_out.clamp_min(1e-300)) & (y_near.abs() < YMAX - 1)
                    y_out, cost_out, last_out = (torch.where(near, y_near, y_out),
                                                 torch.where(near, cost_near, cost_out),
                                                 torch.where(near, last_near, last_out))
                found_out = (cost_out <= 1e-6 * gap_out.clamp_min(1e-300)) & (y_out.abs() < YMAX - 1)
                found_val = y_val.abs() < YMAX - 1
                out[(l, h)] = dict(val=y_val, out=y_out, cost_val=cost_val, gap=gap, cost_out=cost_out,
                                   last=torch.maximum(last_val, last_out), a=att, found_val=found_val,
                                   found_out=found_out)
    return out


def causes(task, n=tasks.N):
    """The causes' directions in y: e_s (n,). static: theta; drift: theta_0 and the innovations."""
    if task == "drift":
        directions = ([tasks.S0 * torch.ones(n)]
                      + [tasks.Q * (torch.arange(n) >= s).double() for s in range(1, n)])
    else:
        directions = [tasks.S0 * torch.ones(n)]
    return torch.stack(directions)


def kappa_bar(Ehat, R, mask=None):
    """Ehat (S, B, n) the estimate's responses; R (S, n) the input's. Pooled per token j over causes
    and sequences (those in mask (B, n), if given), and over everything."""
    included = torch.ones(Ehat.shape[1:]) if mask is None else mask.double()
    num = (((R[:, None, :] - Ehat) ** 2) * included).sum((0, 1))
    den = ((R[:, None, :] ** 2) * included).sum((0, 1))
    return (1 - num / den.clamp_min(1e-300)).tolist(), float(1 - num.sum() / den.sum())


def gain_calibration(implied, err2, bins=10):
    """The gain's calibration (cached under the key 'k2c_cal'): over bins of the implied error variance,
    the mean of log(mean implied / mean actual), and the slope of log actual on log implied."""
    order = implied.argsort()
    chunks = torch.chunk(order, bins)
    log_implied, log_actual = [], []
    for chunk in chunks:
        log_implied.append(math.log(float(implied[chunk].mean())))
        log_actual.append(math.log(float(err2[chunk].mean())))
    log_implied, log_actual = torch.tensor(log_implied), torch.tensor(log_actual)
    ratio = float((log_implied - log_actual).mean())
    xd = log_implied - log_implied.mean()
    slope = float((xd * (log_actual - log_actual.mean())).sum() / (xd * xd).sum())
    return dict(log_ratio=ratio, slope=slope, bins=list(zip(log_implied.tolist(), log_actual.tolist())))


def calibration(net, batch, opt):
    """Part A: the error against the optimum's, the optimum's own features, each head's attention against
    the optimal coefficients, and the network's gain against them."""
    n = tasks.N
    est, cap = run_captured(net, batch["feats"])
    gain = network_gain(net, batch["feats"])
    w = opt["w"]
    w_normed = w / w.sum(1, keepdim=True)
    log_precision = -2 * batch["sigma"].log()
    log_w = w.clamp_min(1e-12).log()
    res = dict(mse=float(((est - batch["target"]) ** 2).mean()), opt_mse=float(opt["mse"].mean()))
    res["opt_mse_emp"] = float(((opt["est"] - batch["target"]) ** 2).mean())
    log_lo, log_hi = math.log(tasks.SIG_LO), math.log(tasks.SIG_HI)
    mean_var = (math.exp(2 * log_hi) - math.exp(2 * log_lo)) / (2 * (log_hi - log_lo))
    equal = tasks.S0**2 / (n * tasks.S0**2 + mean_var)
    # the best estimator with one coefficient on every token (static target)
    res["uniform_mse_emp"] = float(((equal * batch["y"].sum(1) - batch["target"]) ** 2).mean())
    res["mse_ratio_expected"] = res["mse"] / res["opt_mse"]
    res["mse_ratio"] = res["mse"] / res["opt_mse_emp"]  # against the optimum's error on the same sequences
    res["opt_slope_prec"] = within_slope(log_w, log_precision)
    res["kl_uniform"] = median(kl(w_normed, torch.full_like(w_normed, 1 / n)))
    res["prior_opt"] = float((1 - w.sum(1)).mean())
    res["opt_profile"] = w.mean(0).tolist()
    heads = []
    directions = readout_dirs(net, batch["feats"])
    y = batch["feats"][:, :-1, 0]
    for l in range(net.n_layers):
        for h in range(net.n_heads):
            heads.append(_head_calibration(net, batch, cap, directions, y, gain, w_normed, log_precision,
                                           log_w,
                                           l, h))
    res["heads"] = heads
    res["gain"] = dict(
        corr=median(row_correlation(gain, w)),
        rel_err=median((gain - w).norm(dim=1) / w.norm(dim=1)),
        sum=float(gain.sum(1).mean()),
        sum_opt=float(w.sum(1).mean()),
        slope=float(((gain - gain.mean()) * (w - w.mean())).sum() / ((w - w.mean()) ** 2).sum()),
        profile=gain.mean(0).tolist(),
        slope_prec=within_slope(gain.clamp_min(1e-12).log(), log_precision),
        neg=float((gain <= 0).double().mean()),
    )
    return res


def _head_calibration(net, batch, cap, directions, y, gain, w_normed, log_precision, log_w, l, h):
    """One head's part A: its attention against the optimal coefficients, its logit's slopes, its
    saturation, and its value gain r_h . dv_j/dy_j and share of the network's gain."""
    n = tasks.N
    with torch.no_grad():
        value_at = value_fn(net, batch["feats"], l, h)
        values_pm = value_at(torch.stack([y + VALUE_STEP, y - VALUE_STEP], -1))
        value_gain = (((values_pm[..., 0, :] - values_pm[..., 1, :]) / (2 * VALUE_STEP))
                      * directions[(l, h)][:, None, :]).sum(-1)
    att = cap[l]["att"][:, h, -1, :]
    att_measurements = att[:, :n]
    att_normed = att_measurements / att_measurements.sum(1, keepdim=True)
    logit = (cap[l]["q"][:, h, -1, None, :] * cap[l]["k"][:, h]).sum(-1) / math.sqrt(net.dh)
    logit_measurements = logit[:, :n]
    saturated = att_measurements * (1 - att_measurements) < SATURATED_LEVERAGE
    return dict(
        layer=l,
        head=h,
        corr=median(row_correlation(att_normed, w_normed)),
        corr_prec=median(row_correlation(logit_measurements, log_precision)),
        kl=median(kl(w_normed, att_normed)),
        slope_prec=within_slope(logit_measurements, log_precision),
        slope_w=within_slope(logit_measurements, log_w),
        self=float(att[:, n].mean()),
        sat=float(saturated.double().mean()),
        sat_closed=float((saturated & (att_measurements < 0.5)).double().mean()),
        sat_open=float((saturated & (att_measurements > 0.5)).double().mean()),
        any_open=float((att_measurements > OPEN).any(1).double().mean()),
        leverage=float((att_measurements <= WITH_LEVERAGE).double().mean()),
        profile=att_measurements.mean(0).tolist(),
        vgain_profile=value_gain.mean(0).tolist(),
        vgain_slope_prec=within_slope(value_gain.abs().clamp_min(1e-12).log(), log_precision),
        vgain_cv=median(value_gain.std(1) / value_gain.abs().mean(1)),
        share_gain=float((att_measurements * value_gain).sum(1).mean() / gain.sum(1).mean()),
    )


def knowing(net, task, batch, opt):
    """Part B: every head's centres against the optimal predictions, their κ with the latent as the cause,
    and their calibration; with the references' κ and calibration."""
    feats = batch["feats"]
    base = centres(net, feats)
    directions = causes(task)
    responses = {k: {"val": [], "out": []} for k in base}
    for e in directions:
        y0 = {k: dict(val=v["val"], out=v["out"]) for k, v in base.items()}
        plus, minus = feats.clone(), feats.clone()
        plus[:, :-1, 0] += DELTA * e
        minus[:, :-1, 0] -= DELTA * e
        centres_plus, centres_minus = centres(net, plus, y0), centres(net, minus, y0)
        for k in base:
            for mapping in ("val", "out"):
                responses[k][mapping].append((centres_plus[k][mapping] - centres_minus[k][mapping])
                                             / (2 * DELTA))
    spread = opt["var_loo"].sqrt()
    theta = batch["theta"]
    rows = {}
    for k, c in base.items():
        row = dict(layer=k[0], head=k[1])
        for mapping in ("val", "out"):
            row[mapping] = _centre_against_optimum(c, mapping, responses[k][mapping], directions, batch, opt,
                                                   spread, theta)
        row["fit_val"] = median(1 - c["cost_val"] / c["gap"].clamp_min(1e-300))
        row["last_step_max"] = float(c["last"].max())
        rows[f"{k[0]}{k[1]}"] = row
    return dict(heads=rows, ref=_reference_kappas(task, batch, opt, directions, theta))


def _centre_against_optimum(c, mapping, responses, directions, batch, opt, spread, theta):
    """One head's centre (mapping 'val' or 'out') where found: R² and distances against loo, loo_target
    and sm, its error against the optimum's, per-token distances, κ, and its gain's calibration."""
    found = c["found_" + mapping]
    y = c[mapping][found]
    loo, loo_target, sm, theta_found, err_var, spread_found = (
        opt["loo"][found], opt["loo_target"][found], opt["sm"][found], theta[found], opt["P"][found],
        spread[found])
    distance = (y - loo).abs() / spread_found
    out = dict(
        found=float(found.double().mean()),
        r2_loo=r2(y, loo),
        r2_loo_target=r2(y, loo_target),
        r2_sm=r2(y, sm),
        dist_med=median(distance),
        dist_target_med=median((y - loo_target).abs() / spread_found),
        dist_sm_med=median((y - sm).abs() / spread_found),
        within_half=float((distance < 0.5).double().sum() / found.numel()),
        err_ratio=float(((y - theta_found) ** 2).mean() / err_var.mean()),
        err_ratio_med=median((y - theta_found) ** 2 / err_var),
        dist_tok=[median(((c[mapping][:, j] - opt["loo"][:, j]).abs() / spread[:, j])[found[:, j]])
                  if found[:, j].any() else float("nan") for j in range(tasks.N)],
        dist_target_tok=[median(((c[mapping][:, j] - opt["loo_target"][:, j]).abs()
                                 / spread[:, j])[found[:, j]])
                         if found[:, j].any() else float("nan") for j in range(tasks.N)],
    )
    out["kappa_tok"], out["kappa"] = kappa_bar(torch.stack(responses), directions, found)
    gains = c["a"][:, :-1][found]
    implied = batch["sigma"][found] ** 2 * gains / (1 - gains)
    out["k2c_cal"] = gain_calibration(implied, (y - theta_found) ** 2)
    return out


def _reference_kappas(task, batch, opt, directions, theta):
    """The references' κ (loo, sm, the uniform average of the others and loo_target, as linear maps of y)
    and the calibration of loo and sm under the optimal coefficients."""
    n = tasks.N
    ref = {}
    for name in ("loo", "sm", "uniform", "loo_target"):
        responses = []
        for e in directions:
            y_plus, y_minus = batch["y"] + DELTA * e, batch["y"] - DELTA * e
            if name == "uniform":
                centre_plus = (y_plus.sum(1, keepdim=True) - y_plus) / (n - 1)
                centre_minus = (y_minus.sum(1, keepdim=True) - y_minus) / (n - 1)
            else:
                centre_plus = tasks.optimal(task, y_plus, batch["sigma"])[name]
                centre_minus = tasks.optimal(task, y_minus, batch["sigma"])[name]
            responses.append((centre_plus - centre_minus) / (2 * DELTA))
        kappa_tok, kappa = kappa_bar(torch.stack(responses), directions)
        ref[name] = dict(kappa=kappa, kappa_tok=kappa_tok)
    a_opt = opt["w"]
    implied = batch["sigma"] ** 2 * a_opt / (1 - a_opt)
    ref["loo"]["k2c_cal"] = gain_calibration(implied.flatten(), ((opt["loo"] - theta) ** 2).flatten())
    ref["sm"]["k2c_cal"] = gain_calibration(implied.flatten(), ((opt["sm"] - theta) ** 2).flatten())
    return ref


def measure_frame(F, x0, Sigma):
    """jacframe.frame of a system F(x, z) for a weight z['mu'] at 0, over LEVELS, with more steps: its kind,
    dimension, wander ω and, where there is a frame, its centre x_hat, reach and leverage at the centre."""
    with jacframe_steps(**JF_STEPS):
        with torch.no_grad():
            frame = jframe.frame(F, lambda m: dict(mu=torch.as_tensor(float(m))), x0, 0.0, Sigma,
                                 levels=LEVELS)
    out = dict(kind=frame["kind"], d=int(frame["d"]), omega=float(frame["omega"]))
    if frame["d"] > 0:
        out.update(x_hat=float(frame["x_hat"][0]), reach=float(frame["reach"]),
                   lev_centre=float(frame.get("lev_centre", float("nan"))))
    return out


def composition(net, batch, opt, closed, closed_a, n_frames, n_frames_heads):
    """The network's frame (a bias on every logit towards token j) and each head's frame measured at the
    output (a bias on its one logit from the readout to j), numerically, on n_frames sequences (per head, the
    first n_frames_heads), with the closed-form centre for comparison."""
    T = tasks.N + 1
    rows = []
    gain = network_gain(net, batch["feats"][:n_frames])
    for i in range(n_frames):
        feats0 = batch["feats"][i : i + 1]
        for j in FTOK:

            def system(bias_of):
                """F(x, z): the estimate with token j's measurement x and the bias bias_of(z['mu'])."""
                def F(x, z):
                    feats = feats0 + onehot * (x[0] - feats0[0, j, 0])
                    return net(feats, **bias_of(z["mu"]))

                return F

            onehot = torch.zeros(1, T, feats0.shape[-1])
            onehot[0, j, 0] = 1.0
            x0 = feats0[0, j, 0:1].clone()
            Sigma = opt["var_loo"][i, j].reshape(1, 1)
            spread = float(opt["var_loo"][i, j].sqrt())
            row = dict(seq=i, tok=j, y=float(x0), loo=float(opt["loo"][i, j]),
                       loo_target=float(opt["loo_target"][i, j]), spread=spread,
                       theta=float(batch["theta"][i, j]), sigma=float(batch["sigma"][i, j]),
                       g=float(gain[i, j]))
            row["all"] = measure_frame(system(lambda mu: dict(bias_all=(j, mu))), x0, Sigma)
            row["heads"] = {}
            for l in (range(net.n_layers) if i < n_frames_heads else []):
                for h in range(net.n_heads):
                    head = measure_frame(system(lambda mu, l=l, h=h: dict(bias={(l, h, T - 1, j): mu})), x0,
                                         Sigma)
                    head["closed_out"] = float(closed[f"{l}{h}"][i, j])
                    head["a"] = float(closed_a[f"{l}{h}"][i, j])
                    row["heads"][f"{l}{h}"] = head
            rows.append(row)
    return rows


def summarise_composition(rows):
    """Part C's summary: per weight ('all', and each head), the share of sites with a frame, the kinds, and
    where there is a frame the centre's distance from loo and from the closed-form centre, ω and R²; and
    the calibration of the network's frame."""
    def stats(items):
        """The summary of one weight's sites."""
        frames = [r for r in items if r["kind"] == "frame"]
        out = dict(n=len(items), frame=len(frames) / max(1, len(items)), kinds={})
        for r in items:
            out["kinds"][r["kind"]] = out["kinds"].get(r["kind"], 0) + 1
        if frames:
            distance = torch.tensor([abs(r["x_hat"] - r["loo"]) / r["spread"] for r in frames])
            out["dist_loo_med"] = median(distance)
            out["within_half"] = float((distance < 0.5).double().mean())
            out["omega_med"] = median(torch.tensor([r["omega"] for r in frames]))
            x_hats = torch.tensor([r["x_hat"] for r in frames])
            loos = torch.tensor([r["loo"] for r in frames])
            out["r2_loo"] = r2(x_hats, loos) if len(frames) > 2 else float("nan")
            if "closed_out" in frames[0]:
                to_closed = torch.tensor([abs(r["x_hat"] - r["closed_out"]) / r["spread"] for r in frames
                                          if r["closed_out"] == r["closed_out"]])
                out["closed_found"] = len(to_closed) / len(frames)
                if len(to_closed):
                    out["dist_closed_med"] = median(to_closed)
                    out["dist_closed_max"] = float(to_closed.max())
        return out

    network_rows = [dict(r["all"], loo=r["loo"], spread=r["spread"]) for r in rows]
    res = dict(all=stats(network_rows), heads={})
    for k in rows[0]["heads"]:
        res["heads"][k] = stats([dict(r["heads"][k], loo=r["loo"], spread=r["spread"]) for r in rows
                                 if k in r["heads"]])
    frames = [r for r in rows if r["all"]["kind"] == "frame" and 0 < r["g"] < 1]
    if len(frames) >= 10:
        implied = torch.tensor([r["sigma"] ** 2 * r["g"] / (1 - r["g"]) for r in frames])
        err2 = torch.tensor([(r["all"]["x_hat"] - r["theta"]) ** 2 for r in frames])
        res["all"]["k2c_cal"] = gain_calibration(implied, err2, bins=5)
    return res


def plan(arch, seed):
    """The parts measured: A and B for every network; C, the numerical frames, on seed 0 for the one-layer
    networks (16 sequences, 6 for the heads) and on every seed for the two-layer ones (12 and 4)."""
    if arch.startswith("2L"):
        return "ABC", settings.by_mode(12, 2), settings.by_mode(4, 1)
    return ("ABC" if seed == 0 else "AB"), settings.by_mode(16, 2), settings.by_mode(6, 1)


def measure(task, arch, seed):
    """Every measurement of one network, trained and untrained."""
    parts, n_frames, n_frames_heads = plan(arch, seed)
    with settings.default_dtype(torch.float64):
        batch = tasks.draw(task, NCAL, torch.Generator().manual_seed(2024 + seed))
        opt = tasks.optimal(task, batch["y"], batch["sigma"])
        ncen = settings.by_mode(120, 20) if (task == "drift" and arch.startswith("2L")) else NCEN
        batch_centres = {k: v[:ncen] for k, v in batch.items()}
        opt_centres = {k: v[:ncen] for k, v in opt.items() if v.dim() > 0 and v.shape[0] == NCAL}
        result = dict(task=task, arch=arch, seed=seed, parts=parts, ncen=ncen)
        for kind in ("trained", "untrained"):
            net = train.load(task, arch, seed, init=(kind == "untrained"))
            r = {}
            if "A" in parts:
                r["calibration"] = calibration(net, batch, opt)
            if "B" in parts:
                r["knowing"] = knowing(net, task, batch_centres, opt_centres)
            if "C" in parts:
                base = centres(net, batch_centres["feats"][:n_frames])
                closed = {f"{l}{h}": torch.where(v["found_out"], v["out"],
                                                 torch.full_like(v["out"], float("nan")))
                          for (l, h), v in base.items()}
                closed_a = {f"{l}{h}": v["a"][:, :-1] for (l, h), v in base.items()}
                rows = composition(net, batch_centres, opt_centres, closed, closed_a, n_frames,
                                   n_frames_heads)
                r["composition_rows"] = rows
                r["composition"] = summarise_composition(rows)
            result[kind] = r
    return result
