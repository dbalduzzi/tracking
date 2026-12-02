"""Experiment 4 (not every centre tracks): the head × cause map, from the closed form; and Experiment 7's
first-order composition. `measure` returns one network's map (cached as exp4/map), one row per site.

Per site and head (block l, head h), with the weight a bias on the one logit i -> j:
  * the head's output at i is v_{-j} + a_j (v_j - v_{-j}), with v_{-j} the renormalised average of
    the other positions' values (the held value); the input is token j's value x_j (moved in every path
    below the head), so v_j and v_{-j} are both functions of x_j and the head's centre is the value x^h at
    which v_j(x) is nearest v_{-j}(x) (exact where they meet). It is found on a grid over [-6, 6]
    and refined by Newton steps; 'edge' marks a centre at the grid's end (unreachable);
    'off' is the distance left, in token units (sqrt(f) over the speed of v_j - v_{-j} in x);
  * its gain at the arriving input: a_j, stored as 'aj' (the leverage on the value directions is 1 - a_j);
  * knowing (Definition 3): the centre's response to each cause, by the implicit function theorem
    at the minimum, dx^h/d eps = -f_x,eps / f_xx, against the incoming token's R_j.
Per site, for the network's prediction at i (Definition 1, extrinsic knowledge): its response to each
cause, against the next value's R_next; and the network's own earlier prediction of x_j (at the
query just before j).
First order, at the arriving input, for Experiment 7: g_h = dp/dmu_h and A_h = d2p/dmu_h dx_j for each
head's logit bias, and the same for the all-heads bias at i and the all-queries bias towards j.
"""

import numpy as np
import torch
from torch.func import jacfwd

from .. import settings
from . import model as M
from . import sites as SI

F64 = torch.float64
GRID = torch.linspace(-6, 6, 61, dtype=F64)
EDGE = 5.8  # a token-unit centre beyond this counts as at the grid's edge (unreachable)
S_REL = 0.03  # as jacframe.frame: least singular value kept, as a share of the largest
NEWTON_STEPS, NEWTON_H, NEWTON_MAX = 8, 0.01, 0.05  # the parabolic refinement: steps, difference, largest
# move


def heads_of(cfg):
    """Every head of a network: (block, head)."""
    return [(l, h) for l in range(cfg["L"]) for h in range(M.NH)]


def gap_sq_from_capture(cap, heads, i, j, batch_index=None):
    """||v_j - v_{-j}||^2 per head; batch_index None: every batch row for every head (grid);
    else head hh measured from batch row hh."""
    out = []
    for hh, (l, h) in enumerate(heads):
        if batch_index is None:
            v = cap[l]["v"][:, h]  # (Bn, T, dh)
            att = cap[l]["att"][:, h, i]  # (Bn, T)
            v_j = v[:, j]
            held = (torch.einsum("bt,btd->bd", att, v) - att[:, j : j + 1] * v_j) / (1 - att[:, j : j + 1])
            out.append(((v_j - held) ** 2).sum(-1))
        else:
            v = cap[l]["v"][hh, h]
            att = cap[l]["att"][hh, h, i]
            v_j = v[j]
            held = (att @ v - att[j] * v_j) / (1 - att[j])
            out.append(((v_j - held) ** 2).sum())
    return torch.stack(out)


def value_metric(params, heads):
    """Per head, the metric on value space that measures a value change as the least move of the
    head's own input along D (W_V's column space, cut at S_REL of the largest singular value):
    M = V diag(1/s^2) V^T for W_V = U diag(s) V^T."""
    out = []
    for (l, h) in heads:
        Wv = M.head_matrices(params, l, h)[2]
        U, s, Vt = torch.linalg.svd(Wv, full_matrices=False)
        keep = s >= S_REL * s[0]
        out.append(Vt[keep].T @ torch.diag(1 / s[keep] ** 2) @ Vt[keep])
    return out


def values_and_held(cap, heads, i, j, row=0):
    """v_j, the held value v_{-j} (nH, dh) and the gain a_j (nH,) from a capture, batch row `row`."""
    v_j, held, a_j = [], [], []
    for (l, h) in heads:
        v = cap[l]["v"][row, h]
        att = cap[l]["att"][row, h, i]
        v_j.append(v[j])
        held.append((att @ v - att[j] * v[j]) / (1 - att[j]))
        a_j.append(att[j])
    return torch.stack(v_j), torch.stack(held), torch.stack(a_j)


def _token_unit_centres(net, heads, eps0):
    """(a) Each head's centre in token units: the x at which v_j(x) is nearest v_{-j}(x), x moved in every
    path; a grid, then parabolic steps per head. Returns the centres (nH,), the squared gap left there and
    the speed of v_j - v_{-j} in x."""
    i, j = net.i, net.j
    n_heads = len(heads)
    with torch.no_grad():
        cap = []
        net.run(GRID, eps0, capture=cap)
        grid_gaps = gap_sq_from_capture(cap, heads, i, j)  # (nH, G)
        xs = GRID[grid_gaps.argmin(1)].clone()

        def gap_sq_at(xs):
            """||v_j - v_{-j}||^2 of head hh with token j at xs[hh]."""
            c = []
            net.run(xs, eps0, capture=c)
            return gap_sq_from_capture(c, heads, i, j, batch_index=True)

        for _ in range(NEWTON_STEPS):  # parabolic steps per head, clamped, accepted only if f falls
            f_minus, f0, f_plus = gap_sq_at(xs - NEWTON_H), gap_sq_at(xs), gap_sq_at(xs + NEWTON_H)
            slope = (f_plus - f_minus) / (2 * NEWTON_H)
            curvature = (f_plus - 2 * f0 + f_minus) / NEWTON_H**2
            step = torch.where(curvature > 0, -slope / curvature.clamp_min(1e-12),
                               -NEWTON_MAX * torch.sign(slope)).clamp(-NEWTON_MAX, NEWTON_MAX)
            x_new = (xs + step).clamp(GRID[0], GRID[-1])
            xs = torch.where(gap_sq_at(x_new) <= f0, x_new, xs)
        f_min = gap_sq_at(xs)

    def gap_at(xs):
        """v_j - v_{-j} of head hh with token j at xs[hh]."""
        c = []
        net.run(xs, eps0, capture=c)
        out = []
        for hh, (l, h) in enumerate(heads):
            v = c[l]["v"][hh, h]
            att = c[l]["att"][hh, h, i]
            out.append(v[j] - (att @ v - att[j] * v[j]) / (1 - att[j]))
        return torch.stack(out)

    jacobian = jacfwd(gap_at)(xs)  # (nH, dh, nH)
    speed = torch.stack([torch.linalg.norm(jacobian[hh, :, hh]) for hh in range(n_heads)])
    return xs, f_min, speed


def head_centres(net, heads, metrics):
    """Every head's centre at one site: in token units, and in closed form at the state with its response to
    each cause (the module docstring); one dict per head."""
    i, j = net.i, net.j
    eps0 = net.zero_eps()
    xj0 = torch.tensor([net.site["x_j"]], dtype=F64)
    dj = net.deltas[:, net.oj]
    xs, f_min, speed = _token_unit_centres(net, heads, eps0)

    # (b) the closed form at the state: v_j, v_{-j}, the token's direction t = dv_j/dx_j, and the
    # responses to each cause: of the input (v_j, x_j moving with the cause) and of the centre
    # (v_{-j}, made from the other tokens: x_j held at its value in every path into it)
    def values_at(eps, xj):
        """v_j, v_{-j} and a_j with the causes at eps and token j at xj."""
        c = []
        net.run(xj, eps, capture=c)
        return values_and_held(c, heads, i, j)

    with torch.no_grad():
        v_j, held, a_j = values_at(eps0, xj0)
    t = jacfwd(lambda x: values_at(eps0, x)[0])(xj0)[..., 0]  # (nH, dh)
    # t2: the speed of v_j - v_{-j} in x_j moved in every path (v_{-j} too, through the positions
    # and the query that read token j): the direction along which the token-unit centre is found
    t2 = jacfwd(lambda x: (lambda a: a[0] - a[1])(values_at(eps0, x)))(xj0)[..., 0]
    Rj = torch.tensor([c["R_j"] for c in net.site["causes"]], dtype=F64)
    Rv = jacfwd(lambda e: values_at(e, xj0 + e @ dj)[0])(eps0)  # (nH, dh, n_c)
    Ev = jacfwd(lambda e: values_at(e, xj0)[1])(eps0)  # (nH, dh, n_c)
    rows = []
    for hh, (l, h) in enumerate(heads):
        metric = metrics[hh]
        tt = float(t[hh] @ metric @ t[hh])
        Rt = (t[hh] @ metric @ Rv[hh]) / max(tt, 1e-300)  # along the token's direction, token units
        Et = (t[hh] @ metric @ Ev[hh]) / max(tt, 1e-300)
        difference = Rv[hh] - Ev[hh]
        num_val = torch.einsum("dc,de,ec->c", difference, metric, difference)
        den_val = torch.einsum("dc,de,ec->c", Rv[hh], metric, Rv[hh])
        gap = v_j[hh] - held[hh]
        # the linearised token-unit centre, x_j - <t2, M gap>/<t2, M t2>, and its response to each
        # cause with token j's value the free input (every path): -<t2, M (dv_j - dv_{-j})|_x>/<t2, M t2>
        t2h = t2[hh]
        tt2 = float(t2h @ metric @ t2h)
        dvj_context = Rv[hh] - t[hh][:, None] * Rj[None, :]
        Ex = -(t2h @ metric @ (dvj_context - Ev[hh])) / max(tt2, 1e-300)
        rows.append(dict(
            x_lin=float(net.site["x_j"] - (t2h @ metric @ gap) / max(tt2, 1e-300)),
            Ex=[float(v) for v in Ex], t2_norm=float(np.sqrt(tt2)),
            l=l, h=h, aj=float(a_j[hh]),
            x=float(xs[hh]), edge=bool(abs(float(xs[hh])) > EDGE),
            off=float(torch.sqrt(f_min[hh].clamp_min(0)) / speed[hh].clamp_min(1e-12)),
            # the arriving value's distance from the centre along the token's direction, and in all of E
            gap_tok=float((t[hh] @ metric @ gap) / max(tt, 1e-300)),
            gap_val=float(torch.sqrt(gap @ metric @ gap)), t_norm=float(np.sqrt(tt)),
            Rt=[float(v) for v in Rt], Et=[float(v) for v in Et],
            num_val=[float(v) for v in num_val], den_val=[float(v) for v in den_val]))
    return rows


def prediction_response(net):
    """The prediction's response to each cause (extrinsic knowledge, Definition 1), token j moving with it."""
    eps0 = net.zero_eps()
    dj = net.deltas[:, net.oj]

    def prediction(eps):
        """The prediction at i with the causes at eps."""
        return net.pred((net.site["x_j"] + eps @ dj).reshape(1), eps, ablate=None)[0]

    E_next = jacfwd(prediction)(eps0)
    return [float(v) for v in E_next]


def first_order(net, heads):
    """The first-order terms at the arriving input (Experiment 7): per head's logit bias, g = dp/dmu and
    A = d2p/dmu dx_j; J = dp/dx_j; and g, A for the bias in every head at i ('q') and towards j ('a')."""
    i, j = net.i, net.j
    eps0 = net.zero_eps()
    xj0 = torch.tensor(net.site["x_j"], dtype=F64)

    def prediction_head_biases(mus, xj):
        """The prediction with a bias mus[hh] on head hh's logit i -> j."""
        bias = {(l, h, i, j): mus[hh] for hh, (l, h) in enumerate(heads)}
        return net.pred(xj.reshape(1), eps0, bias=bias)[0]

    def prediction_query_bias(mu, xj):
        """The prediction with a bias mu on the logit i -> j in every head."""
        return net.pred(xj.reshape(1), eps0, bias_q=(i, j, mu))[0]

    def prediction_all_bias(mu, xj):
        """The prediction with a bias mu on every logit towards j."""
        return net.pred(xj.reshape(1), eps0, bias_all=(j, mu))[0]

    mus0 = torch.zeros(len(heads), dtype=F64)
    g = jacfwd(prediction_head_biases, argnums=0)(mus0, xj0)
    A = jacfwd(jacfwd(prediction_head_biases, argnums=0), argnums=1)(mus0, xj0)
    J = jacfwd(prediction_head_biases, argnums=1)(mus0, xj0)
    m0 = torch.tensor(0.0, dtype=F64)
    gq = jacfwd(prediction_query_bias, argnums=0)(m0, xj0)
    Aq = jacfwd(jacfwd(prediction_query_bias, argnums=0), argnums=1)(m0, xj0)
    ga = jacfwd(prediction_all_bias, argnums=0)(m0, xj0)
    Aa = jacfwd(jacfwd(prediction_all_bias, argnums=0), argnums=1)(m0, xj0)
    return dict(g=[float(v) for v in g], A=[float(v) for v in A], J=float(J),
                gq=float(gq), Aq=float(Aq), ga=float(ga), Aa=float(Aa))


def run_model(params, cfg, data, sites, with_first_order=True):
    """The map's rows for every site: the site, its causes (without their impulse vectors), every head's
    centres, the prediction's responses and the first-order terms."""
    heads = heads_of(cfg)
    metrics = value_metric(params, heads)
    with torch.no_grad():
        preds = M.predict(params, cfg, torch.as_tensor(data["src"]),
                          torch.as_tensor(data["x"], dtype=F64)).numpy()
    out = []
    for site in sites:
        net = SI.Net(params, cfg, data, site)
        row = dict({k: v for k, v in site.items() if k not in ("causes",)},
                   causes=[{k: v for k, v in c.items() if k != "delta"} for c in site["causes"]])
        row["heads"] = head_centres(net, heads, metrics)
        row["E_next"] = prediction_response(net)
        row["pred_i"] = float(preds[site["b"], site["oq"]])
        row["pred_j"] = float(preds[site["b"], site["oj"]])  # the network's own earlier prediction of x_j
        if with_first_order:
            row["fo"] = first_order(net, heads)
        out.append(row)
    return out


def measure(variant, seed, which, n_seq):
    """The map of one network (final or init) on n_seq evaluation sequences."""
    with settings.default_dtype(F64):
        params, cfg = SI.load(variant, seed, which)
        data = SI.eval_set(cfg["task"], n_seq)
        sites = SI.make_sites(data, cfg["task"])
        rows = run_model(params, cfg, data, sites)
    return dict(variant=variant, seed=seed, which=which, cfg=cfg, rows=rows)
