"""Experiment 7 (when heads' frames compose): the network-level frames, by jacframe.frame (Appendix A.4's
numerical measurement), and their knowing. `measure` returns one network's rows (cached as exp7/frames).

The system: the network's prediction at the query i, as a function of token j's value x_j (moved in
every path), the other tokens its state. Weights (levels: 8 over [-3, 3] in the logit):
  q     a bias on the logit i -> j in every head of every block (all heads, the query i);
  all   a bias on every logit towards j (every head, block and query);
  h<l><h>  (with 'heads') a bias on the one logit i -> j of one head: its frame measured at the output.
Sigma: the variance of x_j about its optimal prediction from its source's past (Kalman). Steps:
jacframe's Gauss-Newton steps extended to 40 (centre) and 40 (each level's zero), so that distant
centres are reached (with 8 steps, none more than 8 spreads away).
Where there is a frame, knowing: the centre's response to each cause, by the implicit function
theorem at the minimum of sum_k ||G_k||^2 (D is the one input direction), against R_j; checked
against jacframe.centre_on by central differences on a subset.
"""

import torch
from torch.func import grad, jacfwd

from jacframe import frame as jframe

from .. import settings
from ..frames import jacframe_steps
from . import model as M
from . import sites as SI
from .summ import MAP_N, head_kappa

F64 = torch.float64
LEVELS = jframe.levels_over(0.0, (-3.0, 3.0), 8)
STEPS = dict(CENTRE_STEPS=40, ZERO_STEPS=40)  # jacframe's Gauss-Newton steps, extended
N_CHECKED = 6  # the first sites, where the centre's response is also checked by central differences
CHECK_STEP = 0.05  # the causes' step in that check


def weight_kw(kind, i, j, mu):
    """The network's keyword arguments for the weight `kind` at value mu: 'q', 'all' or 'h<l><h>'."""
    if kind == "q":
        return dict(bias_q=(i, j, mu))
    if kind == "all":
        return dict(bias_all=(j, mu))
    l, h = int(kind[1]), int(kind[2])
    return dict(bias={(l, h, i, j): mu})


def system(net, kind, ablate=None):
    """F(x, z) with x (1,) token j's value and z = dict(mu, eps); the heads in `ablate` zeroed."""

    def F(x, z):
        """The prediction at i with token j's value x, the weight z['mu'] and the causes z['eps']."""
        eps = z.get("eps", net.zero_eps())
        return net.pred(x.reshape(1), eps, ablate=ablate, **weight_kw(kind, net.i, net.j, z["mu"])).reshape(1)

    return F


def measure_site(net, kind, check=False, ablate=None):
    """The frame of the prediction at i in token j's value, for one weight (kind): jacframe's kind,
    dimension, wander ω and, where there is a frame, the centre x_hat and its response to each cause ('dx';
    with check, also by central differences, 'dx_fd')."""
    F = system(net, kind, ablate)
    Sigma = torch.tensor([[net.site["kal_var_j"]]], dtype=F64)
    x0 = torch.tensor([net.site["x_j"]], dtype=F64)

    def state_at(m):
        """The weight at m."""
        return dict(mu=torch.as_tensor(float(m), dtype=F64))

    with jacframe_steps(**STEPS):
        with torch.no_grad():
            frame = jframe.frame(F, state_at, x0, 0.0, Sigma, levels=LEVELS)
    out = dict(kind=frame["kind"], d=int(frame["d"]), omega=float(frame["omega"]))
    if frame["d"] == 0:
        return out
    out.update(x_hat=float(frame["x_hat"][0]), reach=float(frame["reach"]),
               lev_centre=float(frame.get("lev_centre", float("nan"))),
               hold=float(frame.get("hold", float("nan"))),
               settle=float(frame["settle"]))
    if frame["kind"] != "frame" or net.n_c == 0:
        return out
    out["Lxx"], out["dx"] = _centre_response(F, frame["x_hat"].clone(), net.zero_eps())
    if check:
        out["dx_fd"] = _centre_response_by_differences(net, F, frame, x0, Sigma)
    return out


def _centre_response(F, x_hat, eps0):
    """The centre's response to each cause, d x_hat / d eps, by the implicit function theorem at the minimum
    of L(x, eps) = Σ_levels ‖(F(x, μ) − F(x, 0)) / μ‖²; and L's curvature there."""
    def gain_spread(x, eps):
        """L(x, eps): how much the weight still moves the response at input x."""
        f0 = F(x, dict(mu=torch.tensor(0.0, dtype=F64), eps=eps))
        total = 0.0
        for m in LEVELS:
            slope = (F(x, dict(mu=torch.tensor(m, dtype=F64), eps=eps)) - f0) / m
            total = total + (slope**2).sum()
        return total

    grad_x = grad(gain_spread, argnums=0)
    Lxx, Lxe = jacfwd(grad_x, argnums=(0, 1))(x_hat, eps0)
    dx = -Lxe[0] / Lxx[0, 0]
    return float(Lxx[0, 0]), [float(v) for v in dx]


def _centre_response_by_differences(net, F, frame, x0, Sigma):
    """The check: the centre's response to each of the first four causes by central differences with
    jacframe's centre_on, from the centre, on its directions B."""
    B = frame["B"]
    differences = []
    for c in range(min(net.n_c, 4)):
        centres = []
        for sign in (1, -1):
            e = net.zero_eps().clone()
            e[c] = sign * CHECK_STEP

            def moved(m, e=e):
                """The weight at m, with cause c moved."""
                return dict(mu=torch.as_tensor(float(m), dtype=F64), eps=e)

            with jacframe_steps(**STEPS):
                with torch.no_grad():
                    centre = jframe.centre_on(F, moved, x0, 0.0, B, start=frame["x_hat"], Sigma=Sigma,
                                              levels=LEVELS)
                    centres.append(float(centre[0]))
        differences.append((centres[0] - centres[1]) / 0.1)
    return differences


def tracking_heads(variant, seed, source=0):
    """The heads whose centre tracks source S in the map (κ of the token-unit centre ≥ 0.5)."""
    rows = settings.load("exp4/map", variant, seed, "final", MAP_N)["rows"]
    kappas = head_kappa(rows, source, "x")[0]
    heads = [(l, h) for l in range(len(rows[0]["heads"]) // M.NH) for h in range(M.NH)]
    return [heads[i] for i in range(len(heads)) if kappas[i] >= 0.5]


def measure(variant, seed, which, n_seq, mode):
    """The network's frames at every site of n_seq evaluation sequences. mode: 'full' (the weights 'q' and
    'all'), 'qonly', 'heads' ('q', 'all' and each head's own logit, at the tracked sources' sites) or
    'ablate' ('q' with the heads whose centre tracks the walk zeroed throughout)."""
    with settings.default_dtype(F64):
        params, cfg = SI.load(variant, seed, which)
        data = SI.eval_set(cfg["task"], n_seq)
        sites = SI.make_sites(data, cfg["task"])
        ablate = None
        kinds = ["q", "all"]
        if mode == "ablate":
            ablate = {head: None for head in tracking_heads(variant, seed)}
            kinds = ["q"]
        if mode == "qonly":
            kinds = ["q"]
        if mode == "heads":
            kinds += [f"h{l}{h}" for l in range(cfg["L"]) for h in range(M.NH)]
        rows = []
        for k, site in enumerate(sites):
            net = SI.Net(params, cfg, data, site)
            row = dict(b=site["b"], S=site["S"], oq=site["oq"], oj=site["oj"])
            for kind in kinds:
                if kind.startswith("h") and site["S"] == 2:
                    continue  # per-head frames at the output: the tracked sources only
                row[kind] = measure_site(net, kind, check=(k < N_CHECKED and kind in ("q", "all")),
                                         ablate=ablate)
            rows.append(row)
    out = dict(variant=variant, seed=seed, which=which, rows=rows)
    if ablate is not None:
        out["ablated"] = [list(head) for head in ablate]
    return out
