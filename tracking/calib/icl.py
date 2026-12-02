"""Experiment 3 (Appendix A.4, Figure 9): the fast frame, fitting in context.

Sequences: N = 12 context pairs (x_i, y_i), x_i ~ N(0, I_3), y_i = w . x_i + 0.5 eps_i with the map w ~
N(0, I_3) drawn afresh for each sequence, then a query x_q; the network is trained to output w . x_q at
the query. Token features [y_i, 0, x_i] for an example and [0, 1, x_q] for the query.

The optimum is ridge regression on the examples (λ = 0.5²): A = XᵀX + 0.25 I, ŵ = A⁻¹Xᵀy. Its gain on
example j's answer y_j is G_j = x_qᵀ A⁻¹ x_j, of either sign. If example j's noise level were the frame's
weight, only that gain would move: ŵ = ŵ_{−j} + k_j (y_j − x_j·ŵ_{−j}), so the optimal predictor's intrinsic
prediction for y_j is the least-squares prediction from the other examples, loo_j = x_j·ŵ_{−j}. Also
reported: qloo_j = x_q·ŵ_{−j}, the query's prediction from the others, and the plain average of the
other answers.

Measured as in Experiment 2 (measure.py): the query's attention against |G_j|, G_j and other features;
the network's gain d ŷ / d y_j against G_j; each head's centre for y_j (centre_val, centre_out) against
loo_j and qloo_j; Definition 3's κ with the map w as the cause (y moves by X e_k along w's coordinate k);
and the network's frame (a bias on every logit towards j, jacframe) on a subset. Over training
(`curve`): the same at every checkpoint, the centres for the first layer's heads only, and the mixing
lemma for every head. Cached as exp3/train, exp3/measure and exp3/curve.
"""

import contextlib
import math
import time

import torch

from .. import frames, settings
from . import measure as M
from .model import Transformer

DX, N, SIG = 3, 12, 0.5
ARCHS = {"1L2H": dict(L=1, H=2, d=32, mlp=64), "2L2H": dict(L=2, H=2, d=32, mlp=64)}
STEPS, BATCH, LR, WARM = settings.by_mode(20000, 1000), 256, 2e-3, settings.by_mode(500, 100)
CKPTS = settings.by_mode((0, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000,
                          20000),
                         (0, 100, 200, 400, 700, 1000))
NF, FT = settings.by_mode(10, 2), (1, 5, 9, 11)  # the frames' sequences and examples
SATURATED_LEVERAGE = 0.01  # a gain a_j counts as saturated where a_j (1 − a_j) is below this
NCAL, NCEN = settings.by_mode(4000, 400), settings.by_mode(400, 40)


def draw(B, gen, dtype=torch.float64):
    """B sequences: the examples X (B, N, DX), the query xq, the map w, the answers y, the target w . xq and
    the token features (B, N+1, 2+DX)."""
    X = torch.randn(B, N, DX, generator=gen, dtype=dtype)
    xq = torch.randn(B, DX, generator=gen, dtype=dtype)
    w = torch.randn(B, DX, generator=gen, dtype=dtype)
    y = (X * w[:, None]).sum(-1) + SIG * torch.randn(B, N, generator=gen, dtype=dtype)
    ex = torch.cat([y[..., None], torch.zeros(B, N, 1, dtype=dtype), X], -1)
    q = torch.cat([torch.zeros(B, 1, dtype=dtype), torch.ones(B, 1, dtype=dtype), xq], -1)[:, None]
    return dict(X=X, xq=xq, w=w, y=y, target=(xq * w).sum(-1), feats=torch.cat([ex, q], 1))


def optimal(X, xq, y):
    """The ridge regression's references (module docstring): its prediction, loo, qloo, the gains G, the
    leverages h, its error variance, Var(y_j | others) and the leave-one-out residuals."""
    A = X.transpose(1, 2) @ X + SIG**2 * torch.eye(DX)
    Ai = torch.linalg.inv(A)
    wh = (Ai @ (X.transpose(1, 2) @ y[..., None]))[..., 0]
    yh = (X * wh[:, None]).sum(-1)
    h = torch.einsum("bnd,bde,bne->bn", X, Ai, X)
    loo = y - (y - yh) / (1 - h)
    G = torch.einsum("bd,bde,bne->bn", xq, Ai, X)
    pred = (xq * wh).sum(-1)
    # query prediction without j: pred - G_j (y_j - loo_j)... exact by Sherman-Morrison:
    qloo = pred[:, None] - G * (y - yh) / (1 - h)
    mse = SIG**2 * torch.einsum("bd,bde,be->b", xq, Ai, xq)
    var_loo = SIG**2 + SIG**2 * h / (1 - h)  # Var(y_j | others) = SIG^2 + x_j^T P_-j x_j
    return dict(pred=pred, loo=loo, qloo=qloo, G=G, h=h, mse=mse, var_loo=var_loo, resid=(y - loo))


def path(arch, seed, step):
    """Where checkpoint `step` of a network is saved."""
    return settings.path("exp3", "models", f"icl_{arch}_s{seed}_{step}.pt")


def load(arch, seed, step):
    """A checkpoint (step 0: the untrained network), in float64, without gradients."""
    saved = torch.load(path(arch, seed, step), weights_only=False)
    net = Transformer(**saved["cfg"])
    net.load_state_dict(saved["state"])
    net = net.double().eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


def train(arch, seed):
    """Train one network: AdamW at 2e-3 (500 warm-up steps, then a cosine to 5% of it) for 20,000 steps of
    256 fresh sequences, gradients clipped at 1, keeping the checkpoints CKPTS; returns the test error
    against the optimum's at each checkpoint."""
    torch.manual_seed(5000 + 10 * seed + list(ARCHS).index(arch))
    net = Transformer(n_in=2 + DX, T=N + 1, dh=16, **ARCHS[arch])

    def save(step):
        """Save the network's parameters at a checkpoint."""
        torch.save(dict(cfg=net.cfg, state={k: v.clone() for k, v in net.state_dict().items()}, step=step),
                   path(arch, seed, step))

    test = draw(4096, torch.Generator().manual_seed(999))
    opt_mse = float(optimal(test["X"], test["xq"], test["y"])["mse"].mean())
    test32 = {k: v.float() for k, v in test.items()}
    log, t0 = [], time.time()

    def checkpoint(step):
        """Save the network and log its test error."""
        save(step)
        with torch.no_grad():
            mse = float(((net(test32["feats"]) - test32["target"]) ** 2).mean())
        log.append(dict(step=step, test=mse, ratio=mse / opt_mse))

    checkpoint(0)
    generator = torch.Generator().manual_seed(6000 + seed)
    adam = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    for step in range(STEPS):
        x = (step - WARM) / (STEPS - WARM)
        lr = LR * (step + 1) / WARM if step < WARM else LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * x)))
        for group in adam.param_groups:
            group["lr"] = lr
        batch = draw(BATCH, generator, torch.float32)
        loss = ((net(batch["feats"]) - batch["target"]) ** 2).mean()
        adam.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        adam.step()
        if step + 1 in CKPTS:
            checkpoint(step + 1)
    return dict(log=log, opt_mse=opt_mse, seconds=time.time() - t0)


def measure_net(net, batch, opt):
    """The error against the optimum's and the zero predictor's, the network's gain against the regression's
    gains G, and per head the correlation of its attention with |G|, G, the leverages, the residuals and the
    similarity x_q·x_j, its saturation and its entropy."""
    n = N
    res = {}
    est, cap = M.run_captured(net, batch["feats"])
    res["mse"] = float(((est - batch["target"]) ** 2).mean())
    res["opt_mse"] = float(opt["mse"].mean())
    res["opt_mse_emp"] = float(((opt["pred"] - batch["target"]) ** 2).mean())
    res["mse_ratio"] = res["mse"] / res["opt_mse_emp"]  # against the optimum's error on the same sequences
    res["zero_mse"] = float((batch["target"] ** 2).mean())
    gain = M.network_gain(net, batch["feats"])
    G = opt["G"]
    res["gain"] = dict(corr=M.median(M.row_correlation(gain, G)),
                       rel_err=M.median((gain - G).norm(dim=1) / G.norm(dim=1)))
    similarity = (batch["X"] * batch["xq"][:, None]).sum(-1)
    heads = []
    for l in range(net.n_layers):
        for h in range(net.n_heads):
            att = cap[l]["att"][:, h, -1, :n]
            att_normed = att / att.sum(1, keepdim=True)
            heads.append(
                dict(
                    layer=l,
                    head=h,
                    corr_absG=M.median(M.row_correlation(att_normed, G.abs())),
                    corr_G=M.median(M.row_correlation(att_normed, G)),
                    corr_lev=M.median(M.row_correlation(att_normed, opt["h"])),
                    corr_resid=M.median(M.row_correlation(att_normed, opt["resid"].abs())),
                    corr_sim=M.median(M.row_correlation(att_normed, similarity)),
                    corr_abssim=M.median(M.row_correlation(att_normed, similarity.abs())),
                    self=float(cap[l]["att"][:, h, -1, n].mean()),
                    sat=float((att * (1 - att) < SATURATED_LEVERAGE).double().mean()),
                    entropy=float(-(att_normed * att_normed.clamp_min(1e-300).log()).sum(1).mean()
                                  / math.log(n)),
                )
            )
    res["heads"] = heads
    return res


def knowing(net, batch, opt):
    """Every head's centres (measure.centres) against loo, qloo and the others' average, and their κ with
    the map w as the cause; and the references' κ."""
    feats = batch["feats"]
    base = M.centres(net, feats)
    directions = torch.eye(DX)
    responses = {k: {"val": [], "out": []} for k in base}
    for e in directions:
        dy = (batch["X"] * e).sum(-1)
        y0 = {k: dict(val=v["val"], out=v["out"]) for k, v in base.items()}
        plus, minus = feats.clone(), feats.clone()
        plus[:, :-1, 0] += M.DELTA * dy
        minus[:, :-1, 0] -= M.DELTA * dy
        centres_plus, centres_minus = M.centres(net, plus, y0), M.centres(net, minus, y0)
        for k in base:
            for mapping in ("val", "out"):
                responses[k][mapping].append((centres_plus[k][mapping] - centres_minus[k][mapping])
                                             / (2 * M.DELTA))
    R = batch["X"].permute(2, 0, 1)  # (DX, B, n): dy_j / dw_k
    spread = opt["var_loo"].sqrt()
    others = (batch["y"].sum(1, keepdim=True) - batch["y"]) / (N - 1)
    rows = {}
    for k, c in base.items():
        row = {}
        for mapping in ("val", "out"):
            found = c["found_" + mapping]
            y = c[mapping][found]
            spread_found = spread[found]
            row[mapping] = dict(
                found=float(found.double().mean()),
                r2_loo=M.r2(y, opt["loo"][found]),
                r2_qloo=M.r2(y, opt["qloo"][found]),
                r2_others=M.r2(y, others[found]),
                dist_loo_med=M.median((y - opt["loo"][found]).abs() / spread_found),
                dist_qloo_med=M.median((y - opt["qloo"][found]).abs() / spread_found),
                corr_loo=float(torch.corrcoef(torch.stack([y, opt["loo"][found]]))[0, 1]),
                corr_qloo=float(torch.corrcoef(torch.stack([y, opt["qloo"][found]]))[0, 1]),
            )
            E = torch.stack(responses[k][mapping])
            num = (((R - E) ** 2) * found.double()).sum()
            den = ((R**2) * found.double()).sum()
            row[mapping]["kappa"] = float(1 - num / den)
        rows[f"{k[0]}{k[1]}"] = row
    # references' kappa: loo, qloo and the others' average, as functions of y
    ref = {}
    for name in ("loo", "qloo", "others"):
        E = []
        for e in directions:
            dy = (batch["X"] * e).sum(-1)
            if name == "others":
                def reference(y):
                    """The average of the other examples' answers."""
                    return (y.sum(1, keepdim=True) - y) / (N - 1)
            else:
                def reference(y, name=name):
                    """The regression's reference `name`."""
                    return optimal(batch["X"], batch["xq"], y)[name]
            E.append((reference(batch["y"] + M.DELTA * dy) - reference(batch["y"] - M.DELTA * dy))
                     / (2 * M.DELTA))
        E = torch.stack(E)
        ref[name] = float(1 - ((R - E) ** 2).sum() / (R**2).sum())
    return dict(heads=rows, ref=ref)


def composition(net, batch, opt):
    """The network's frame for a bias on every logit towards example j's token (jacframe), at NF sequences
    and the examples FT: per site, and summarised (the share with a frame, the centre's distance from loo
    and qloo, ω, and correlations)."""
    T = N + 1
    rows = []
    for i in range(NF):
        feats0 = batch["feats"][i : i + 1]
        for j in FT:
            onehot = torch.zeros(1, T, feats0.shape[-1])
            onehot[0, j, 0] = 1.0

            def system(x, z, feats0=feats0, onehot=onehot, j=j):
                """The estimate with example j's answer x and a bias z['mu'] on every logit towards j."""
                return net(feats0 + onehot * (x[0] - feats0[0, j, 0]), bias_all=(j, z["mu"]))

            x0 = feats0[0, j, 0:1].clone()
            row = M.measure_frame(system, x0, opt["var_loo"][i, j].reshape(1, 1))
            row.update(loo=float(opt["loo"][i, j]), qloo=float(opt["qloo"][i, j]),
                       spread=float(opt["var_loo"][i, j].sqrt()), y=float(x0))
            rows.append(row)
    frames = [r for r in rows if r["kind"] == "frame"]
    out = dict(n=len(rows), frame=len(frames) / len(rows))
    if frames:
        out["dist_loo_med"] = M.median(torch.tensor([abs(r["x_hat"] - r["loo"]) / r["spread"]
                                                     for r in frames]))
        out["dist_qloo_med"] = M.median(torch.tensor([abs(r["x_hat"] - r["qloo"]) / r["spread"]
                                                      for r in frames]))
        out["omega_med"] = M.median(torch.tensor([r["omega"] for r in frames]))
        if len(frames) > 3:
            x_hats = torch.tensor([r["x_hat"] for r in frames])
            loos, qloos = torch.tensor([r["loo"] for r in frames]), torch.tensor([r["qloo"] for r in frames])
            out["corr_loo"] = float(torch.corrcoef(torch.stack([x_hats, loos]))[0, 1])
            out["corr_qloo"] = float(torch.corrcoef(torch.stack([x_hats, qloos]))[0, 1])
    return dict(summary=out, rows=rows)


def measure(arch, seed):
    """Experiment 3's measurements of the trained network (the last checkpoint) and the untrained one."""
    with settings.default_dtype(torch.float64):
        batch = draw(NCAL, torch.Generator().manual_seed(4242 + seed))
        opt = optimal(batch["X"], batch["xq"], batch["y"])
        batch_centres = {k: v[:NCEN] for k, v in batch.items()}
        opt_centres = {k: v[:NCEN] for k, v in opt.items()}
        out = dict(arch=arch, seed=seed)
        for kind, step in (("trained", CKPTS[-1]), ("untrained", 0)):
            net = load(arch, seed, step)
            out[kind] = dict(calibration=measure_net(net, batch, opt),
                             knowing=knowing(net, batch_centres, opt_centres),
                             composition=composition(net, batch_centres, opt_centres))
    return out


MUS = (-4.0, -2.0, 0.0, 2.0, 4.0)
JS = (1, 6, 11)


def lemma(net, feats):
    """The mixing lemma for every head, with a bias μ on the logit from the query to example j's token: the
    head's output against H + a(μ)(v_j − H), H taken at μ = 0; then v_j set to H, after which the output
    should not move. Saturated queries (a_j > 1 − 1e-4 at μ = 0) are left out and counted."""
    B, T, _ = feats.shape
    q = T - 1
    out = {}
    for l in range(net.n_layers):
        for h in range(net.n_heads):
            deviations, fixed_moves, moves, gains0, n_saturated, n_total = [], [], [], [], 0, 0
            for j in JS:
                def run(mu, vfix=None):
                    """The head's output, gain and value at the query under bias mu (the value set to
                    vfix)."""
                    cap = []
                    vpatch = None if vfix is None else {(l, h, j): vfix}
                    with torch.no_grad():
                        net(feats, bias={(l, h, q, j): mu}, capture=cap, vpatch=vpatch)
                    layer = cap[l]
                    return layer["o"][:, h, q], layer["att"][:, h, q, j], layer["v"][:, h, j]

                o0, a0, v0 = run(0.0)
                ok = a0 < 1 - 1e-4
                n_saturated += int((~ok).sum())
                n_total += B
                held = frames.held_value(o0, a0, v0)
                o_fixed0, _, _ = run(0.0, held)
                norm0, norm_fixed0 = o0.norm(dim=1).clamp_min(1e-12), o_fixed0.norm(dim=1).clamp_min(1e-12)
                for mu in MUS:
                    o, a, v = run(mu)
                    deviation = (o - (held + a[:, None] * (v - held))).norm(dim=1) / norm0
                    deviations.append(float(deviation[ok].max()) if ok.any() else float("nan"))
                    if mu != 0.0:
                        move = (o - o0).norm(dim=1) / norm0
                        moves.append(float(move[ok].median()) if ok.any() else float("nan"))
                    o_fixed, _, _ = run(mu, held)
                    fixed_move = (o_fixed - o_fixed0).norm(dim=1) / norm_fixed0
                    fixed_moves.append(float(fixed_move[ok].max()) if ok.any() else float("nan"))
                gains0.append(float(a0.median()))
            out[f"{l}{h}"] = dict(dev=max(deviations), zero=max(fixed_moves),
                                  move=float(torch.tensor(moves).nanmedian()),
                                  a_median=sum(gains0) / len(gains0),
                                  n_sat=n_saturated, n=n_total)
    return out


@contextlib.contextmanager
def first_layer_only(net):
    """Inside the block, the measurements (which loop over net.n_layers) see only the first layer's heads;
    the network itself still runs every layer."""
    n_layers = net.n_layers
    net.n_layers = 1
    try:
        yield net
    finally:
        net.n_layers = n_layers


def curve(arch, seed):
    """Over training: at every checkpoint the calibration measurements (2,000 sequences), the first layer's
    heads' centres and κ (200), and the mixing lemma for every head (100)."""
    with settings.default_dtype(torch.float64):
        batch = draw(settings.by_mode(2000, 200), torch.Generator().manual_seed(4242 + seed))
        opt = optimal(batch["X"], batch["xq"], batch["y"])
        n = settings.by_mode(200, 20)
        batch_centres, opt_centres = {k: v[:n] for k, v in batch.items()}, {k: v[:n] for k, v in opt.items()}
        res = dict(arch=arch, seed=seed, steps=list(CKPTS), per_step={})
        for step in CKPTS:
            net = load(arch, seed, step)
            calibration = measure_net(net, batch, opt)
            with first_layer_only(net):
                first_layer = knowing(net, batch_centres, opt_centres)
            res["per_step"][str(step)] = dict(calibration=calibration, knowing=first_layer,
                                              lemma=lemma(net, batch["feats"][:100]))
    return res
