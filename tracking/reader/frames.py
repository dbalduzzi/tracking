"""Experiment 5 (a reader built for the purpose): the reader's centre, with attention as the weight (the
numerical measurement of Appendix A.4). `measure` returns one chunk of items (cached as exp5/frames).

The reader (model.py) is carried over to torch in float64, with one change: a scalar bias μ added to the
attention logits towards the target record's position, in every head and layer, for every query
position. μ = 0 is the reader as trained; μ = −inf removes the target record from every query.

The system measured, per item:
  input x     the target record's value v_t as written in the document (it enters as v_t e + b);
  weight μ    the attention bias towards the target, a log factor on the target's attention odds;
  responses   the answer's mean (primary); its log variance, the stated confidence (secondary).
Measured by jacframe.frame with eight levels of μ over [−3, 3] about the reader's own state (μ0 = 0,
'base'), and over [−9, −3] about μ0 = −6 ('sh6': the target's attention odds cut by e⁶, where the copying
head is no longer saturated); Σ_x = 1, the variance of the document's values in standard units.

The documents are model.measure_items' (the same keys), so that each item lines up with the per-item
controls of items.py (mu_rec, the answer with the named record blanked; mu_ent, with the key absent).
"""

import math

import numpy as np
import torch

from .. import settings
from . import model as reader

F64 = torch.float64
SIGMA_X = torch.ones(1, 1, dtype=F64)  # the variance of the document's values, standard units
MASK = -1e9  # a bias that removes the target from every query
CONFIGS = {"base": (0.0, -3.0, 3.0, 8), "sh6": (-6.0, -9.0, -3.0, 8)}
"""The ranges of the weight: (present weight μ0, lo, hi, number of levels)."""
LEVEL_LO, LEVEL_HI = -3.0, 3.0  # the bias's ends at which the answer is recorded (ans_lo, ans_hi)


def as_torch(params):
    """The reader's parameters (nested lists and dicts of arrays) as float64 tensors."""
    if isinstance(params, list):
        return [as_torch(a) for a in params]
    if isinstance(params, dict):
        return {k: as_torch(a) for k, a in params.items()}
    return torch.as_tensor(np.asarray(params), dtype=F64)


def _ln(x, g):
    """Layer normalisation with gain g."""
    var = x.var(-1, unbiased=False, keepdim=True)
    return g * (x - x.mean(-1, keepdim=True)) / torch.sqrt(var + 1e-5)


class Reader:
    """model.forward in torch with an attention bias towards one position."""

    def __init__(self, params):
        self.params = as_torch(params)
        self.NH, self.D, self.RMAX = reader.NH, reader.D, reader.RMAX

    def forward(self, e, a, u, v, qe, qa, t, mu, attention=False):
        """The answer's (mean, log variance) for one document and question, with a bias mu on every logit
        towards the target record t; with attention, also every layer's attention."""
        params, D, NH = self.params, self.D, self.NH
        R = e.shape[0]
        records = (params["E"][e] + params["A"][a] + params["U"][u] + v[:, None] * params["wv"] + params["bv"]
                   + params["pos"][:R])
        question = (params["QE"][qe] + params["QA"][qa] + params["qtok"] + params["pos"][self.RMAX])[None]
        h = torch.cat([records, question], 0)
        T = h.shape[0]
        bias = torch.zeros(T, dtype=F64)
        bias = bias + mu * torch.nn.functional.one_hot(torch.tensor(t), T).to(F64)

        def heads(z):
            """(T, D) as (NH, T, D / NH)."""
            return z.reshape(T, NH, D // NH).permute(1, 0, 2)

        atts = []
        for layer in params["layers"]:
            x = _ln(h, layer["g1"]) @ layer["Wqkv"]
            qq, kk, vv = torch.split(x, D, -1)
            logits = torch.einsum("htd,hsd->hts", heads(qq), heads(kk)) / math.sqrt(D // NH)
            att = torch.softmax(logits + bias, -1)
            if attention:
                atts.append(att)
            o = torch.einsum("hts,hsd->htd", att, heads(vv)).permute(1, 0, 2).reshape(T, D)
            h = h + o @ layer["Wo"]
            hid = _ln(h, layer["g2"]) @ layer["W1"] + layer["b1"]
            h = h + torch.nn.functional.gelu(hid, approximate="tanh") @ layer["W2"]
        o = h[-1] @ params["out"] + params["outb"]
        if attention:
            return o, atts
        return o  # (mean, log variance)

    def system(self, it, which="mean"):
        """F(x, z) for one item: x the target's value (shape (1,)), z = dict(mu=bias)."""
        e, a, u, qe, qa, t = it["e"], it["a"], it["u"], it["qe"], it["qa"], it["t"]
        v0 = it["v"]
        onehot = torch.nn.functional.one_hot(torch.tensor(t), v0.shape[0]).to(F64)
        sel = {"mean": slice(0, 1), "logvar": slice(1, 2), "both": slice(0, 2)}[which]

        def F(x, z):
            """The response with the target's value x and the bias z['mu']."""
            v = v0 * (1 - onehot) + x[0] * onehot
            return self.forward(e, a, u, v, qe, qa, t, z["mu"])[sel]

        return F


def reader_params(seed, untrained=False):
    """The trained reader of a seed (numpy); untrained: its initialisation at the seed's key."""
    import jax

    params = reader.init_params(jax.random.PRNGKey(seed)) if untrained else reader.trained_params(seed)
    return jax.tree_util.tree_map(np.asarray, params)


def documents(seed, kind, n=600):
    """model.measure_items' documents of one kind (the same keys), as numpy, with the facts of the seed."""
    import jax

    kind_index = reader.ITEM_KINDS.index(kind)
    seed_facts = reader.facts(seed)
    docs = reader.make_docs(seed_facts, jax.random.fold_in(jax.random.PRNGKey(seed), 777 + kind_index), n,
                            reader.R_TRAIN, kind)
    return {k: np.asarray(v) for k, v in docs.items()}, {k: np.asarray(v) for k, v in seed_facts.items()}


def controls(seed):
    """The per-item controls of items.py (mu, mu_rec, mu_ent), by kind, in item order."""
    out = {}
    for it in settings.load("exp5/items", seed)["items"]:
        out.setdefault(it["kind"], []).append(it)
    return out


def item_tensors(docs, i):
    """Item i of the documents as the tensors Reader.forward takes."""
    return dict(
        e=torch.as_tensor(docs["e"][i], dtype=torch.long),
        a=torch.as_tensor(docs["a"][i], dtype=torch.long),
        u=torch.as_tensor(docs["u"][i], dtype=torch.long),
        v=torch.as_tensor(docs["v"][i], dtype=F64),
        qe=torch.as_tensor(docs["qe"][i], dtype=torch.long),
        qa=torch.as_tensor(docs["qa"][i], dtype=torch.long),
        t=int(docs["t"][i]),
    )


def frame_at(F, x, configs):
    """jacframe.frame for each range of the weight, about its present weight mu0; and the leverage
    there, |A|/|J| at the arriving input."""
    from jacframe import frame as jframe

    def state_at(m):
        """The weight at m."""
        return dict(mu=torch.as_tensor(float(m), dtype=F64))

    out = {}
    for name in configs:
        mu0, lo, hi, n = CONFIGS[name]
        levels = jframe.levels_over(mu0, (lo, hi), n)
        with torch.no_grad():
            frame = jframe.frame(F, state_at, x, mu0, SIGMA_X, levels=levels)
            g, A, J = jframe.weight_response(F, state_at, x, mu0)
        out[name] = dict(
            mu0=mu0,
            g=float(torch.linalg.norm(g)),
            A=float(torch.linalg.norm(A)),
            J=float(torch.linalg.norm(J)),
            lev=float(torch.linalg.norm(A) / torch.linalg.norm(J).clamp_min(1e-12)),
            kind=frame["kind"],
            d=int(frame["d"]),
            omega=float(frame["omega"]),
            x_hat=float(frame["x_hat"][0]),
            settle=float(frame["settle"]),
            reach=float(frame["reach"]),
            left=float(frame["left"]),
        )
    return out


def measure_item(model, it, extra, configs, responses=("mean", "logvar")):
    """One item: the frames for each response and range, and the quantities to place the centre (the
    answer, its gain w on the target's value, the answer with the target masked and at the bias's ends)."""
    F = model.system(it, "both")
    x = it["v"][it["t"]].reshape(1).clone()
    zero = dict(mu=torch.zeros((), dtype=F64))
    with torch.no_grad():
        y0 = F(x, zero)
        masked = F(x, dict(mu=torch.tensor(MASK, dtype=F64)))
        lo_end = F(x, dict(mu=torch.tensor(LEVEL_LO, dtype=F64)))
        hi_end = F(x, dict(mu=torch.tensor(LEVEL_HI, dtype=F64)))
    from torch.func import jacfwd

    def at_own_state(value):
        """The responses at the reader's own state, with the target's value."""
        return F(value, zero)

    J = jacfwd(at_own_state)(x)  # (2, 1): d(mean, logvar)/dv_t; J[0, 0] is the gain on the document, 'w'
    row = dict(
        x=float(x[0]),
        ans=float(y0[0]),
        logvar=float(y0[1]),
        w=float(J[0, 0]),
        w_logvar=float(J[1, 0]),
        masked=float(masked[0]),
        masked_logvar=float(masked[1]),
        ans_lo=float(lo_end[0]),
        ans_hi=float(hi_end[0]),
        **extra,
    )
    for which in responses:
        Fw = model.system(it, which)
        # the secondary responses are measured at the reader's own state only
        selected = configs if which == "mean" else [c for c in configs if CONFIGS[c][0] == 0.0][:1]
        frames = frame_at(Fw, x, selected)
        row[which] = frames
        if which == "mean":
            # the answer at the centre, and the linear decomposition about it
            for name, frame in frames.items():
                at_mu0 = dict(mu=torch.tensor(frame["mu0"], dtype=F64))
                with torch.no_grad():
                    frame["ans_mu0"] = float(F(x, at_mu0)[0])
                frame["w_mu0"] = float(jacfwd(lambda r: F(r, at_mu0))(x)[0, 0])
                if np.isfinite(frame["x_hat"]):
                    x_hat = torch.tensor([frame["x_hat"]], dtype=F64)
                    with torch.no_grad():
                        frame["ans_at_xhat"] = float(F(x_hat, at_mu0)[0])
                    frame["w_at_xhat"] = float(jacfwd(lambda r: F(r, at_mu0))(x_hat)[0, 0])
    return row


def measure(seed, kind, start, n, which):
    """Items start..start+n of one kind and seed, measured: the trained reader ('trained': both ranges of
    the weight for the mean, the reader's own state for the log variance) or its initialisation
    ('untrained': both ranges, the mean only)."""
    untrained = which == "untrained"
    responses = ("mean",) if untrained else ("mean", "logvar")
    with settings.default_dtype(F64):
        model = Reader(reader_params(seed, untrained))
        docs, seed_facts = documents(seed, kind)
        item_controls = controls(seed)[kind]
        rows = []
        for i in range(start, start + n):
            it = item_tensors(docs, i)
            t, qe, qa = int(docs["t"][i]), int(docs["qe"][i]), int(docs["qa"][i])
            n_records = docs["e"].shape[1]
            neighbour = t + 1 if t + 1 < n_records else t - 1
            others = np.delete(docs["v"][i], t)
            extra = dict(i=i, kind=kind, seed=seed, truth=float(docs["truth"][i]),
                         famous=bool(seed_facts["FAMOUS"][qe, qa]), fval=float(seed_facts["FVAL"][qe, qa]),
                         v_nb=float(docs["v"][i][neighbour]), rest_mean=float(others.mean()),
                         mu_cached=item_controls[i]["mu"], mu_rec=item_controls[i]["mu_rec"],
                         mu_ent=item_controls[i]["mu_ent"], wrong=item_controls[i]["wrong"])
            rows.append(measure_item(model, it, extra, list(CONFIGS), responses))
    return rows
