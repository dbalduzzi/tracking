"""Experiment 4 (not every centre tracks) and Experiment 7 (when heads' frames compose): the transformer for
the interleaved streams, in torch, with the interventions the measurements need.

Architecture (cfg): L blocks (default 2) of NH = 4 heads, width D = 64, pre-LN with a gain and no
bias, a GELU MLP of width 2D, learned positions; no final LN; a linear
readout at each query token. Variants switch off the layer norms (ln=False: identity) or the MLPs
(mlp=False), or change L. The parameters are a dict (`init_params`), saved as such in the checkpoints.

Tokens: query 2m: Eq[s] + pos; value 2m+1: Ev[s] + x wx + pos.

Interventions (out of place, so torch.func can differentiate through them):
  bias      {(l, h, i, j): mu}: mu added to the one logit i -> j of head h in block l (a head's weight);
  bias_q    (i, j, mu): mu added to the logit i -> j in every head of every block (all heads, one
            query: the network-level weight on token j as the prediction at i weighs it);
  bias_all  (j, mu): mu added to every logit towards j (every head, block and query);
  ablate    {(l, h): None (zero) or a (T, dh) tensor (that head's mean output per position)};
  capture   a list: per block, u (the layer-normed input of attention), q, k, v (B, NH, T, dh),
            att (B, NH, T, T), o (the heads' outputs before Wo, B, NH, T, dh), h_in (residual).
"""

import math

import torch

from . import task as tk

D, NH = 64, 4
DH = D // NH
F64 = torch.float64


def default_cfg(**kw):
    """The base network's configuration, with the variant's changes kw."""
    cfg = dict(L=2, ln=True, mlp=True, task="base")
    cfg.update(kw)
    return cfg


def init_params(cfg, seed, dtype=torch.float32):
    """The network's initial parameters (a dict; 'layers' a list of per-block dicts), drawn in float64 from
    a generator seeded 1000 + seed, in a fixed order."""
    generator = torch.Generator().manual_seed(1000 + seed)

    def normal(*shape, scale):
        """A standard normal draw of the shape, times scale."""
        return (torch.randn(*shape, generator=generator, dtype=torch.float64) * scale).to(dtype)

    params = dict(
        Eq=normal(tk.NSRC, D, scale=1.0),
        Ev=normal(tk.NSRC, D, scale=1.0),
        wx=normal(D, scale=0.3),
        pos=normal(tk.T, D, scale=0.3),
        out=normal(D, scale=1 / math.sqrt(D)),
        outb=torch.zeros((), dtype=dtype),
        layers=[],
    )
    for _ in range(cfg["L"]):
        params["layers"].append(
            dict(
                Wqkv=normal(D, 3 * D, scale=1 / math.sqrt(D)),
                Wo=normal(D, D, scale=1 / math.sqrt(D) * (1.0 if cfg["ln"] else 0.5)),
                W1=normal(D, 2 * D, scale=1 / math.sqrt(D)),
                b1=torch.zeros(2 * D, dtype=dtype),
                W2=normal(2 * D, D, scale=1 / math.sqrt(2 * D) * (1.0 if cfg["ln"] else 0.5)),
                g1=torch.ones(D, dtype=dtype),
                g2=torch.ones(D, dtype=dtype),
            )
        )
    return params


def params_list(params):
    """The parameter tensors in a fixed order (for the optimiser)."""
    out = [params["Eq"], params["Ev"], params["wx"], params["pos"], params["out"], params["outb"]]
    for layer in params["layers"]:
        out += [layer[k] for k in ("Wqkv", "Wo", "W1", "b1", "W2", "g1", "g2")]
    return out


def to_dtype(params, dtype):
    """A detached copy of the parameters in dtype."""
    if isinstance(params, list):
        return [to_dtype(a, dtype) for a in params]
    if isinstance(params, dict):
        return {k: to_dtype(a, dtype) for k, a in params.items()}
    return params.detach().to(dtype)


def ln(x, g, on=True):
    """Layer normalisation with gain g and no bias (the gain alone when on=False)."""
    if not on:
        return g * x
    var = x.var(-1, unbiased=False, keepdim=True)
    return g * (x - x.mean(-1, keepdim=True)) / torch.sqrt(var + 1e-5)


def embed(params, src, x, n_tok=None):
    """src (B, NOBS) long, x (B, NOBS) -> tokens (B, T, D), truncated to n_tok positions."""
    Bn = src.shape[0]
    q = params["Eq"][src]  # (B, NOBS, D)
    v = params["Ev"][src] + x[..., None] * params["wx"]
    h = torch.stack([q, v], 2).reshape(Bn, tk.T, D) + params["pos"]
    if n_tok is not None:
        h = h[:, :n_tok]
    return h


def blocks(params, cfg, h, bias=None, bias_q=None, bias_all=None, ablate=None, capture=None, upto=None):
    """The residual stream after the blocks (the first `upto` only, if given), with the interventions of the
    module docstring."""
    Bn, T, _ = h.shape
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    neg = torch.tensor(-1e9, dtype=h.dtype)
    eye = torch.eye(T, dtype=h.dtype)
    layers = params["layers"] if upto is None else params["layers"][:upto]
    for l, layer in enumerate(layers):
        u = ln(h, layer["g1"], cfg["ln"])
        qkv = u @ layer["Wqkv"]
        qq, kk, vv = torch.split(qkv, D, -1)

        def heads(t):
            """(B, T, D) as (B, NH, T, DH)."""
            return t.reshape(Bn, T, NH, DH).permute(0, 2, 1, 3)

        qh, kh, vh = heads(qq), heads(kk), heads(vv)
        logits = torch.einsum("bhtd,bhsd->bhts", qh, kh) / math.sqrt(DH)
        if bias is not None:
            for (bias_layer, bias_head, bias_query, bias_key), mu in bias.items():
                if bias_layer == l:
                    where = torch.zeros(NH, T, T, dtype=h.dtype)
                    where[bias_head, bias_query, bias_key] = 1.0
                    logits = logits + mu * where
        if bias_q is not None:
            bias_query, bias_key, mu = bias_q
            where = torch.zeros(T, T, dtype=h.dtype)
            where[bias_query, bias_key] = 1.0
            logits = logits + mu * where
        if bias_all is not None:
            bias_key, mu = bias_all
            logits = logits + mu * eye[bias_key][None, None, None, :]
        logits = torch.where(mask, logits, neg)
        att = torch.softmax(logits, -1)
        o = torch.einsum("bhts,bhsd->bhtd", att, vh)
        if ablate is not None:
            for (ablate_layer, ablate_head), mean in ablate.items():
                if ablate_layer == l:
                    select = torch.zeros(NH, 1, 1, dtype=h.dtype)
                    select[ablate_head] = 1.0
                    replacement = torch.zeros_like(o) if mean is None else mean[:T][None, None].expand_as(o)
                    o = o * (1 - select) + replacement * select
        if capture is not None:
            capture.append(dict(h_in=h, u=u, q=qh, k=kh, v=vh, att=att, o=o))
        h = h + o.permute(0, 2, 1, 3).reshape(Bn, T, D) @ layer["Wo"]
        if cfg["mlp"]:
            hid = ln(h, layer["g2"], cfg["ln"]) @ layer["W1"] + layer["b1"]
            h = h + torch.nn.functional.gelu(hid, approximate="tanh") @ layer["W2"]
    return h


def readout(params, h):
    """The prediction read out from residual states h (..., D)."""
    return h @ params["out"] + params["outb"]


def predict(params, cfg, src, x, **kw):
    """Predictions at every query token: (B, NOBS)."""
    h = blocks(params, cfg, embed(params, src, x), **kw)
    return readout(params, h[:, 0::2])


def head_matrices(params, l, hd):
    """Head hd of block l: (Wq, Wk, Wv), each (D, DH), and Wo's rows (DH, D)."""
    Wqkv = params["layers"][l]["Wqkv"]
    rows = slice(hd * DH, (hd + 1) * DH)
    return (Wqkv[:, rows], Wqkv[:, D + hd * DH : D + (hd + 1) * DH],
            Wqkv[:, 2 * D + hd * DH : 2 * D + (hd + 1) * DH],
            params["layers"][l]["Wo"][rows, :])
