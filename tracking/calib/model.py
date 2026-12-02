"""Experiment 2 (attention as the optimal gain) and Experiment 3 (the fast frame): the transformer. Causal,
layer normalisation before each block, a GELU MLP, a final layer norm and a linear readout at the last
position, written out so that the measurements can intervene.

Interventions (all optional, out of place, so that torch.func can differentiate through them):
  bias      {(layer, head, query, key): mu}: mu (a scalar, or one value per sequence) added to that one
            attention logit (a head's weight);
  bias_all  (key, mu): mu added to every logit towards `key`, in every head, layer and query (the
            network-level weight on token `key`);
  add_o     {(layer, head): delta (B, dh)}: delta added to that head's output at the readout position
            before W_O (its gradient there is the head's readout direction r_h);
  capture   a list; per layer a dict is appended: h (residual in), u (layer-normed input), q, k, v
            (B, heads, T, dh), att (B, heads, T, T), o (B, heads, T, dh), the head outputs before W_O;
  vpatch    {(layer, head, key): (B, dh)}: that head's value at `key` replaced (set to the held value
            for the mixing lemma's check).
The checkpoints store the constructor's arguments as `cfg` (n_in, T, d, L, H, dh, mlp) and the parameters'
state dict, whose names must not change.
"""

import math

import torch
from torch import nn


class Transformer(nn.Module):
    """L layers of H heads of width dh, model width d, on n_in input features per token, T positions."""

    def __init__(self, n_in=3, T=13, d=32, L=1, H=2, dh=16, mlp=64):
        super().__init__()
        self.cfg = dict(n_in=n_in, T=T, d=d, L=L, H=H, dh=dh, mlp=mlp)
        self.T, self.width, self.n_layers, self.n_heads, self.dh = T, d, L, H, dh
        self.embed = nn.Linear(n_in, d)
        self.pos = nn.Parameter(0.02 * torch.randn(T, d))
        self.layers = nn.ModuleList()
        for _ in range(L):
            block = nn.ModuleDict(
                dict(
                    ln1=nn.LayerNorm(d),
                    Wq=nn.Linear(d, H * dh),
                    Wk=nn.Linear(d, H * dh),
                    Wv=nn.Linear(d, H * dh),
                    Wo=nn.Linear(H * dh, d),
                    ln2=nn.LayerNorm(d),
                    fc1=nn.Linear(d, mlp),
                    fc2=nn.Linear(mlp, d),
                )
            )
            self.layers.append(block)
        self.lnf = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def embed_tokens(self, feats):
        """The input embeddings (B, T, d) of token features (B, T, n_in), positions added."""
        return self.embed(feats) + self.pos[: feats.shape[1]]

    def blocks(self, h, bias=None, bias_all=None, add_o=None, capture=None, upto=None, vpatch=None):
        """The residual stream after the blocks (the first `upto` only, if given), with the interventions of
        the module docstring."""
        B, T, _ = h.shape
        n_heads, dh = self.n_heads, self.dh
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        eye = torch.eye(T, dtype=h.dtype)
        layers = self.layers if upto is None else self.layers[:upto]
        for l, block in enumerate(layers):
            u = block["ln1"](h)

            def heads(t):
                """(B, T, heads·dh) as (B, heads, T, dh)."""
                return t.reshape(B, T, n_heads, dh).transpose(1, 2)

            q, k, v = heads(block["Wq"](u)), heads(block["Wk"](u)), heads(block["Wv"](u))
            if vpatch is not None:
                for (patch_layer, patch_head, patch_key), value in vpatch.items():
                    if patch_layer == l:
                        v = v.clone()
                        v[:, patch_head, patch_key] = value
            logits = q @ k.transpose(-1, -2) / math.sqrt(dh)
            if bias is not None:
                for (bias_layer, bias_head, query, key), mu in bias.items():
                    if bias_layer == l:
                        where = torch.zeros(n_heads, T, T, dtype=h.dtype)
                        where[bias_head, query, key] = 1.0
                        mu = torch.as_tensor(mu, dtype=h.dtype)
                        logits = logits + mu.reshape(-1, 1, 1, 1) * where
            if bias_all is not None:
                key, mu = bias_all
                mu = torch.as_tensor(mu, dtype=h.dtype)
                logits = logits + mu.reshape(-1, 1, 1, 1) * eye[key][None, None, None, :]
            logits = logits.masked_fill(~mask, float("-inf"))
            att = torch.softmax(logits, -1)
            o = att @ v
            if add_o is not None:
                for (add_layer, add_head), delta in add_o.items():
                    if add_layer == l:
                        at_readout = torch.zeros(1, n_heads, T, 1, dtype=h.dtype)
                        at_readout[0, add_head, T - 1, 0] = 1.0
                        o = o + at_readout * delta[:, None, None, :]
            if capture is not None:
                capture.append(dict(h=h, u=u, q=q, k=k, v=v, att=att, o=o))
            h = h + block["Wo"](o.transpose(1, 2).reshape(B, T, n_heads * dh))
            h = h + block["fc2"](torch.nn.functional.gelu(block["fc1"](block["ln2"](h))))
        return h

    def readout(self, h):
        """The network's estimate (B,), read out at the last position."""
        return self.out(self.lnf(h[:, -1]))[:, 0]

    def forward(self, feats, **kw):
        """The estimate (B,) for token features (B, T, n_in), with the interventions kw."""
        return self.readout(self.blocks(self.embed_tokens(feats), **kw))

    def head_parameters(self, l, h):
        """(Wq, bq, Wk, bk, Wv, bv) of head h in layer l, each (dh, d) / (dh,)."""
        block = self.layers[l]
        rows = slice(h * self.dh, (h + 1) * self.dh)
        return (
            block["Wq"].weight[rows],
            block["Wq"].bias[rows],
            block["Wk"].weight[rows],
            block["Wk"].bias[rows],
            block["Wv"].weight[rows],
            block["Wv"].bias[rows],
        )
