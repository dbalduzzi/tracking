"""The small transformer of Experiment 1 (induction heads) and Experiment 8 (explaining a chain of
statements), with hooks to record each head and to intervene.

Causal, layer normalisation before each block, learned positions, untied unembedding; attention-only or
with multilayer perceptrons (4×, GELU). Width 64, four heads of width 16.

Transformer.forward(x, rec=None, bias=None, vpatch=None, opatch=None) returns the logits (B, T, vocab):
  rec     a dict filled per layer l with a (B, heads, T, T) attention, v (B, heads, T, dh) values and
          o (B, heads, T, dh) head outputs (before the output map);
  bias    {(l, h): (B, T, T) tensor} added to head h's logits in layer l before the softmax (the frame's
          weight μ);
  vpatch  {l: fn(v) -> v} applied to layer l's values before mixing (an ablation, or a value set to the
          head's held value to check the mixing lemma's zero);
  opatch  {l: fn(o) -> o} applied to layer l's head outputs before the output map (patching).
The parameters' names are those of the saved checkpoints (state dicts) and must not change.
"""

import math

import torch
import torch.nn as nn


class Block(nn.Module):
    """One pre-normalised block: causal multi-head attention, then (with mlp) a 4× GELU perceptron."""

    def __init__(self, width, n_heads, mlp):
        super().__init__()
        self.n_heads, self.dh = n_heads, width // n_heads
        self.ln1 = nn.LayerNorm(width)
        self.Wq = nn.Linear(width, width, bias=False)
        self.Wk = nn.Linear(width, width, bias=False)
        self.Wv = nn.Linear(width, width, bias=False)
        self.Wo = nn.Linear(width, width, bias=False)
        self.mlp = mlp
        if mlp:
            self.ln2 = nn.LayerNorm(width)
            self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, l, rec=None, bias=None, vpatch=None, opatch=None):
        """The residual stream after block l, with the hooks of the module docstring."""
        B, T, width = x.shape
        normed = self.ln1(x)
        q = self.Wq(normed).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        k = self.Wk(normed).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        v = self.Wv(normed).view(B, T, self.n_heads, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        logits = logits.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        if bias:
            logits = logits.clone()
            for (bias_layer, bias_head), mu in bias.items():
                if bias_layer == l:
                    logits[:, bias_head] = logits[:, bias_head] + mu
        att = logits.softmax(-1)
        if vpatch and l in vpatch:
            v = vpatch[l](v)
        o = att @ v
        if opatch and l in opatch:
            o = opatch[l](o)
        if rec is not None:
            rec[l] = dict(a=att, v=v, o=o)
        x = x + self.Wo(o.transpose(1, 2).reshape(B, T, width))
        if self.mlp:
            x = x + self.ff(self.ln2(x))
        return x


class Transformer(nn.Module):
    """The network: token and position embeddings, n_layers blocks of n_heads heads, a final layer norm and
    an untied unembedding."""

    def __init__(self, vocab, T, width=64, n_heads=4, n_layers=2, mlp=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(T, width)
        self.blocks = nn.ModuleList([Block(width, n_heads, mlp) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(width)
        self.unemb = nn.Linear(width, vocab, bias=False)
        self.n_heads, self.dh = n_heads, width // n_heads

    def forward(self, x, rec=None, bias=None, vpatch=None, opatch=None):
        """The logits (B, T, vocab) for tokens x (B, T), with the hooks of the module docstring."""
        B, T = x.shape
        z = self.emb(x) + self.pos(torch.arange(T))[None]
        for l, block in enumerate(self.blocks):
            z = block(z, l, rec, bias, vpatch, opatch)
        return self.unemb(self.lnf(z))

    def head_out_to_logits(self, l, h, o):
        """What head h of layer l writes, as direct logits, for head outputs o (..., dh): its output map's
        slice, unembedded, ignoring the final normalisation's scale."""
        Wo = self.blocks[l].Wo.weight[:, h * self.dh:(h + 1) * self.dh]
        return (o @ Wo.T) @ self.unemb.weight.T
