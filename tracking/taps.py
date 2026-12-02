"""Experiment 1 in pretrained models and Experiment 6 (a pretrained reader): Pretrained transformers with
their attention replaced by an equivalent that records each head and adds a bias to chosen logits: Qwen2
(Qwen2.5-0.5B) and GPT-NeoX (Pythia).

Each replacement computes the layer's attention as the model does and reproduces its logits (the paper's
checks: to float32 rounding). At a query position p and a token j it records, per head, the attention
a_j, the value v_j, the head's output at p and its held value H = (o − a_j v_j) / (1 − a_j): the head's
centre for token j, in its value space (frames.py). A bias μ on the logit p → j is the head's weight.

Call the models with use_cache=False and whole sequences (no key-value cache). Also here: loading a model
(`load`), hooks that capture the heads' outputs (`Capture`, `run_captured`), what a head writes as direct
logits (`head_dla`), and which candidate value lies nearest a head's centre (`expected_candidate`).
"""

import numpy as np
import torch

_MODELS = {}


def load(name, revision=None, untrained=False):
    """A causal language model from the Hugging Face hub (downloaded on first use), in float32 with eager
    attention and no gradients, and its tokenizer. untrained=True gives a network of the same
    configuration with random parameters (torch seed 0), the untrained control."""
    key = (name, revision, untrained)
    if key not in _MODELS:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name)
        if untrained:
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(name),
                                                     attn_implementation="eager")
        else:
            model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32,
                                                         attn_implementation="eager")
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _MODELS[key] = (model, tok)
    return _MODELS[key]


class QwenTap:
    """with QwenTap(model, query, j, mu) as t: model(...); then t.rec[layer] = dict(a_j, lev, centre, v_j,
    out), each (B, heads, ...).

    query, j    (B,) long tensors: the query position p and the token j, per sequence.
    mu          a bias added to the logit towards j (the weight), in the layers given (default every layer);
                a float or a 0-d tensor.
    rows        'all' (the bias acts from every position) or 'answer' (from p only: one gain per head, so
                each head's centre is exact).
    bias_heads  None (every head of the biased layers) or a list of the heads biased.
    centre_at_j {layer: [heads]}: those heads' outputs at p are replaced by their held value, the case
                v_j = H, after which nothing downstream should move with the bias.
    Qwen2 uses grouped-query attention: query heads of one group share keys and values, so v_j is shared
    within a group and the centres differ only through attention.
    """

    def __init__(self, model, query, j, mu=0.0, layers=None, record=True, centre_at_j=None, rows="all",
                 bias_heads=None):
        self.model, self.query, self.j, self.mu, self.record = model, query, j, mu, record
        self.centre_at_j, self.rows, self.bias_heads = centre_at_j or {}, rows, bias_heads
        self.layers = set(range(len(model.model.layers))) if layers is None else set(layers)
        self.rec, self._old = {}, []

    def _forward(self, attention, li):
        """The replacement of layer li's attention forward."""
        from transformers.models.qwen2 import modeling_qwen2

        tap = self

        def forward(hidden_states, position_embeddings=None, attention_mask=None, **kw):
            """Qwen2's attention, recording and biasing as the class docstring says."""
            assert kw.get("past_key_values") is None and kw.get("past_key_value") is None, "use_cache=False"
            B, T, _ = hidden_states.shape
            n_heads, n_groups, dh = (attention.config.num_attention_heads, attention.num_key_value_groups,
                                     attention.head_dim)
            q = attention.q_proj(hidden_states).view(B, T, -1, dh).transpose(1, 2)
            k = attention.k_proj(hidden_states).view(B, T, -1, dh).transpose(1, 2)
            v = attention.v_proj(hidden_states).view(B, T, -1, dh).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = modeling_qwen2.apply_rotary_pos_emb(q, k, cos, sin)
            k, v = modeling_qwen2.repeat_kv(k, n_groups), modeling_qwen2.repeat_kv(v, n_groups)
            logits = torch.matmul(q, k.transpose(2, 3)) * attention.scaling
            if attention_mask is None:
                attention_mask = torch.full((T, T), float("-inf"), dtype=logits.dtype).triu(1)[None, None]
            if attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros_like(logits).masked_fill(~attention_mask, float("-inf"))
            logits = logits + attention_mask
            batch = torch.arange(B)
            if li in tap.layers and not (isinstance(tap.mu, float) and tap.mu == 0.0):
                n_biased = 1 if tap.bias_heads is None else n_heads
                where = torch.zeros(B, n_biased, T if tap.rows == "answer" else 1, T, dtype=logits.dtype)
                for head in [0] if tap.bias_heads is None else list(tap.bias_heads):
                    if tap.rows == "answer":
                        where[batch, head, tap.query, tap.j] = 1.0
                    else:
                        where[batch, head, 0, tap.j] = 1.0
                logits = logits + tap.mu * where
            att = torch.softmax(logits, -1)
            att_p, v_j = att[batch, :, tap.query], v[batch, :, tap.j]
            a_j = att_p[batch, :, tap.j]
            out_p = torch.einsum("bht,bhtd->bhd", att_p, v)
            centre = (out_p - a_j[..., None] * v_j) / (1 - a_j[..., None]).clamp_min(1e-12)
            out = torch.matmul(att, v)
            if li in tap.centre_at_j:
                heads = tap.centre_at_j[li]
                out_p = out_p.clone()
                out_p[:, heads] = centre[:, heads]
                out = out.clone()
                out[batch, :, tap.query] = out_p
            if tap.record:
                tap.rec[li] = dict(a_j=a_j.detach(), lev=(a_j * (1 - a_j)).detach(), centre=centre.detach(),
                                   v_j=v_j.detach(), out=out_p.detach())
            return attention.o_proj(out.transpose(1, 2).reshape(B, T, -1)), att

        return forward

    def __enter__(self):
        for li, layer in enumerate(self.model.model.layers):
            self._old.append(layer.self_attn.forward)
            layer.self_attn.forward = self._forward(layer.self_attn, li)
        return self

    def __exit__(self, *exc):
        for layer, forward in zip(self.model.model.layers, self._old):
            layer.self_attn.forward = forward
        self._old = []


class NeoXTap:
    """with NeoXTap(model, query, j, mu, layer, head) as t: model(...): GPT-NeoX attention replaced by an
    equivalent that adds a bias mu to one head's logit from the query position p (query) to token j (per
    sequence) and records that head's a_j, v_j, output and held value in t.rec. out_at_centre=True replaces
    the head's output at p by its held value."""

    def __init__(self, model, query=None, j=None, mu=0.0, layer=None, head=None, out_at_centre=False):
        self.model, self.query, self.j, self.mu, self.layer, self.head = model, query, j, mu, layer, head
        self.out_at_centre = out_at_centre
        self.rec, self._old = {}, []

    def _forward(self, attention, li):
        """The replacement of layer li's attention forward."""
        from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

        tap = self

        def forward(hidden_states, attention_mask=None, head_mask=None, layer_past=None,
                    output_attentions=False,
                    cache_position=None, position_embeddings=None, **kw):
            """GPT-NeoX's attention, recording and biasing as the class docstring says."""
            B, T, _ = hidden_states.shape
            qkv = attention.query_key_value(hidden_states).view(
                B, T, -1, 3 * attention.head_size).transpose(1, 2)
            q, k, v = qkv.chunk(3, dim=-1)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            logits = torch.matmul(q, k.transpose(2, 3)) * attention.scaling
            if attention_mask is None:
                attention_mask = torch.full((T, T), float("-inf"), dtype=logits.dtype).triu(1)[None, None]
            if attention_mask.dtype == torch.bool:
                attention_mask = torch.zeros_like(logits).masked_fill(~attention_mask, float("-inf"))
            logits = logits + attention_mask[:, :, :, :T]
            batch = torch.arange(B)
            if tap.layer == li and tap.query is not None:
                logits = logits.clone()
                logits[batch, tap.head, tap.query, tap.j] = logits[batch, tap.head, tap.query, tap.j] + tap.mu
            att = torch.softmax(logits, -1)
            out = torch.matmul(att, v)
            if tap.layer == li and tap.query is not None:
                a_j = att[batch, tap.head, tap.query][batch, tap.j]
                v_j, out_p = v[batch, tap.head, tap.j], out[batch, tap.head, tap.query]
                centre = (out_p - a_j[:, None] * v_j) / (1 - a_j[:, None]).clamp_min(1e-12)
                tap.rec = dict(a=a_j.detach(), v=v_j.detach(), out=out_p.detach(), centre=centre.detach())
                if tap.out_at_centre:
                    out = out.clone()
                    out[batch, tap.head, tap.query] = centre
            return attention.dense(out.transpose(1, 2).reshape(B, T, -1)), att

        return forward

    def __enter__(self):
        for li, layer in enumerate(self.model.gpt_neox.layers):
            self._old.append(layer.attention.forward)
            layer.attention.forward = self._forward(layer.attention, li)
        return self

    def __exit__(self, *exc):
        for layer, forward in zip(self.model.gpt_neox.layers, self._old):
            layer.attention.forward = forward
        self._old = []


class Capture:
    """Forward hooks on a Qwen2 model: per layer the heads' outputs (the input to o_proj, (B, T, heads·dh))
    and the input to the final norm (B, T, d)."""

    def __init__(self, model):
        self.model, self.o, self.final, self.hooks = model, {}, None, []

    def __enter__(self):
        for l, layer in enumerate(self.model.model.layers):
            def before_o_proj(module, args, l=l):
                self.o[l] = args[0].detach()
            self.hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(before_o_proj))

        def before_final_norm(module, args):
            self.final = args[0].detach()
        self.hooks.append(self.model.model.norm.register_forward_pre_hook(before_final_norm))
        return self

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def run_captured(model, X, attn=True):
    """A batch (B × T token ids) through a Qwen2 model with Capture: logits, attentions per layer, capture."""
    x = torch.as_tensor(np.asarray(X), dtype=torch.long)
    with Capture(model) as cap:
        with torch.no_grad():
            out = model(input_ids=x, use_cache=False, output_attentions=attn)
    return out.logits, (out.attentions if attn else None), cap


def head_dla(model, cap, l, h, b, t, ids):
    """What head (l, h) writes, as direct logits on the tokens ids at (b, t): its slice of o_proj, the final
    RMSNorm's scale at the actual residual, and the unembedding."""
    attention = model.model.layers[l].self_attn
    dh = attention.head_dim
    written = attention.o_proj.weight[:, h * dh:(h + 1) * dh] @ cap.o[l][b, t, h * dh:(h + 1) * dh]
    x = cap.final[b, t]
    norm = model.model.norm
    normed = norm.weight * written / torch.sqrt((x * x).mean() + norm.variance_epsilon)
    return model.lm_head.weight[ids] @ normed


def stack(rec, key):
    """(B, layers, heads, ...) from a QwenTap's records."""
    return torch.stack([rec[l][key] for l in sorted(rec)], 1)


def expected_candidate(centre, cand_v, ridge=1e-3):
    """Which candidate's value lies nearest each head's centre, for one item.

    centre (L, H, dh); cand_v (C, L, H, dh), the head's value at the token with each candidate swapped in.
    Distances are measured in the span of the candidates' values, whitened by their covariance over the
    candidates (ridge times the mean variance added). Returns idx (L, H), dist (C, L, H) and in_span
    (L, H), the share of |centre − the candidates' mean|² that lies in their span: where it is small the
    centre is near no candidate in particular.
    """
    mean = cand_v.mean(0)
    deviations = cand_v - mean
    n_candidates = deviations.shape[0]
    U, singular, Vt = torch.linalg.svd(deviations.permute(1, 2, 0, 3), full_matrices=False)
    keep = (singular > 1e-6 * singular[..., :1]).to(singular.dtype)
    var = singular**2 / max(n_candidates - 1, 1)
    reg = ridge * (var * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True)
    zc = torch.einsum("lhkd,lhd->lhk", Vt, centre - mean) * keep
    zv = torch.einsum("lhkd,clhd->clhk", Vt, deviations) * keep
    dist = (((zv - zc) ** 2) / (var + reg)).sum(-1).sqrt()
    in_span = (zc**2).sum(-1) / ((centre - mean) ** 2).sum(-1).clamp_min(1e-30)
    return dist.argmin(0), dist, in_span
