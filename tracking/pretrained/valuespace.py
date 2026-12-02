"""Experiment 1 in Pythia and Qwen, the centre measured through the value map: κ of the induction heads'
centres in each head's own input space (Definition 3, as induction/valuespace.py and induction/knowing.py
measure it in the small networks), the primary measure of how far a head's centre tracks the trigger's
continuation; the held value decoded from attention (pythia.py's and qwen.py's 'centre') is kept beside it.

On the same sequences, word maps and causes as pythia.occurrence_run and qwen.induction (recomputed here from
the same random draws), at the rule's lag for the held value (measure.LAG), for each induction head (Pythia:
the IH of each rule at each checkpoint, pythia.py's; Qwen: its twelve induction heads):
  the head's input u is its layer's normalised residual stream (GPT-NeoX's and Qwen2's input_layernorm);
  its value map W_V is its slice of the value projection (Qwen2: the key-value head of its group), and P_E
  the projector onto W_V's row space; its centre along E is P_E Σ_{k≠τ} ã_k u_k, ã the attention at the
  query renormalised without τ; κ = 1 − Σ‖P_E(∂_u x̂ − ∂_u x)‖² / Σ‖P_E ∂_u x‖² pooled over the queries,
  with its coverage Σ‖P_E ∂_u x‖² / Σ‖∂_u x‖² (below knowing.COVERAGE_MIN the frame does not apply along
  the cause).
Each sequence writes the tokens in its own words, so the small networks' input response (the mean input over
the test set's continuations carrying each token) is not available. The input's response ∂_u x at the newest
continuation τ is taken two ways, both of which agree with that one on the small networks:
  'E2' (primary)  from replays of τ's own input, as knowing.py's κ_E2: with p = R[v] the probability that
                  the cause sets τ (v the value it moves towards, o the one it moves away from),
                  ∂_u x = p (u_τ(changed sequence, v) − u_τ(sequence, o))
                          + (1 − p) (u_τ(changed, w) − u_τ(w)),
                  w an unrelated value: τ's input in its own context, so a word that the context repeats is
                  compared with a word that it repeats;
  'T'             ∂_u x = Σ_c R[c] u_τ(c), u_τ(c) τ's input in the unchanged sequence with its word set to
                  c's (induction/valuespace.py's 'T'); in a pretrained model it also compares a word new to
                  the context with one the context repeats, which the centre cannot match.
For each: 'k' and 'cov'; 'kv', a diagnostic, the same comparison after the value map, in the head's value
space (1 − Σ‖W_V(∂_u x̂ − ∂_u x)‖² / Σ‖W_V ∂_u x‖²). And κ of the decoded held value ('dec', reproducing
the cached 'centre' as a check). `pythia(size, rev)` and `qwen(cond)` are cached as
pretrained/pythia_valuespace and pretrained/qwen_valuespace.
"""

import numpy as np
import torch

from .. import frames, settings
from ..induction import data as D
from ..induction import gen
from ..induction.measure import LAG, tracking_jobs
from . import words

NV = D.N_VALS
VAL0 = int(D.VALS[0])
BATCH = 8


def _layers(model, arch):
    """The model's decoder layers."""
    return model.gpt_neox.layers if arch == "neox" else model.model.layers


def _value_map(model, arch, l, h):
    """Head (l, h)'s value map W_V (dh × width), in float64, and the projector onto its row space."""
    if arch == "neox":
        attention = model.gpt_neox.layers[l].attention
        dh = attention.head_size
        W = attention.query_key_value.weight.view(-1, 3 * dh, model.config.hidden_size)[h, 2 * dh:]
    else:
        attention = model.model.layers[l].self_attn
        dh = attention.head_dim
        group = h // attention.num_key_value_groups
        W = attention.v_proj.weight[group * dh:(group + 1) * dh]
    W = W.detach().double().numpy()
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    V = Vt[s >= 1e-6 * s[0]]
    return W, V.T @ V


def _run(model, arch, X, layers):
    """Attentions of every layer and the normalised input of the given layers, for token ids X, in batches:
    (att {l: (B, heads, T, T)}, u {l: (B, T, width)}) for the layers given."""
    att, inputs = {l: [] for l in layers}, {l: [] for l in layers}
    for start in range(0, len(X), BATCH):
        captured, hooks = {}, []
        for l in layers:
            hooks.append(_layers(model, arch)[l].input_layernorm.register_forward_hook(
                lambda m, i, o, l=l: captured.__setitem__(l, o.detach())))
        try:
            with torch.no_grad():
                out = model(input_ids=torch.as_tensor(np.asarray(X[start:start + BATCH]), dtype=torch.long),
                            use_cache=False, output_attentions=True)
        finally:
            for hook in hooks:
                hook.remove()
        for l in layers:
            att[l].append(out.attentions[l].detach())
            inputs[l].append(captured[l])
    return {l: torch.cat(v) for l, v in att.items()}, {l: torch.cat(v) for l, v in inputs.items()}


def _held_input(a, u, tau):
    """Σ_{k≠τ} a_k u_k / (1 − a_τ): the input whose value equals the held value."""
    held = a @ u - a[tau] * u[tau]
    return held / max(1 - float(a[tau]), 1e-6)


def _measure(model, arch, rule, seqs, wmaps, prefix, jobs, heads):
    """κ of each head's centre (E2 and T, with coverage) and κ of its decoded held value, for each head
    (l, h), on the sequences given and their causes (jobs at the rule's lag for the held value)."""
    n_prefix = len(prefix)
    X_abstract = np.stack([np.concatenate([np.full(n_prefix, -1), s["toks"]]) for s in seqs])
    X_words = np.stack([words.to_words(s["toks"], wmap, prefix) for s, wmap in zip(seqs, wmaps)])
    lag_held = LAG[rule][1]
    chosen = [j for j in jobs if j["Rc"] is not None
              and str(j["lag"] if isinstance(j["lag"], str) else j["lag"] - 1) == str(lag_held)]
    layers = sorted({l for l, h in heads})
    replayed = [words.to_words(j["toks"], wmaps[j["b"]], prefix) for j in chosen]
    att_b, u_b = _run(model, arch, X_words, layers)
    att_a, u_a = _run(model, arch, np.stack(replayed), layers)
    width = u_b[layers[0]].shape[-1]
    probes, owners = [], []  # (job, form, weight): the replays of τ's own input
    for ji, j in enumerate(chosen):
        tau, wmap, R = j["cps"][-1], wmaps[j["b"]], j["Rc"]

        def probe(base, value, form, weight):
            """τ's word in `base` set to `value`'s, its input to be weighted by `weight` into ∂_u x."""
            x = base.copy()
            x[tau] = wmap[VAL0 + int(value)]
            probes.append(x)
            owners.append((ji, form, weight))

        for c in np.flatnonzero(np.abs(R) > 0):
            probe(X_words[j["b"]], c, "T", R[c])
        if np.abs(R).max() > 0:
            v, o = int(np.argmax(R)), int(np.argmin(R))
            p = float(R[v])
            w = [c for c in range(NV) if c not in (v, o)][j["b"] % (NV - 2)]
            for base, value, weight in ((replayed[ji], v, p), (X_words[j["b"]], o, -p),
                                        (replayed[ji], w, 1 - p), (X_words[j["b"]], w, -(1 - p))):
                probe(base, value, "E2", weight)
    _, u_p = _run(model, arch, np.stack(probes), layers)
    R_input = {form: [{l: np.zeros(width) for l in layers} for _ in chosen] for form in ("T", "E2")}
    for i, (ji, form, weight) in enumerate(owners):  # zero where the cause leaves τ (R = 0)
        tau = chosen[ji]["cps"][-1]
        for l in layers:
            R_input[form][ji][l] = R_input[form][ji][l] + weight * u_p[l][i, tau].double().numpy()
    out = {}
    for (l, h) in heads:
        W, P = _value_map(model, arch, l, h)
        sums = {form: [0.0] * 5 for form in R_input}
        dec_pairs = ([], [])
        for ji, j in enumerate(chosen):
            b, q, cps = j["b"], j["q"], j["cps"]
            tau = cps[-1]
            ab, aa = att_b[l][b, h, q].double().numpy(), att_a[l][ji, h, q].double().numpy()
            moved = (_held_input(aa, u_a[l][ji].double().numpy(), tau)
                     - _held_input(ab, u_b[l][b].double().numpy(), tau))
            dE, dV = P @ moved, W @ moved
            for form, R_form in R_input.items():
                Ru = R_form[ji][l]
                PR, RV = P @ Ru, W @ Ru
                for i, term in enumerate((((dE - PR) ** 2).sum(), (PR ** 2).sum(), (Ru ** 2).sum(),
                                          ((dV - RV) ** 2).sum(), (RV ** 2).sum())):
                    sums[form][i] += float(term)
            ab32, aa32 = att_b[l][b, h, q].numpy(), att_a[l][ji, h, q].numpy()
            dec_pairs[0].append(frames.decoded(aa32, j["ta"], cps[:-1], VAL0, NV) / max(1 - aa32[tau], 1e-6)
                                - frames.decoded(ab32, X_abstract[b], cps[:-1], VAL0, NV)
                                / max(1 - ab32[tau], 1e-6))
            dec_pairs[1].append(j["Rc"])
        entry = dict(l=l, h=h, dec=frames.kappa(np.array(dec_pairs[0]), np.array(dec_pairs[1])))
        for form, v in sums.items():
            entry[form] = dict(k=1 - v[0] / v[1] if v[1] > 1e-12 else None, cov=v[1] / v[2] if v[2] > 0 else None,
                               kv=1 - v[3] / v[4] if v[4] > 1e-12 else None)
        out[f"L{l}H{h}"] = entry
    return dict(rule=rule, lag=lag_held, n_jobs=len(chosen), heads=out)


def _jobs(rule, seqs, wmaps, prefix, seed):
    """The causes of pythia.occurrence_run and qwen.induction, with the replayed abstract tokens."""
    n_prefix = len(prefix)
    jobs = tracking_jobs(rule, seqs, np.random.default_rng(seed), offset=n_prefix)
    for j in jobs:
        j["ta"] = np.concatenate([np.full(n_prefix, -1), j["toks"]])
    return jobs


def pythia(size, rev):
    """The IH of each rule at one Pythia checkpoint (pythia.py's), on that rule's sequences in words."""
    from . import pythia as PY

    model, tok = PY.load_model(size, rev)
    pool = words.word_pool(tok, "pythia", 3000)
    prefix = tok("Words:").input_ids
    measured = settings.load("pretrained/pythia", size, rev)
    out = dict(size=size, rev=rev, conds={})
    for cond in ("stable", "noisy", "drift"):
        rng = np.random.default_rng([4242, sum(map(ord, cond))])
        seqs = [gen.sequence(cond, rng) for _ in range(48)]
        wmaps = [words.word_map(pool, rng) for _ in range(48)]
        jobs = _jobs(cond, seqs, wmaps, prefix, [97531, sum(map(ord, cond))])
        ih = tuple(measured["conds"][cond]["ih"])
        out["conds"][cond] = dict(ih=list(ih), **_measure(model, "neox", cond, seqs, wmaps, prefix, jobs, [ih]))
    return settings.round_floats(out, 8)


def qwen(cond, n_test=48):
    """Qwen's induction heads on one rule's sequences in words (qwen.py's)."""
    from . import qwen as QW

    model, tok, pool, prefix = QW.lm()
    ih_heads, _ = QW.induction_heads()
    rng = np.random.default_rng([4242, len(cond), sum(map(ord, cond))])
    seqs = [gen.sequence(cond, rng) for _ in range(n_test)]
    wmaps = [words.word_map(pool, rng) for _ in range(n_test)]
    jobs = _jobs(cond, seqs, wmaps, prefix, [97531, sum(map(ord, cond))])
    return settings.round_floats(dict(cond=cond, **_measure(model, "qwen", cond, seqs, wmaps, prefix, jobs,
                                                            [tuple(x) for x in ih_heads])), 8)
