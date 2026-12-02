"""Experiment 1, attention against knowing: attention and knowing measured on every head of one network.

For one network on one set of test sequences, every head of both layers is measured twice: by its attention,
as attention analysis would, and by whether its centre tracks the cause, as Definition 3 asks.

Attention:
  induction   the induction score: the attention from a trigger to the continuations of its earlier
              occurrences, summed over them (measure.py's);
  newest      the attention on the newest earlier continuation (occurrence τ);
  bag         the attention on other triggers' continuations;
  prefix      prefix matching on repeated random tokens (measure.py's);
  profiles    attention by age over the earlier continuations against the optimal coefficients (second-layer
              heads use measure.py's `_head_by_age`; the shared world has no linear optimum and is skipped).

Knowing, at one query per test sequence (an occurrence n ≥ 4 of a trigger, with its cause as in measure.py;
in the shared world, the shared latent changed from the start, shared.py):
  kappa_E     Definition 3 in the head's own input space. The weight is the logit on τ; the input is the
              head's layer-normalised input u_τ; the directions with leverage are the row space of the head's
              value map W_V (E). The centre along E is P_E Σ_{k≠τ} ã_k u_k, ã the attention renormalised
              without τ: the input whose value equals the held value. Its response to the cause is taken from
              the replayed sequence; the input's response ∂_u x = Σ_c R[c] ū_c maps the rule's expected
              one-hot response R through the mean input ū_c at continuations carrying token c. Pooled over
              queries, κ_E = 1 − Σ‖P_E(∂_u x̂ − ∂_u x)‖² / Σ‖P_E ∂_u x‖², and its coverage is
              Σ‖P_E ∂_u x‖² / Σ‖∂_u x‖². Below a coverage of 0.1 the frame does not apply along the cause, and
              the head does not know it.
  kappa_E2    the same with ∂_u x from replays of the newest continuation's own input, its token set to the
              old and the new value (with the rule's probability that the cause sets it) and to an unrelated
              value (otherwise): correct where a second-layer input carries context that moves with the
              cause (the shared world). Also its fitted scale and κ with that scale ('scale', 'ks').
              Computed for the rules whose cause sets the newest item with a known probability (fixed,
              noisy, shared).
  dec_<l>.<h>     κ of the held value decoded from attention, as Experiment 1 measures it (frames.decoded over
                  the trigger's older continuations; it ignores W_V);
  decall_<l>.<h>  the same decoded over every earlier continuation, any trigger's;
  net, opt        κ of the network's prediction and of the optimal predictor's (Definition 1);
  opt_centre      κ of the optimal held value.

Value-map surgery ('wv'): the induction head's W_V with the token-identity subspace (the span of the centred
token means ū_c, 99.9% of their variance) projected out of its input; 'wvall': the same for every
second-layer head with induction score ≥ 0.5. The heads are in the last layer, so no attention changes
(att_max_change records the largest change, which is exactly 0).

`measure` returns all of it as one dict, cached as exp1/attention_knowing.
"""

import copy

import numpy as np
import torch

from .. import frames, settings
from . import data as D
from . import measure as ME
from . import shared as SH
from .train import load as load_network

VAL0, NV = int(D.VALS[0]), D.N_VALS
P_CAUSE = dict(shared=SH.P_SHARED, noisy=D.P_TRUE, stable=1.0)  # how often the cause sets the newest item
COVERAGE_MIN = 0.1  # below this the frame does not apply along the cause
IDENTITY_VARIANCE = 0.999  # the share of the token means' variance the surgery removes


def record(model, X):
    """The logits and, per layer, the attention a (B, heads, T, T), the values v and the heads' input u
    (B, T, width), the layer-normalised residual stream."""
    rec, inputs, hooks = {}, {}, []
    for l, block in enumerate(model.blocks):
        hooks.append(block.ln1.register_forward_hook(
            lambda m, i, o, l=l: inputs.__setitem__(l, o.detach())))
    with torch.no_grad():
        logits = model(torch.as_tensor(X), rec=rec)
    for hook in hooks:
        hook.remove()
    for l in rec:
        rec[l]["u"] = inputs[l]
    return logits, rec


def token_means(rec, X, layer):
    """ū_c: the mean head input of `layer` at positions holding continuation token c (after any trigger),
    (NV, width), and the counts."""
    u = rec[layer]["u"].numpy()
    sums = np.zeros((NV, u.shape[-1]))
    counts = np.zeros(NV)
    for b in range(X.shape[0]):
        for t in range(1, X.shape[1]):
            if X[b, t - 1] < D.N_KEYS and VAL0 <= X[b, t] < VAL0 + NV:
                sums[X[b, t] - VAL0] += u[b, t]
                counts[X[b, t] - VAL0] += 1
    return sums / np.maximum(counts, 1)[:, None], counts


def value_projector(W):
    """The projector onto the row space of a head's value map W (dh, width): the input directions it reads,
    those along which the weight has leverage on the output."""
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    V = Vt[s >= 1e-6 * s[0]]
    return V.T @ V


def identity_blind(model, layer, head, means):
    """A copy of the model with head (layer, head)'s value map blind to the token-identity subspace, the span
    of the centred token means (IDENTITY_VARIANCE of their variance); and that subspace's rank."""
    centred = means - means.mean(0, keepdims=True)
    _, s, Vt = np.linalg.svd(centred, full_matrices=False)
    share = np.cumsum(s ** 2) / np.sum(s ** 2)
    rank = int(np.searchsorted(share, IDENTITY_VARIANCE) + 1)
    P = Vt[:rank].T @ Vt[:rank]
    blind = copy.deepcopy(model)
    with torch.no_grad():
        W = blind.blocks[layer].Wv.weight
        rows = slice(head * blind.dh, (head + 1) * blind.dh)
        W[rows] = W[rows] @ torch.as_tensor(np.eye(P.shape[0]) - P, dtype=W.dtype)
    return blind, rank


def test_queries(rule, seed, step):
    """The test sequences of a rule (or 'shared'), their tokens, their trigger queries and the causes (jobs,
    one query per sequence, as measure.tracking_jobs)."""
    if rule != "shared":
        seqs, X, Q = ME.test_set(rule)
        rng = np.random.default_rng([97531, seed, step, D.CONDS.index(rule)])
        return seqs, X, Q, ME.tracking_jobs(rule, seqs, rng)
    rng = np.random.default_rng([2468, 4242])
    seqs = [SH.sequence(rng) for _ in range(ME.N_TEST)]
    X = np.stack([s["toks"] for s in seqs])
    Q = [D.queries(x) for x in X]
    rng = np.random.default_rng([97531, seed, step, 4242])
    jobs = []
    for b, seq in enumerate(seqs):
        by_key = {}
        for o in seq["occ"]:
            by_key.setdefault(o["key"], []).append(o)
        candidates = [(key, n) for key, occ in by_key.items() for n in range(len(occ)) if n >= 4]
        if not candidates:
            continue
        key, n = candidates[int(rng.integers(len(candidates)))]
        occ = by_key[key]
        old = seq["m"]
        v = int([c for c in range(NV) if c != old][int(rng.integers(NV - 1))])
        R = SH.expected_response(old, v)
        jobs.append(dict(b=b, key=key, n=n, q=occ[n]["kpos"], cps=[occ[i]["cpos"] for i in range(n)],
                         lag="map0", toks=SH.intervened(seq, v), Rn=R, Rc=R))
    return seqs, X, Q, jobs


def continuations_before(x, q):
    """The positions of every continuation (the token after any trigger) before position q."""
    return [t for t in range(1, q) if x[t - 1] < D.N_KEYS and VAL0 <= x[t] < VAL0 + NV]


def _optimal(rule, hist_all, hist_own):
    """The optimal predictive distribution: from every earlier continuation in the shared world, from the
    trigger's own otherwise."""
    return SH.predictive(hist_all) if rule == "shared" else D.predictive(rule, hist_own)


def _surgery(model, rec, X, induction, surgery, out):
    """The model with the surgery applied ('wv' the induction head, 'wvall' every second-layer head with
    induction score ≥ 0.5), the rank and heads recorded in out."""
    last = len(model.blocks) - 1
    means, _ = token_means(rec, X, last)
    heads = ([out["ih"]] if surgery == "wv"
             else [h for h in range(model.n_heads) if induction[last][h] >= 0.5])
    rank = None
    for head in heads:
        model, rank = identity_blind(model, last, head, means)
    out["surgery_rank"] = rank
    out["surgery_heads"] = heads
    return model


def _attention(rec, X, Q, rule, n_layers, n_heads):
    """Per layer and head: the attention on the newest earlier continuation and on other triggers'
    continuations (at queries with at least two earlier occurrences), and attention by age against the
    optimal coefficients (the correlation r, and the profiles over six earlier continuations)."""
    newest = np.zeros((n_layers, n_heads))
    bag = np.zeros((n_layers, n_heads))
    n_queries = 0
    for b in range(len(X)):
        for q, k, cps in Q[b]:
            if len(cps) >= 2:
                n_queries += 1
                others = [t for t in continuations_before(X[b], q) if t not in cps]
                for l in range(n_layers):
                    newest[l] += rec[l]["a"][b, :, q, cps[-1]].numpy()
                    if others:
                        bag[l] += rec[l]["a"][b, :, q, others].sum(-1).numpy()
    profiles = {}
    if rule != "shared":
        for l in range(n_layers):
            for h in range(n_heads):
                by_age = ME._head_by_age(rule, rec[l]["a"], X, Q, h)["profiles"]
                rs = [np.corrcoef(p["head"], p["opt"])[0, 1] for p in by_age
                      if p["opt"] is not None and np.std(p["opt"]) > 1e-9 and np.std(p["head"]) > 1e-12]
                profiles[f"{l}.{h}"] = dict(
                    r=float(np.nanmean(rs)) if rs else None,
                    profile6=next((p["head"] for p in by_age if p["n"] == 6), None),
                    opt6=next((p["opt"] for p in by_age if p["n"] == 6), None))
    return (newest / max(n_queries, 1)).tolist(), (bag / max(n_queries, 1)).tolist(), profiles


def _newest_item_response(model, X, jobs, rule, lag_held):
    """For kappa_E2: per job, per layer, the input's response at τ from replays of the newest continuation's
    own input, its token at the old and new value (weight P_CAUSE) and at an unrelated value (the rest)."""
    if rule not in P_CAUSE:
        return {}
    chosen = [ji for ji, j in enumerate(jobs) if j["Rc"] is not None and str(j["lag"]) == str(lag_held)]
    if not chosen:
        return {}
    variants = {k: [] for k in ("b1", "a1", "b0", "a0")}
    for ji in chosen:
        j = jobs[ji]
        tau = j["cps"][-1]
        v, old = int(np.argmax(j["Rc"])), int(np.argmin(j["Rc"]))
        unrelated = [c for c in range(NV) if c not in (v, old)][j["b"] % (NV - 2)]
        for key, base, tok in (("b1", X[j["b"]], old), ("a1", j["toks"], v), ("b0", X[j["b"]], unrelated),
                               ("a0", j["toks"], unrelated)):
            x = base.copy()
            x[tau] = VAL0 + tok
            variants[key].append(x)
    recs = {k: record(model, np.stack(v))[1] for k, v in variants.items()}
    p = P_CAUSE[rule]
    out = {}
    for si, ji in enumerate(chosen):
        tau = jobs[ji]["cps"][-1]
        out[ji] = {l: p * (recs["a1"][l]["u"][si, tau] - recs["b1"][l]["u"][si, tau]).numpy()
                   + (1 - p) * (recs["a0"][l]["u"][si, tau] - recs["b0"][l]["u"][si, tau]).numpy()
                   for l in recs["a1"]}
    return out


def _held_input(a, u, tau):
    """The head's held input: Σ_{k≠τ} a_k u_k / (1 − a_τ), the input whose value equals the held value."""
    held = (a[:, None] * u).sum(0) - a[tau] * u[tau]
    return held / max(1 - a[tau], 1e-6)


def _knowing(model, rule, X, jobs, rec, rec_rep, logits, logits_rep, newest_response):
    """κ_E, κ_E2 (as pooled sums), and every κ of the module docstring pooled by measure.KappaPool."""
    n_layers, n_heads = len(model.blocks), model.n_heads
    lag_next, lag_held = ME.LAG[rule] if rule != "shared" else ("map0", "map0")
    pools = {}

    def add(name, *terms):
        entry = pools.setdefault(name, [0.0] * 5)
        for i, term in enumerate(terms):
            entry[i] += term

    means = {l: token_means(rec, X, l)[0] for l in range(n_layers)}
    W = {l: model.blocks[l].Wv.weight.detach().numpy() for l in range(n_layers)}
    PE = {(l, h): value_projector(W[l][h * model.dh:(h + 1) * model.dh])
          for l in range(n_layers) for h in range(n_heads)}
    kp = ME.KappaPool()
    probs_b = logits[:, :, VAL0:VAL0 + NV].softmax(-1)
    probs_a = logits_rep[:, :, VAL0:VAL0 + NV].softmax(-1)
    for ji, j in enumerate(jobs):
        b, q, cps, lag_n = j["b"], j["q"], j["cps"], j["lag"]
        lag_h = lag_n if isinstance(lag_n, str) else lag_n - 1
        xb, xa = X[b], j["toks"]
        if j["Rn"] is not None and str(lag_n) == str(lag_next):
            kp.add("net", lag_n, (probs_a[ji, q] - probs_b[b, q]).numpy(), j["Rn"])
            own_b = [int(xb[t]) - VAL0 for t in cps]
            own_a = [int(xa[t]) - VAL0 for t in cps]
            all_b = [int(xb[t]) - VAL0 for t in continuations_before(xb, q)]
            all_a = [int(xa[t]) - VAL0 for t in continuations_before(xa, q)]
            kp.add("opt", lag_n, _optimal(rule, all_a, own_a) - _optimal(rule, all_b, own_b), j["Rn"])
        if j["Rc"] is None or str(lag_h) != str(lag_held):
            continue
        tau = cps[-1]
        others_b = [t for t in continuations_before(xb, q) if t != tau]
        others_a = [t for t in continuations_before(xa, q) if t != tau]
        for l in range(n_layers):
            Ru = j["Rc"] @ means[l]
            for h in range(n_heads):
                ab, aa = rec[l]["a"][b, h, q].numpy(), rec_rep[l]["a"][ji, h, q].numpy()
                ub, ua = rec[l]["u"][b].numpy(), rec_rep[l]["u"][ji].numpy()
                P = PE[(l, h)]
                dE = P @ (_held_input(aa, ua, tau) - _held_input(ab, ub, tau))
                PR = P @ Ru
                add(f"E_{l}.{h}", float(((dE - PR) ** 2).sum()), float((PR ** 2).sum()),
                    float((Ru ** 2).sum()))
                if ji in newest_response:
                    R2 = newest_response[ji][l]
                    PR2 = P @ R2
                    add(f"F_{l}.{h}", float(((dE - PR2) ** 2).sum()), float((PR2 ** 2).sum()),
                        float((R2 ** 2).sum()), float(dE @ PR2), float(dE @ dE))
                gain_b, gain_a = max(1 - ab[tau], 1e-6), max(1 - aa[tau], 1e-6)
                kp.add(f"dec_{l}.{h}", lag_h, frames.decoded(aa, xa, cps[:-1], VAL0, NV) / gain_a
                       - frames.decoded(ab, xb, cps[:-1], VAL0, NV) / gain_b, j["Rc"])
                kp.add(f"decall_{l}.{h}", lag_h, frames.decoded(aa, xa, others_a, VAL0, NV) / gain_a
                       - frames.decoded(ab, xb, others_b, VAL0, NV) / gain_b, j["Rc"])
        if rule == "shared":
            kp.add("opt_centre", lag_h, SH.predictive([int(xa[t]) - VAL0 for t in others_a])
                   - SH.predictive([int(xb[t]) - VAL0 for t in others_b]), j["Rc"])
        else:
            kp.add("opt_centre", lag_h, D.predictive(rule, [int(xa[t]) - VAL0 for t in cps[:-1]])
                   - D.predictive(rule, [int(xb[t]) - VAL0 for t in cps[:-1]]), j["Rc"])
    kappa = {name: next(iter(lags.values())) for name, lags in kp.kappas().items()}
    kappa_E = {k[2:]: dict(k=1 - v[0] / v[1] if v[1] > 1e-12 else None,
                           coverage=v[1] / v[2] if v[2] > 0 else None)
               for k, v in pools.items() if k.startswith("E_")}
    kappa_E2 = {k[2:]: dict(k=1 - v[0] / v[1] if v[1] > 1e-12 else None,
                            coverage=v[1] / v[2] if v[2] > 0 else None,
                            scale=v[3] / v[1] if v[1] > 1e-12 else None,
                            ks=1 - (v[1] - v[3] ** 2 / v[4]) / v[1] if v[1] > 1e-12 and v[4] > 0 else None)
                for k, v in pools.items() if k.startswith("F_")}
    return kappa, kappa_E, kappa_E2


def measure(cond, arch, seed, steps, step, seqs, surgery):
    """Every head of checkpoint `step` of a network trained on `cond` (an Experiment 1 rule, or 'shared'),
    measured on test sequences of the rule `seqs`, with the value-map surgery `surgery` ('none', 'wv' or
    'wvall')."""
    model = SH.load(seed, step) if cond == "shared" else load_network(cond, arch, seed, step)
    _, X, Q, jobs = test_queries(seqs, seed, step)
    n_layers, n_heads = len(model.blocks), model.n_heads
    logits, rec = record(model, X)
    induction = ME._induction_scores(rec, X, Q, n_layers, n_heads)
    out = dict(cond=cond, arch=arch, seed=seed, steps=steps, step=step, seqs=seqs, surgery=surgery,
               ih=int(np.argmax(induction[n_layers - 1])))
    if surgery != "none":
        model = _surgery(model, rec, X, induction, surgery, out)
        logits_s, rec_s = record(model, X)
        out["att_max_change"] = float(max((rec_s[l]["a"] - rec[l]["a"]).abs().max() for l in rec))
        logits, rec = logits_s, rec_s
        induction = ME._induction_scores(rec, X, Q, n_layers, n_heads)
    logits_rep, rec_rep = record(model, np.stack([j["toks"] for j in jobs]))
    out["induction"] = induction.tolist()
    out["prefix"] = ME.prefix_scores(model, np.random.default_rng(77))
    out["newest"], out["bag"], out["profiles"] = _attention(rec, X, Q, seqs, n_layers, n_heads)
    lag_held = ME.LAG[seqs][1] if seqs != "shared" else "map0"
    newest_response = _newest_item_response(model, X, jobs, seqs, lag_held)
    out["kappa"], out["kappa_E"], out["kappa_E2"] = _knowing(model, seqs, X, jobs, rec, rec_rep, logits,
                                                             logits_rep, newest_response)
    out["n_jobs"] = len(jobs)
    return settings.round_floats(out, 8)
