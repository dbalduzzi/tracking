"""Experiment 1 (induction heads): the measurements of one checkpoint, from N_TEST test sequences (gen.py:
data.py's distribution, with the causes kept).

Per head: the induction score (attention from a trigger to the continuations of its earlier
occurrences) and the prefix-matching score on repeated random tokens. The induction head (IH) is the
second-layer head with the highest induction score at that checkpoint. Per second-layer head:
  - its attention over the trigger's earlier continuations by age (1 = newest), renormalised among them,
    against the optimal linear coefficients;
  - the frame in occurrence time: the weight is a bias on the logit of the newest earlier continuation
    (occurrence τ); the gain a_new = a_τ, its leverage a_τ (1 − a_τ) and how often it is saturated;
  - copying through the value and output maps (the share of value tokens whose own logit is the
    largest, and its standardised size);
  - tracking (Definitions 1 and 3): a cause is changed (gen.py) and the sequence replayed; the input's
    expected response R comes from the generative model; the responses compared with it are
      out_h<h>     the head's prediction decoded from its attention, Σ_j a_j 1[x_j = v] over the
                   trigger's earlier continuations;
      centre_h<h>  the held value in occurrence time: the same over the older continuations, divided by
                   1 − a_τ, against the response of the newest continuation;
      dla_L<l>h<h> what the head writes: its direct logits on the value tokens (κ_s, one fitted scale);
    and for the network ('net', its probabilities over the value tokens) and the optimal predictor
    ('opt', and 'opt_centre' for the optimal held value).
At the final checkpoint also: ablations (a head's values set to zero) and the mixing lemma at the IH.
`measure` returns all of it as one dict, cached as exp1/measure; `lemma_over_training`, `spacing`,
`previous_token`, `baselines` and `linear_weights` are the experiment's other cached results.
"""

import numpy as np
import torch

from .. import frames, settings
from . import data as D
from . import gen as G
from .train import checkpoints, load

N_TEST = settings.by_mode(120, 24)
VAL0 = int(D.VALS[0])
NV = D.N_VALS
LAG = dict(stable=("map0", "map0"), noisy=("map0", "map0"), drift=("2", "1"), alternate=("map0", "map0"),
           antirep=("1", "1"), shuffled=(None, None), driftvar=("2", "1"), antirep3=("1", "1"))
"""The cause reported for each rule: (for the next continuation, for the held value). 'map0' is a change
of the value from the first occurrence on; a number is the lag in occurrences."""
MU_ZERO = 2  # the index of μ = 0 in lemma_check's mus (−4, −2, 0, 2, 4)
SATURATED = 0.02  # the gain a_τ counts as saturated closed below this (and open above 1 − this)
_OPTIMAL_COEFFICIENTS = {}  # the cached exp1/linear_weights, per rule


def linear_weights(cond):
    """The optimal linear coefficients by age for every number of earlier continuations n from 2 to 12
    (the cached result exp1/linear_weights)."""
    return {str(n): D.optimal_linear_coefficients(cond, n, np.random.default_rng([n, 5]), 20000).tolist()
            for n in range(2, 13)}


def optimal_coefficients(cond, n):
    """The optimal linear coefficients by age (1 = newest) over n earlier continuations, from the cache;
    None where not computed."""
    if cond not in _OPTIMAL_COEFFICIENTS:
        _OPTIMAL_COEFFICIENTS[cond] = settings.load("exp1/linear_weights", cond)
    coefficients = _OPTIMAL_COEFFICIENTS[cond].get(str(n))
    return None if coefficients is None else np.array(coefficients)


def test_set(cond, n=None):
    """The test sequences of a rule (always the same draw), their tokens (n, T) and their trigger queries
    (data.queries)."""
    rng = np.random.default_rng([2468, D.CONDS.index(cond)])
    seqs = [G.sequence(cond, rng) for _ in range(n or N_TEST)]
    X = np.stack([s["toks"] for s in seqs])
    return seqs, X, [D.queries(x) for x in X]


def prefix_scores(model, rng, n=40, B=64):
    """Per layer and head: the attention from the second occurrence of a token to the token after its
    first occurrence, on random tokens repeated once."""
    x = torch.as_tensor(rng.integers(0, D.VOCAB, (B, n)))
    x = torch.cat([x, x], 1)
    rec = {}
    with torch.no_grad():
        model(x, rec=rec)
    t = torch.arange(n + 1, 2 * n)
    return {str(l): r["a"][:, :, t, t - n + 1].mean((0, 2)).tolist() for l, r in rec.items()}


def ov_copy(model, l, h):
    """Copying through head (l, h)'s value and output maps: for each value token v, its direct logits
    W_U W_O W_V e_v on the value tokens (normalisations ignored); the share of v whose own logit is the
    largest, and the mean standardised own logit."""
    block, dh = model.blocks[l], model.dh
    E = model.emb.weight[VAL0:VAL0 + NV]
    Wv = block.Wv.weight[h * dh:(h + 1) * dh]
    Wo = block.Wo.weight[:, h * dh:(h + 1) * dh]
    logits = ((E @ Wv.T) @ Wo.T @ model.unemb.weight[VAL0:VAL0 + NV].T).numpy()
    top = float(np.mean(np.argmax(logits, 1) == np.arange(NV)))
    z = (np.diag(logits) - logits.mean(1)) / (logits.std(1) + 1e-12)
    return dict(top1=top, own_z=float(z.mean()))


def interventions(cond, seq, key, n, rng):
    """The causes changed for one query (trigger `key` at its occurrence n): a list of dicts with the
    replayed tokens and the input's expected responses, Rn for the next continuation (occurrence n) and
    Rc for the newest earlier one (occurrence n − 1)."""
    trigger = seq["st"][key]
    _, latents = G.conts(cond, trigger)
    if cond in ("stable", "noisy"):
        changed = [0]
    elif cond in ("drift", "driftvar"):
        changed = [n - 1, n - 2, n - 3]
    elif cond == "alternate":
        changed = [0, 1]
    elif cond in ("antirep", "antirep3"):
        changed = [n - 1, n - 2]
    else:
        changed = [n - 1]
    out = []
    for k in changed:
        if k < 0:
            continue
        old = latents[k]
        prev = latents[k - 1] if (cond in ("antirep", "antirep3") and k > 0) else None
        pool = trigger["triple"] if cond == "antirep3" else range(NV)
        choices = [v for v in pool if v != old and v != prev]
        if not choices:
            continue
        v = int(choices[int(rng.integers(len(choices)))])
        toks = G.intervened(seq, key, k, v)
        Rn = G.expected_response(cond, trigger, k, v, n) if n > k else None
        Rc = G.expected_response(cond, trigger, k, v, n - 1) if n - 1 > k else None
        lag = f"map{k}" if cond in ("stable", "noisy", "alternate") else n - k
        out.append(dict(k=k, lag=lag, toks=toks, Rn=Rn, Rc=Rc))
    return out


def tracking_jobs(cond, seqs, rng, offset=0):
    """One query per test sequence, at an occurrence with at least four earlier ones, and its causes: dicts
    with the sequence b, the trigger key, its occurrence n, the query position q, the earlier continuations'
    positions cps (oldest first; positions shifted by offset) and interventions' entries."""
    jobs = []
    for b, seq in enumerate(seqs):
        candidates = [(key, n) for key, trigger in seq["st"].items()
                      for n, o in enumerate(trigger["occ"]) if n >= 4]
        if not candidates:
            continue
        key, n = candidates[int(rng.integers(len(candidates)))]
        trigger = seq["st"][key]
        q = trigger["occ"][n]["kpos"] + offset
        cps = [trigger["occ"][i]["cpos"] + offset for i in range(n)]
        for intervention in interventions(cond, seq, key, n, rng):
            jobs.append(dict(b=b, key=key, n=n, q=q, cps=cps, **intervention))
    return jobs


class KappaPool:
    """Pairs (response, expected response R) collected per name and lag, then pooled into κ."""

    def __init__(self):
        self.pairs = {}

    def add(self, name, lag, response, R):
        """Add one pair (nothing where R is None)."""
        if R is not None:
            entry = self.pairs.setdefault(name, {}).setdefault(str(lag), ([], []))
            entry[0].append(response)
            entry[1].append(R)

    def kappas(self):
        """{name: {lag: frames.kappa(..., scaled=True)}}."""
        return {name: {lag: frames.kappa(np.array(v[0]), np.array(v[1]),
                                         scaled=True) for lag, v in lags.items()}
                for name, lags in self.pairs.items()}


def measure(cond, arch, seed, steps, step):
    """Every measurement of checkpoint `step` of a run of `steps` updates (at the last checkpoint also the
    ablations and the mixing lemma at the IH)."""
    final = step == steps
    model = load(cond, arch, seed, step)
    n_layers, n_heads = len(model.blocks), model.n_heads
    last = n_layers - 1
    seqs, X, Q = test_set(cond)
    rec = {}
    with torch.no_grad():
        logits = model(torch.as_tensor(X), rec=rec)
    induction = _induction_scores(rec, X, Q, n_layers, n_heads)
    ih = int(np.argmax(induction[last]))
    out = dict(cond=cond, arch=arch, seed=seed, step=step, induction=induction.tolist(), ih=ih,
               prefix=prefix_scores(model, np.random.default_rng(77)),
               ov={str(h): ov_copy(model, last, h) for h in range(n_heads)})
    out["nll_net"], out["nll_opt"] = _losses(cond, logits, X, Q)
    out["heads"] = {str(h): _head_by_age(cond, rec[last]["a"], X, Q, h) for h in range(n_heads)}
    jobs = tracking_jobs(cond, seqs, np.random.default_rng([97531, seed, step, D.CONDS.index(cond)]))
    if jobs:
        X_replayed = np.stack([j["toks"] for j in jobs])
        out["kappa"] = _tracking(cond, model, X, rec, logits, X_replayed, jobs)
        if final:
            out["ablation"] = ablations(model, X, X_replayed, jobs)
    out["n_jobs"] = len(jobs)
    if final:
        out["lemma"] = lemma_check(model, X, Q, last, ih)
    return settings.round_floats(out, 8)


def _induction_scores(rec, X, Q, n_layers, n_heads):
    """Per layer and head (n_layers, n_heads): the attention from a trigger to the continuations of its
    earlier occurrences, summed over them, averaged over the queries that have any."""
    induction = np.zeros((n_layers, n_heads))
    n_queries = 0
    for b in range(len(X)):
        for q, k, cps in Q[b]:
            if cps:
                n_queries += 1
                for l in range(n_layers):
                    induction[l] += rec[l]["a"][b, :, q, cps].sum(-1).numpy()
    induction /= max(n_queries, 1)
    return induction


def _losses(cond, logits, X, Q):
    """The network's and the optimal predictor's mean loss on the continuation at every trigger query."""
    logprobs = logits[:, :-1].log_softmax(-1)
    nll_net, nll_opt = [], []
    for b in range(len(X)):
        for q, k, cps in Q[b]:
            hist = [int(X[b, pos]) - VAL0 for pos in cps]
            nxt = int(X[b, q + 1]) - VAL0
            nll_net.append(-float(logprobs[b, q, nxt + VAL0]))
            nll_opt.append(-float(np.log(D.predictive(cond, hist)[nxt])))
    return float(np.mean(nll_net)), float(np.mean(nll_opt))


def _head_by_age(cond, att, X, Q, h):
    """One last-layer head (att its layer's attention): its gain a_τ (mean, saturation, leverage) and its
    attention by age over n earlier continuations against the optimal coefficients ('profiles')."""
    by_n, gains = {}, []
    for b in range(len(X)):
        for q, k, cps in Q[b]:
            if len(cps) < 2:
                continue
            by_age = att[b, h, q, cps].numpy()[::-1]
            by_n.setdefault(len(cps), []).append(by_age / max(by_age.sum(), 1e-12))
            gains.append(float(att[b, h, q, cps[-1]]))
    rows = []
    for n, v in sorted(by_n.items()):
        if len(v) >= 5 and n <= 12:
            optimal = optimal_coefficients(cond, n)
            rows.append(dict(n=n, head=np.mean(v, 0).tolist(),
                             opt=None if optimal is None else optimal.tolist(),
                             count=len(v)))
    gains = np.array(gains)
    return dict(a_new_mean=float(gains.mean()), sat_closed=float(np.mean(gains < SATURATED)),
                sat_open=float(np.mean(gains > 1 - SATURATED)), lev_mean=float(np.mean(gains * (1 - gains))),
                profiles=rows)


def _tracking(cond, model, X, rec, logits, X_replayed, jobs):
    """κ of every response named in the module docstring, per cause, from the test sequences (X, rec,
    logits) and their replays with a cause changed (X_replayed, one per job)."""
    n_layers, n_heads = len(model.blocks), model.n_heads
    last = n_layers - 1
    rec_replayed = {}
    with torch.no_grad():
        logits_replayed = model(torch.as_tensor(X_replayed), rec=rec_replayed)
    probs_before = logits[:, :, VAL0:VAL0 + NV].softmax(-1)
    probs_after = logits_replayed[:, :, VAL0:VAL0 + NV].softmax(-1)
    pool = KappaPool()
    for ji, j in enumerate(jobs):
        b, q, cps = j["b"], j["q"], j["cps"]
        x_before, x_after = X[b], j["toks"]
        hist_before = [int(x_before[pos]) - VAL0 for pos in cps]
        hist_after = [int(x_after[pos]) - VAL0 for pos in cps]
        lag_next = j["lag"]
        lag_held = lag_next if isinstance(lag_next, str) else lag_next - 1
        if j["Rn"] is not None:
            pool.add("net", lag_next, (probs_after[ji, q] - probs_before[b, q]).numpy(), j["Rn"])
            total = np.zeros(NV)
            for l in range(n_layers):
                for h in range(n_heads):
                    out_before, out_after = rec[l]["o"][b, h, q], rec_replayed[l]["o"][ji, h, q]
                    writes_before = model.head_out_to_logits(l, h, out_before)[VAL0:VAL0 + NV].numpy()
                    writes_after = model.head_out_to_logits(l, h, out_after)[VAL0:VAL0 + NV].numpy()
                    change = (writes_after - writes_before) - (writes_after - writes_before).mean()
                    total += change
                    pool.add(f"dla_L{l}h{h}", lag_next, change, j["Rn"])
            pool.add("dla_all", lag_next, total, j["Rn"])
            pool.add("opt", lag_next, D.predictive(cond, hist_after) - D.predictive(cond, hist_before),
                     j["Rn"])
        if j["Rc"] is not None:
            pool.add("opt_centre", lag_held,
                     D.predictive(cond, hist_after[:-1]) - D.predictive(cond, hist_before[:-1]), j["Rc"])
        for h in range(n_heads):
            att_before, att_after = rec[last]["a"][b, h, q].numpy(), rec_replayed[last]["a"][ji, h, q].numpy()
            if j["Rn"] is not None:
                change = (frames.decoded(att_after, x_after, cps, VAL0, NV)
                          - frames.decoded(att_before, x_before, cps, VAL0, NV))
                pool.add(f"out_h{h}", lag_next, change, j["Rn"])
            if j["Rc"] is not None:
                held_before = (frames.decoded(att_before, x_before, cps[:-1], VAL0, NV)
                               / max(1 - att_before[cps[-1]], 1e-6))
                held_after = (frames.decoded(att_after, x_after, cps[:-1], VAL0, NV)
                              / max(1 - att_after[cps[-1]], 1e-6))
                pool.add(f"centre_h{h}", lag_held, held_after - held_before, j["Rc"])
    return pool.kappas()


def ablations(model, X, X_replayed, jobs):
    """The network's κ with the values of one head, or of a layer's heads, set to zero."""
    n_layers, n_heads = len(model.blocks), model.n_heads
    specs = {f"L{l}h{h}": {l: [h]} for l in range(n_layers) for h in range(n_heads)}
    specs.update({f"L{l}all": {l: list(range(n_heads))} for l in range(n_layers)})
    out = {}
    for name, spec in specs.items():
        def zero(heads):
            """A value patch that sets those heads' values to zero."""
            def patch(v):
                v = v.clone()
                v[:, heads] = 0.0
                return v
            return patch

        vpatch = {l: zero(heads) for l, heads in spec.items()}
        with torch.no_grad():
            probs_before = model(torch.as_tensor(X), vpatch=vpatch)[:, :, VAL0:VAL0 + NV].softmax(-1)
            probs_after = model(torch.as_tensor(X_replayed), vpatch=vpatch)[:, :, VAL0:VAL0 + NV].softmax(-1)
        pairs = {}
        for ji, j in enumerate(jobs):
            if j["Rn"] is not None:
                entry = pairs.setdefault(str(j["lag"]), ([], []))
                entry[0].append((probs_after[ji, j["q"]] - probs_before[j["b"], j["q"]]).numpy())
                entry[1].append(j["Rn"])
        out[name] = {lag: frames.kappa(np.array(v[0]), np.array(v[1]),
                                       scaled=True) for lag, v in pairs.items()}
    return out


def lemma_check(model, X, Q, l, h):
    """The mixing lemma at head (l, h), one query per sequence with at least two earlier continuations:
    a bias μ on the logit of the newest earlier continuation; the head's output against H + a(μ)(v − H),
    H taken at μ = 0; then the value there set to H, after which the output should not move with μ."""
    picks = []
    for b in range(len(X)):
        candidates = [(q, cps) for q, k, cps in Q[b] if len(cps) >= 2]
        if candidates:
            q, cps = candidates[len(candidates) // 2]
            picks.append((b, q, cps[-1]))
    x = torch.as_tensor(X[[pick[0] for pick in picks]])
    B, T = x.shape
    mus = (-4.0, -2.0, 0.0, 2.0, 4.0)

    def run(mu, vfix=None):
        """The head's output, gain and value at the picked queries, under bias mu (and the value set to
        vfix)."""
        bias = torch.zeros(B, T, T)
        for row, (b, q, c) in enumerate(picks):
            bias[row, q, c] = mu
        vpatch = None
        if vfix is not None:
            def patch(v):
                v = v.clone()
                for row, (b, q, c) in enumerate(picks):
                    v[row, h, c] = vfix[row]
                return v
            vpatch = {l: patch}
        rec = {}
        with torch.no_grad():
            model(x, rec=rec, bias={(l, h): bias}, vpatch=vpatch)
        layer = rec[l]
        o = torch.stack([layer["o"][i, h, q] for i, (b, q, c) in enumerate(picks)])
        a = torch.tensor([float(layer["a"][i, h, q, c]) for i, (b, q, c) in enumerate(picks)])
        v = torch.stack([layer["v"][i, h, c] for i, (b, q, c) in enumerate(picks)])
        return o, a, v

    o0, a0, v0 = run(0.0)
    held = frames.held_value(o0, a0, v0, eps=1e-6)
    o_fixed0, _, _ = run(0.0, vfix=held)
    deviations, moves, fixed_moves, gains = [], [], [], []
    for mu in mus:
        o, a, v = run(mu)
        deviations.append(float(frames.mixing_deviation(o, a, v, held, o0).max()))
        moves.append(float(((o - o0).norm(dim=1) / o0.norm(dim=1).clamp_min(1e-9)).median()))
        gains.append(float(a.median()))
        o_fixed, _, _ = run(mu, vfix=held)
        fixed_moves.append(float(((o_fixed - o_fixed0).norm(dim=1)
                                  / o_fixed0.norm(dim=1).clamp_min(1e-9)).max()))
    return dict(mus=mus, max_rel_dev_from_form=max(deviations), median_rel_move=moves,
                max_rel_move_with_v_at_centre=fixed_moves, a_median=gains, n=len(picks))


def lemma_over_training(cond, arch, seed, steps):
    """The mixing lemma at every checkpoint, the untrained one included, for every last-layer head."""
    seqs, X, Q = test_set(cond)
    out = dict(cond=cond, arch=arch, seed=seed, per_step={})
    for step in checkpoints(steps):
        model = load(cond, arch, seed, step)
        out["per_step"][str(step)] = dict(
            heads={str(h): lemma_check(model, X, Q, len(model.blocks) - 1, h) for h in range(model.n_heads)})
    return settings.round_floats(out, 10)


def spacing(cond, arch, seed, step):
    """The test of the gain's clock: the IH's attention by age (four earlier continuations), renormalised,
    on test sequences of the drifting rule with 2, 6 and 12 active triggers, which recur about every 5,
    13 and 18 tokens. A head that discounts in occurrence time gives the same coefficients in each."""
    model = load(cond, arch, seed, step)
    out = {}
    for n_active in (2, 6, 12):
        rng = np.random.default_rng([1357, n_active])
        old = D.N_ACTIVE
        D.N_ACTIVE = n_active
        try:
            X = np.stack([G.sequence("drift", rng)["toks"] for _ in range(N_TEST)])
        finally:
            D.N_ACTIVE = old
        rec = {}
        with torch.no_grad():
            model(torch.as_tensor(X), rec=rec)
        att = rec[len(model.blocks) - 1]["a"]
        by_age, gaps = {h: [] for h in range(model.n_heads)}, []
        for b in range(len(X)):
            for q, k, cps in D.queries(X[b]):
                if len(cps) == 4:
                    gaps.append((cps[-1] - cps[0]) / 3)
                    for h in range(model.n_heads):
                        coefficients = att[b, h, q, cps].numpy()[::-1]
                        by_age[h].append(coefficients / max(coefficients.sum(), 1e-12))
        out[str(n_active)] = dict(mean_gap_tokens=float(np.mean(gaps)), n=len(gaps),
                                  heads={str(h): np.mean(v, 0).tolist() for h, v in by_age.items()},
                                  opt=(lambda c: (c / c.sum()).tolist())(optimal_coefficients("drift", 4)))
    return settings.round_floats(out, 8)


def previous_token(cond, arch, seed, step):
    """Each first-layer head's previous-token score: its attention from each position to the one before,
    averaged over the test sequences' positions."""
    model = load(cond, arch, seed, step)
    _, X, _ = test_set(cond)
    rec = {}
    with torch.no_grad():
        model(torch.as_tensor(X), rec=rec)
    t = torch.arange(1, X.shape[1])
    return dict(prev_token=rec[0]["a"][:, :, t, t - 1].mean((0, 2)).tolist())


def baselines(cond):
    """The test loss of simple predictors of a trigger's next continuation, against the optimum, over every
    trigger position (uniform where there is no earlier continuation): uniform; the average of its
    earlier continuations (0.9 times their frequencies plus 0.1 uniform); its newest continuation (0.9 on
    it plus 0.1 uniform)."""
    _, X, Q = test_set(cond)
    uniform = np.full(NV, 1.0 / NV)
    nll = dict(uniform=[], average=[], newest=[], optimal=[])
    for b in range(len(X)):
        for q, k, cps in Q[b]:
            hist = [int(X[b, pos]) - VAL0 for pos in cps]
            nxt = int(X[b, q + 1]) - VAL0
            if hist:
                freq = np.bincount(hist, minlength=NV) / len(hist)
                new = np.zeros(NV)
                new[hist[-1]] = 1.0
                average, newest = 0.9 * freq + 0.1 * uniform, 0.9 * new + 0.1 * uniform
            else:
                average = newest = uniform
            for name, probs in (("uniform", uniform), ("average", average), ("newest", newest),
                                ("optimal", D.predictive(cond, hist))):
                nll[name].append(-np.log(probs[nxt]))
    return {k: float(np.mean(v)) for k, v in nll.items()}
