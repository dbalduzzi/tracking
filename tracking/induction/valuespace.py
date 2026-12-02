"""Experiment 1 (induction heads), the centre measured through the value map, at every checkpoint: κ_E of
every head (Definition 3 in the head's own input space; knowing.py), the primary measure of how far a head's
centre tracks the trigger's continuation; the held value decoded from attention (measure.py's centre_h<h>,
weigh.py's dec_k) is kept beside it as the secondary measure.

Why. The decoded held value is the head's attention over the trigger's older continuations, renormalised,
read as a distribution over the tokens they carry. The cause changes those same tokens, so wherever a head
spreads its attention over them its decoded value moves with the cause by arithmetic, whatever its value
map passes. κ_E takes the head's centre as it is, the input whose value equals the held value, through the
value map, and compares its response with the input's (knowing.py's docstring; Figure 4, attention against
knowing, shows the two coming apart).

Per checkpoint of a run, on the test sequences and causes of measure.py (the same jobs, at the rule's lag for
the held value, measure.LAG), every head (l, h) of both layers:
  E    κ_E pooled over every job, and its coverage Σ‖P_E ∂_u x‖² / Σ‖∂_u x‖² (knowing.py's; the frame does
       not apply along the cause below a coverage of knowing.COVERAGE_MIN, and the centre then does not
       track);
  Ew   the same without the sites where the head attends wholly to the newest (a_τ > 0.999 before or after
       the change, weigh.WHOLLY_NEWEST: no held value), as Figure 6 counts;
  T    κ_E with the input's response taken at the newest continuation itself: ∂_u x = Σ_c R[c] u_τ(c), u_τ(c)
       the head's input at τ with its token set to c in the unchanged sequence (in place of the mean input
       over the test set's continuations carrying c). The pretrained models need this form, since each of
       their sequences writes the tokens in other words; on the small networks it checks that the two agree;
  V    a diagnostic: E's comparison made after the value map, in the head's value space,
       1 − Σ‖W_V(∂_u x̂ − ∂_u x)‖² / Σ‖W_V ∂_u x‖² (as pretrained/valuespace.py's 'kv');
  dec  κ of the decoded held value (measure.py's centre_h<h> for the second layer), and decw without the same
       sites (weigh.py's dec_k): the old numbers, recomputed as a check.
And the optimal held value's κ ('opt_centre'), the IH and the induction scores. `measure` returns it as one
dict, cached as exp1/valuespace.
"""

import numpy as np
import torch

from .. import frames, settings
from . import data as D
from . import knowing as K
from . import measure as ME
from .train import load
from .weigh import WHOLLY_NEWEST

VAL0, NV = ME.VAL0, ME.NV


def _probe_inputs(model, X, jobs, chosen):
    """For each chosen job: per layer, the head input at τ with the token there set to each value c that its
    expected response R moves (R[c] ≠ 0), in the unchanged sequence: {ji: {l: Σ_c R[c] u_τ(c)}}."""
    rows, owners = [], []
    for ji in chosen:
        j = jobs[ji]
        tau = j["cps"][-1]
        for c in np.flatnonzero(np.abs(j["Rc"]) > 0):
            x = X[j["b"]].copy()
            x[tau] = VAL0 + int(c)
            rows.append(x)
            owners.append((ji, int(c)))
    out = {ji: {} for ji in chosen}
    if not rows:
        return out
    for start in range(0, len(rows), 256):
        _, rec = K.record(model, np.stack(rows[start:start + 256]))
        for i, (ji, c) in enumerate(owners[start:start + 256]):
            tau = jobs[ji]["cps"][-1]
            for l in rec:
                u = jobs[ji]["Rc"][c] * rec[l]["u"][i, tau].numpy()
                out[ji][l] = out[ji][l] + u if l in out[ji] else u
    return out


def measure(cond, arch, seed, steps, step):
    """Every head's κ_E (and the decoded held value's κ) at checkpoint `step` of a run of `steps` updates."""
    model = load(cond, arch, seed, step)
    n_layers, n_heads = len(model.blocks), model.n_heads
    seqs, X, Q = ME.test_set(cond)
    logits, rec = K.record(model, X)
    induction = ME._induction_scores(rec, X, Q, n_layers, n_heads)
    out = dict(cond=cond, arch=arch, seed=seed, steps=steps, step=step, induction=induction.tolist(),
               ih=int(np.argmax(induction[n_layers - 1])), lag=ME.LAG[cond][1], heads={})
    jobs = ME.tracking_jobs(cond, seqs, np.random.default_rng([97531, seed, step, D.CONDS.index(cond)]))
    lag_held = ME.LAG[cond][1]
    chosen = [ji for ji, j in enumerate(jobs) if j["Rc"] is not None
              and str(j["lag"] if isinstance(j["lag"], str) else j["lag"] - 1) == str(lag_held)]
    out["n_jobs"] = len(chosen)
    if not chosen:
        return settings.round_floats(out, 8)
    _, rec_rep = K.record(model, np.stack([j["toks"] for j in jobs]))
    probes = _probe_inputs(model, X, jobs, chosen)
    means = {l: K.token_means(rec, X, l)[0] for l in range(n_layers)}
    W = {l: model.blocks[l].Wv.weight.detach().numpy() for l in range(n_layers)}
    PE = {(l, h): K.value_projector(W[l][h * model.dh:(h + 1) * model.dh])
          for l in range(n_layers) for h in range(n_heads)}
    pools = {}

    def add(name, *terms):
        """Add terms to one pooled sum."""
        entry = pools.setdefault(name, [0.0] * len(terms))
        for i, term in enumerate(terms):
            entry[i] += term

    dec = ME.KappaPool()
    for ji in chosen:
        j = jobs[ji]
        b, q, cps = j["b"], j["q"], j["cps"]
        tau = cps[-1]
        xb, xa = X[b], j["toks"]
        hist_b = [int(xb[t]) - VAL0 for t in cps[:-1]]
        hist_a = [int(xa[t]) - VAL0 for t in cps[:-1]]
        dec.add("opt_centre", "all", D.predictive(cond, hist_a) - D.predictive(cond, hist_b), j["Rc"])
        for l in range(n_layers):
            Ru = j["Rc"] @ means[l]
            Rt = probes[ji].get(l, np.zeros_like(Ru))  # zero where the cause does not move this item (R = 0)
            ub, ua = rec[l]["u"][b].numpy(), rec_rep[l]["u"][ji].numpy()
            for h in range(n_heads):
                ab, aa = rec[l]["a"][b, h, q].numpy(), rec_rep[l]["a"][ji, h, q].numpy()
                P = PE[(l, h)]
                dE = P @ (K._held_input(aa, ua, tau) - K._held_input(ab, ub, tau))
                PR, PT = P @ Ru, P @ Rt
                terms = (float(((dE - PR) ** 2).sum()), float((PR ** 2).sum()), float((Ru ** 2).sum()), 1)
                add(f"E_{l}.{h}", *terms)
                Wh = W[l][h * model.dh:(h + 1) * model.dh]
                dV, RV = Wh @ dE, Wh @ Ru
                add(f"V_{l}.{h}", float(((dV - RV) ** 2).sum()), float((RV ** 2).sum()), 1.0, 1)
                add(f"T_{l}.{h}", float(((dE - PT) ** 2).sum()), float((PT ** 2).sum()),
                    float((Rt ** 2).sum()), 1)
                decoded = (frames.decoded(aa, xa, cps[:-1], VAL0, NV) / max(1 - aa[tau], 1e-6)
                           - frames.decoded(ab, xb, cps[:-1], VAL0, NV) / max(1 - ab[tau], 1e-6))
                dec.add(f"dec_{l}.{h}", "all", decoded, j["Rc"])
                if float(rec[l]["a"][b, h, q, tau]) > WHOLLY_NEWEST or float(aa[tau]) > WHOLLY_NEWEST:
                    continue  # no held value: the head attends wholly to the newest (weigh.py)
                add(f"Ew_{l}.{h}", *terms)
                dec.add(f"decw_{l}.{h}", "all", decoded, j["Rc"])
    kappas = {name: lags["all"] for name, lags in dec.kappas().items()}

    def pooled(name):
        """κ_E, its coverage and the number of sites from one pooled sum; None where there are none."""
        v = pools.get(name)
        if v is None:
            return None
        return dict(k=1 - v[0] / v[1] if v[1] > 1e-12 else None, cov=v[1] / v[2] if v[2] > 0 else None,
                    n=int(v[3]))

    for l in range(n_layers):
        for h in range(n_heads):
            key = f"{l}.{h}"
            out["heads"][key] = dict(
                E=pooled(f"E_{key}"), Ew=pooled(f"Ew_{key}"), T=pooled(f"T_{key}"),
                V=(pooled(f"V_{key}") or {}).get("k"),
                dec=(kappas.get(f"dec_{key}") or {}).get("k"), decw=(kappas.get(f"decw_{key}") or {}).get("k"))
    out["opt_centre"] = (kappas.get("opt_centre") or {}).get("k")
    return settings.round_floats(out, 8)
