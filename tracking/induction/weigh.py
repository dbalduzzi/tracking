"""Experiment 1 (induction heads), weighing or selecting (Figure 6; Appendix C): every head classed from its
attention alone (frames.site_class), then its held value's tracking measured two ways.

Sites: a trigger's occurrences with at least two earlier ones; the items are its earlier continuations.
Units: (run, checkpoint, layer, head) at four checkpoints: untrained; mid-plateau (the middle of the
checkpoints from step 100 whose induction score is below 0.3, before the first with at least 0.5); the
first with an induction score of at least 0.5 (just after the phase change); and the last. Runs with no
phase change: step 0, step 1000 and the last.
Tracking of the trigger's cause, at the rule's lag for the held value (measure.LAG):
  (a) through the output map: the held value H = (o − a_τ v_τ) / (1 − a_τ) in the head's value space,
      mapped to logits over the value tokens by its output map and the unembedding, centred; κ_s with
      the fitted scale required to be positive (else it counts as not tracking);
  (b) decoded from attention: as measure.py's centre_h<h>, raw κ.
Also (a) summed over the heads of each class, and over each layer. `classify` returns one run's units
(cached as exp1/weigh).
"""

import numpy as np
import torch

from .. import frames, settings
from . import data as D
from .measure import LAG, NV, VAL0, ov_copy, test_set, tracking_jobs
from .train import checkpoints, load

PHASE_SCORE = 0.5  # the phase change: the first checkpoint with an induction score at least this
PLATEAU_SCORE = 0.3  # plateau checkpoints (from step 100, before the phase change) score below this
PLATEAU_FROM = 100
WHOLLY_NEWEST = 0.999  # a head with this much attention on the newest holds nothing else: no held value


def picks(cond, arch, seed, steps):
    """The four checkpoints of a run, from its induction-head scores; and those scores by checkpoint."""
    all_steps = checkpoints(steps)
    scores = {}
    for step in all_steps:
        m = settings.load("exp1/measure", cond, arch, seed, steps, step)
        scores[step] = m["induction"][-1][m["ih"]]
    phase = next((step for step in all_steps if scores[step] >= PHASE_SCORE), None)
    if phase is not None:
        plateau = [step for step in all_steps
                   if PLATEAU_FROM <= step < phase and scores[step] < PLATEAU_SCORE]
        return dict(untrained=0, plateau=plateau[len(plateau) // 2] if plateau else None, after=phase,
                    final=all_steps[-1]), scores
    middle = 1000 if 1000 in all_steps else all_steps[len(all_steps) // 2]
    return dict(untrained=0, plateau=middle, after=None, final=all_steps[-1]), scores


def classify(cond, arch, seed, steps):
    """Every head of a run at its four checkpoints: its class and its held value's tracking."""
    chosen, scores = picks(cond, arch, seed, steps)
    seqs, X, Q = test_set(cond)
    lag = LAG[cond][1]
    res = dict(cond=cond, arch=arch, seed=seed, picks=chosen, scores={str(k): v for k, v in scores.items()},
               units={})
    for tag, step in chosen.items():
        if step is None:
            continue
        model = load(cond, arch, seed, step)
        n_layers, n_heads = len(model.blocks), model.n_heads
        rec = {}
        with torch.no_grad():
            model(torch.as_tensor(X), rec=rec)
        classes = {}
        for l in range(n_layers):
            for h in range(n_heads):
                sites = [frames.site_class(rec[l]["a"][b, h, q, cps].numpy())
                         for b in range(len(X)) for q, k, cps in Q[b] if len(cps) >= 2]
                classes[(l, h)] = frames.head_class(sites)
        jobs = tracking_jobs(cond, seqs, np.random.default_rng([97531, seed, step, D.CONDS.index(cond)]))
        per_head, per_layer, per_class = {}, {}, {}
        if jobs and cond != "shuffled":
            per_head, per_layer, per_class = _held_value_responses(model, X, rec, jobs, classes)
        for (l, h), head_class in classes.items():
            unit = dict(tag=tag, step=step, l=l, h=h, **head_class, lag_main=lag,
                        ov_copy=ov_copy(model, l, h))
            for unit_lag, entry in per_head.get((l, h), {}).items():
                through_output = frames.kappa(np.concatenate(entry["ov"]), np.concatenate(entry["R"]),
                                              scaled=True)
                decoded = frames.kappa(np.concatenate(entry["dec"]), np.concatenate(entry["R"]))
                unit.setdefault("kappa", {})[unit_lag] = dict(
                    ov_ks=None if through_output is None else through_output["ks"],
                    ov_s=None if through_output is None else through_output["s"], dec_k=decoded,
                    n=len(entry["R"]))
            res["units"][f"{tag}_L{l}h{h}"] = unit

        res.setdefault("layer_ov", {})[tag] = {
            str(l): v for l in range(n_layers)
            if (v := _summed([x for (layer, _), x in per_layer.items() if layer == l], lag)) is not None}
        n_in_class = {group: sum(1 for c in classes.values() if c["weighs"] == (group == "weigh"))
                      for group in ("weigh", "select")}
        res.setdefault("class_ov", {})[tag] = {
            group: v for group in ("weigh", "select")
            if (v := _summed([x for (g, _), x in per_class.items() if g == group], lag,
                             n_in_class[group])) is not None}
    return settings.round_floats(res, 8)


def _held_value_responses(model, X, rec, jobs, classes):
    """Each head's held value's response to each job's cause, at the newest earlier continuation: through
    its output map ('ov') and decoded from attention ('dec'), with the input's response R, per head and lag;
    and the responses through the output maps summed per (layer, job) and per (class, job)."""
    n_layers, n_heads = len(model.blocks), model.n_heads
    X_replayed = np.stack([j["toks"] for j in jobs])
    rec_replayed = {}
    with torch.no_grad():
        model(torch.as_tensor(X_replayed), rec=rec_replayed)
    per_head, per_layer, per_class = {}, {}, {}
    for ji, j in enumerate(jobs):
        if j["Rc"] is None:
            continue
        lag_held = j["lag"] if isinstance(j["lag"], str) else str(j["lag"] - 1)
        b, q, cps = j["b"], j["q"], j["cps"]
        for l in range(n_layers):
            for h in range(n_heads):
                gain_before = float(rec[l]["a"][b, h, q, cps[-1]])
                gain_after = float(rec_replayed[l]["a"][ji, h, q, cps[-1]])
                if gain_before > WHOLLY_NEWEST or gain_after > WHOLLY_NEWEST:
                    continue  # no held value: the head attends wholly to the newest
                held_before = ((rec[l]["o"][b, h, q] - gain_before * rec[l]["v"][b, h, cps[-1]])
                               / (1 - gain_before))
                held_after = ((rec_replayed[l]["o"][ji, h, q]
                               - gain_after * rec_replayed[l]["v"][ji, h, cps[-1]]) / (1 - gain_after))
                writes_before = model.head_out_to_logits(l, h, held_before)[VAL0:VAL0 + NV].numpy()
                writes_after = model.head_out_to_logits(l, h, held_after)[VAL0:VAL0 + NV].numpy()
                writes_change = (writes_after - writes_before) - (writes_after - writes_before).mean()
                att_before, att_after = rec[l]["a"][b, h, q].numpy(), rec_replayed[l]["a"][ji, h, q].numpy()
                decoded_before = (frames.decoded(att_before, X[b], cps[:-1], VAL0, NV)
                                  / max(1 - gain_before, 1e-6))
                decoded_after = frames.decoded(att_after, j["toks"], cps[:-1], VAL0,
                                               NV) / max(1 - gain_after, 1e-6)
                entry = per_head.setdefault((l, h), {}).setdefault(lag_held, dict(ov=[], dec=[], R=[]))
                entry["ov"].append(writes_change)
                entry["dec"].append(decoded_after - decoded_before)
                entry["R"].append(j["Rc"])
                layer_entry = per_layer.setdefault((l, ji), dict(dd=np.zeros(NV), R=j["Rc"], lag=lag_held))
                layer_entry["dd"] += writes_change
                group = "weigh" if classes[(l, h)]["weighs"] else "select"
                class_entry = per_class.setdefault((group, ji),
                                                   dict(dd=np.zeros(NV), R=j["Rc"], lag=lag_held))
                class_entry["dd"] += writes_change
    return per_head, per_layer, per_class


def _summed(items, lag, n_heads=None):
    """κ_s of responses summed over heads (per_layer's or per_class's items) at the rule's lag; None if
    there are none."""
    changes = [v["dd"] for v in items if v["lag"] == str(lag)]
    Rs = [v["R"] for v in items if v["lag"] == str(lag)]
    if not changes:
        return None
    kappa = frames.kappa(np.concatenate(changes), np.concatenate(Rs), scaled=True)
    out = dict(ov_ks=kappa["ks"] if kappa else None, ov_s=kappa["s"] if kappa else None, n=len(Rs))
    return out if n_heads is None else dict(out, n_heads=n_heads)
