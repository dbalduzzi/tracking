"""Experiment 1 (induction heads): the test sequences with their causes kept, so that a cause can be changed
and the rest of the sequence replayed (the distribution is data.py's; the random draws are organised per
occurrence).

A cause is a change of a trigger's latent from one of its occurrences on:
  stable, noisy   the value m(A) from occurrence k on;
  drift           the value from occurrence k up to the next resampling;
  alternate       the value of occurrence k's phase, from k on;
  antirep3        the continuation at occurrence k itself (the process's state); the later ones are
                  replayed from their own draws given the new state.
`expected_response` is the change of the expected one-hot of a later occurrence's continuation, the
input's response to the cause (∂_u x_t in Definitions 1 and 3; the code's R), from the generative model.
"""

import numpy as np

from . import data as D

NV = D.N_VALS


def sequence(cond, rng, T=D.T):
    """One test sequence: dict(cond, toks (T,), st), st holding per trigger its latent (m, pair, start,
    triple) and its occurrences 'occ', each with the positions of the trigger (kpos) and its continuation
    (cpos) and the random draws that decide the continuation (resample, newm, flag, rnd, u)."""
    na = int(rng.integers(2, 13)) if cond == "driftvar" else D.N_ACTIVE
    keys = rng.choice(D.N_KEYS, na, replace=False)
    state = {}
    for key in keys:
        a, b = rng.choice(NV, 2, replace=False)
        state[int(key)] = dict(m=int(rng.integers(NV)), pair=(int(a), int(b)), start=int(rng.integers(2)),
                               occ=[])
        if cond == "antirep3":
            state[int(key)]["triple"] = sorted(int(v) for v in rng.choice(NV, 3, replace=False))
    toks = []
    while len(toks) < T:
        if rng.random() < D.P_PAIR:
            key = int(keys[rng.integers(na)])
            j = len(state[key]["occ"])
            state[key]["occ"].append(dict(kpos=len(toks), cpos=len(toks) + 1,
                                          resample=bool(j > 0 and rng.random() < D.H_DRIFT),
                                          newm=int(rng.integers(NV)), flag=bool(rng.random() < D.P_TRUE),
                                          rnd=int(rng.integers(NV)), u=float(rng.random())))
            toks += [int(D.KEYS[key]), -1]
        else:
            toks.append(int(D.FILLS[rng.integers(D.N_FILL)]))
    toks = toks[:T]
    for key in state:
        state[key]["occ"] = [o for o in state[key]["occ"] if o["kpos"] < T]
    seq = dict(cond=cond, toks=np.array(toks), st=state)
    fill(seq)
    return seq


def conts(cond, trigger, override=None):
    """The continuations (value indices) and latents of one trigger's occurrences (trigger: its entry of a
    sequence's st); override = (k, v) changes the cause at occurrence k to v."""
    if cond == "driftvar":
        cond = "drift"
    occ = trigger["occ"]
    out, latents = [], []
    m = trigger["m"]
    pair = list(trigger["pair"])
    prev = None
    for j, o in enumerate(occ):
        if cond == "drift" and j > 0 and o["resample"]:
            m = o["newm"]
        if override is not None and j == override[0]:
            if cond in ("stable", "noisy", "drift"):
                m = override[1]
            elif cond == "alternate":
                pair[(j + trigger["start"]) % 2] = override[1]
        if cond == "stable":
            value = m
            latent = m
        elif cond == "noisy" or cond == "drift":
            value = m if o["flag"] else o["rnd"]
            latent = m
        elif cond == "alternate":
            value = pair[(j + trigger["start"]) % 2]
            latent = value
        elif cond == "antirep3":
            allowed = [v for v in trigger["triple"] if v != prev]
            value = allowed[int(o["u"] * len(allowed))]
            if override is not None and j == override[0]:
                value = override[1]
            latent = value
        elif cond == "antirep":
            allowed = [v for v in range(NV) if v != prev]
            value = allowed[int(o["u"] * len(allowed))]
            if override is not None and j == override[0]:
                value = override[1]
            latent = value
        elif cond == "shuffled":
            value = o["rnd"]
            latent = None
        else:
            raise ValueError(cond)
        out.append(value)
        latents.append(latent)
        prev = value
    return out, latents


def fill(seq, key=None, override=None):
    """Write the continuations into seq['toks'] (every trigger's, or one trigger's with an override);
    returns the tokens."""
    toks = seq["toks"]
    for k, trigger in seq["st"].items():
        trigger_override = override if k == key else None
        values, _ = conts(seq["cond"], trigger, trigger_override)
        for o, value in zip(trigger["occ"], values):
            if o["cpos"] < len(toks):
                toks[o["cpos"]] = int(D.VALS[value])
    return toks


def intervened(seq, key, k, v):
    """A copy of the sequence's tokens with the trigger's cause at occurrence k changed to v."""
    replayed = dict(cond=seq["cond"], toks=seq["toks"].copy(), st=seq["st"])
    return fill(replayed, key, (k, v))


def expected_response(cond, trigger, k, v, j):
    """The change of E[one-hot(continuation at occurrence j)] made by changing the trigger's cause at
    occurrence k to v (j > k), from the generative model; None where it is not defined here (antirep
    beyond one step)."""
    if cond == "driftvar":
        cond = "drift"
    _, latents = conts(cond, trigger)
    R = np.zeros(NV)
    if cond in ("stable", "noisy", "drift"):
        old = latents[k]
        if old == v:
            return R
        p_true = 1.0 if cond == "stable" else D.P_TRUE
        keep = (1 - D.H_DRIFT) ** (j - k) if cond == "drift" else 1.0
        R[v] += p_true * keep
        R[old] -= p_true * keep
    elif cond == "alternate":
        if (j - k) % 2 == 0:
            old = latents[k]
            R[v] += 1
            R[old] -= 1
    elif cond == "antirep":
        if j != k + 1:
            return None
        old = latents[k]
        R[old] += 1.0 / (NV - 1)
        R[v] -= 1.0 / (NV - 1)
    elif cond == "antirep3":
        if j != k + 1:
            return None
        old = latents[k]
        R[old] += 0.5
        R[v] -= 0.5
    elif cond == "shuffled":
        pass
    return R
