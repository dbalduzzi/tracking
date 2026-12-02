"""The quantities every experiment measures: tracking (κ, Definitions 1 and 3), an attention head's held value
and its centre in closed form, the mixing lemma's check, the held value decoded from attention, and the rule
that classes a head as weighing or selecting (Experiments 1 and 4, Figure 6; Appendix C).

The mixing lemma. With a bias μ on the logit from a query to token j, an attention head's output at the
query is

    o(μ) = H + a_j(μ) (v_j − H),      H = (o − a_j v_j) / (1 − a_j),

where H, the held value, is the average of the other tokens' values under the head's attention
renormalised without j. A change of μ moves only a_j, so at an input whose value v_j equals H nothing
downstream moves with μ: the head has a built-in frame for every query and token, its intrinsic prediction
the input at which v_j = H (its centre), its weight the logit. This is an identity of softmax, there at
initialisation as after training, except where a_j saturates at 0 or 1.
"""

import contextlib

import numpy as np


def kappa(E, R, scaled=False):
    """Tracking: κ = 1 − Σ‖E − R‖² / Σ‖R‖², pooled over the rows given.

    E is the response of a prediction (or of a held value) to the cause u, ∂_u p_t (∂_u x̂_t), R the input's
    expected response to it, ∂_u x_t (Definition 1 with the prediction, Definition 3 with the intrinsic
    prediction). κ = 1 when the
    prediction moves as the input does, 0 when it does not move. With scaled=True it also returns κ_s,
    the same after one fitted scale s (for predictions in other units than the input, such as logits),
    and s. None where R is zero.
    """
    E, R = np.asarray(E, float), np.asarray(R, float)
    den = (R * R).sum()
    if den <= 1e-12:
        return None
    k = float(1 - ((E - R) ** 2).sum() / den)
    if not scaled:
        return k
    scale = float((E * R).sum() / max((E * E).sum(), 1e-30))
    ks = float(1 - ((scale * E - R) ** 2).sum() / den)
    return dict(k=k, ks=ks, s=scale, n=int(len(R)))


def held_value(o, a_j, v_j, eps=1e-12):
    """The held value H = (o − a_j v_j) / (1 − a_j) of a head's outputs o (rows, head dimension last), for
    token j with attention a_j (one per row) and value v_j. Undefined where a_j = 1: the head then
    attends wholly to j and holds nothing else."""
    gain = a_j[:, None]
    return (o - gain * v_j) / (1 - gain).clamp_min(eps)


def mixing_deviation(o, a_j, v_j, H, ref):
    """The deviation ‖o − (H + a_j (v_j − H))‖ / ‖ref‖, row by row, for outputs o under a bias, H the held
    value at no bias and ref the head's output without the bias: zero, to rounding, for every attention
    head (the mixing lemma)."""
    mixed = H + a_j[:, None] * (v_j - H)
    return (o - mixed).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-9)


def decoded(a_row, tokens, positions, offset, n_values):
    """A distribution over n_values tokens decoded from a head's attention: Σ_p a_p 1[tokens_p = v] over the
    positions given, the value v being tokens_p − offset. With the positions a trigger's older
    continuations, divided by 1 − a_τ (the attention on the newest) it is the held value in occurrence
    time, decoded."""
    dist = np.zeros(n_values)
    for pos in positions:
        v = int(tokens[pos]) - offset
        if 0 <= v < n_values:
            dist[v] += float(a_row[pos])
    return dist


@contextlib.contextmanager
def jacframe_steps(**steps):
    """jacframe.frame's step counts (such as CENTRE_STEPS=40, ZERO_STEPS=40) set inside the block and restored
    after it: Experiments 2, 3, 7 extend the Gauss-Newton steps so that distant centres are reached."""
    from jacframe import frame as jframe

    old = {k: getattr(jframe, k) for k in steps}
    for k, v in steps.items():
        setattr(jframe, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(jframe, k, v)


# Weighing or selecting, from attention alone (fixed before any centre was measured; Appendix C, "Weighing
# and selecting").
WEIGH_MIN = 0.05  # an item counts if its attention is at least this
WEIGH_MAX = 0.9  # no item may have more (saturated: the head selects it)
WEIGH_MASS = 0.5  # the items together must have at least this much of the attention


def site_class(a_items):
    """'weigh' if the head spreads its attention over several items about the query's quantity (at least
    two with ≥ 0.05, none above 0.9, together ≥ 0.5); otherwise how it selects: 'concentrated' (one
    item above 0.9), 'elsewhere' (the items below half the attention) or 'single' (only one item with
    ≥ 0.05)."""
    att = np.asarray(a_items, float)
    mass, top, big = float(att.sum()), float(att.max()), int((att >= WEIGH_MIN).sum())
    if big >= 2 and top <= WEIGH_MAX and mass >= WEIGH_MASS:
        return "weigh"
    if top > WEIGH_MAX:
        return "concentrated"
    if mass < WEIGH_MASS:
        return "elsewhere"
    return "single"


def head_class(site_classes):
    """A head's shares of its sites by class (site_class's), its number of sites, and whether it weighs: it
    weighs if it weighs at a majority of its sites."""
    n = max(len(site_classes), 1)
    shares = {c: sum(s == c for s in site_classes) / n
              for c in ("weigh", "concentrated", "elsewhere", "single")}
    return dict(share_weigh=shares["weigh"], concentrated=shares["concentrated"],
                elsewhere=shares["elsewhere"],
                single=shares["single"], n_sites=len(site_classes), weighs=shares["weigh"] > 0.5)
