"""Experiment 4 (not every centre tracks), weighing or selecting (Figure 6; Appendix C): every head classed,
per source, from its attention alone (frames.site_class), then its centre's tracking measured two ways.
`classify` returns one network's units (cached as exp4/weigh).

Sites: the map's (an announcement of source S with at least five earlier values of S); the items are
S's value tokens before the query. Units: (network, layer, head, source), for the walk and the
oscillator (or the second walk), trained and at initialisation.
Tracking of S's innovations at lags 1-3, at sites where the head has leverage (attention to the token
below 0.95):
  k_closed  the experiment's closed-form centre in token units (heads_map.py, through W_V);
  k_dec     decoded from attention: Σ over the older items of a_p x_p, divided by 1 − a_j, x_j held.
The source S is 0 for the walk and 1 for the oscillator (or the second walk).
"""

import numpy as np
import torch

from .. import frames, settings
from . import model as M
from . import sites as SI
from .summ import KNOW_LAGS, LEV_MIN, MAP_N, head_kappa

F64 = torch.float64
STEP = 1e-4  # the causes' step in the finite differences of the decoded centre


def classify(variant, seed, which):
    """Every (source, layer, head) of one network: its class and the κ of its centre, closed-form and
    decoded."""
    with settings.default_dtype(F64):
        params, cfg = SI.load(variant, seed, which)
        data = SI.eval_set(cfg["task"], MAP_N)
        sites = SI.make_sites(data, cfg["task"])
        heads = [(l, h) for l in range(cfg["L"]) for h in range(M.NH)]
        site_classes = {(source, l, h): [] for source in (0, 1) for (l, h) in heads}
        # the decoded centre's κ, numerator and denominator
        decoded = {(source, l, h): [0.0, 0.0] for source in (0, 1) for (l, h) in heads}
        for site in sites:
            source = site["S"]
            if source not in (0, 1):
                continue
            net = SI.Net(params, cfg, data, site)
            i, j, b = site["i"], site["j"], site["b"]
            items = [2 * o + 1 for o in range(site["oq"]) if data["src"][b][o] == source]
            older = [q for q in items if q != j]
            n_causes = net.n_c
            eps = torch.zeros(1 + n_causes, max(n_causes, 1), dtype=F64)
            for c in range(n_causes):
                eps[1 + c, c] = STEP
            values = net.x[None, :] + (eps[:, :n_causes] @ net.deltas if n_causes else 0)
            values[:, net.oj] = net.x[net.oj]
            cap = []
            with torch.no_grad():
                M.blocks(params, cfg, M.embed(params, net.src.expand(values.shape[0], -1), values, net.n_tok),
                         capture=cap)
            token_values = torch.zeros(values.shape[0], net.n_tok, dtype=F64)
            for o in range(site["oq"]):
                token_values[:, 2 * o + 1] = values[:, o]
            for (l, h) in heads:
                att = cap[l]["att"][:, h, i]
                site_classes[(source, l, h)].append(frames.site_class(att[0, items].numpy()))
                a_j = att[:, j]
                if float(1 - a_j[0]) < LEV_MIN:
                    continue
                held = (att[:, older] * token_values[:, older]).sum(1) / (1 - a_j)
                for c, cause in enumerate(site["causes"]):
                    if cause["src"] == source and cause["lag"] in KNOW_LAGS:
                        response = float((held[1 + c] - held[0]) / STEP)
                        decoded[(source, l, h)][0] += (cause["R_j"] - response) ** 2
                        decoded[(source, l, h)][1] += cause["R_j"] ** 2
    kappa_closed = None
    if settings.cached("exp4/map", variant, seed, which, MAP_N):
        rows = settings.load("exp4/map", variant, seed, which, MAP_N)["rows"]
        kappa_closed = {source: head_kappa(rows, source, "x")[0] for source in (0, 1)}
    units = {}
    for (source, l, h), classes in site_classes.items():
        hh = heads.index((l, h))
        head_class = frames.head_class(classes)
        num, den = decoded[(source, l, h)]
        units[f"S{source}_L{l}h{h}"] = dict(
            S=source, l=l, h=h, **head_class,
            k_closed=(None if kappa_closed is None or np.isnan(kappa_closed[source][hh])
                      else float(kappa_closed[source][hh])),
            k_dec=None if den <= 0 else float(1 - num / den))
    return dict(variant=variant, seed=seed, which=which, task=cfg["task"], units=units)
