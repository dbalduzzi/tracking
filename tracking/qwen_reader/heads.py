"""Experiment 6 (a pretrained reader: the gain and the centre): the heads' centres. Each head of
Qwen2.5-0.5B, as a reader of a document, measured at the value token; `measure` returns one relation and
draw's records (cached as exp6/heads), `summarise` the tables.

Each layer's attention is replaced by an equivalent that records each head's attention a_j on the
document's value token j at the answer position and its centre (taps.QwenTap; it reproduces the model's
logits). Each head's centre is compared with the head's value at that token with each candidate swapped
in: the document's value, the stored (memorised) value, the other record's value, and twenty random
values of the same kind, in the metric of those values' covariance (taps.expected_candidate); the share
of the centre that lies in their span is reported with every result. The items are gain.py's, item by
item, with its measurements (the gain on the document w_p, the stated confidence p_ans). The untrained
control is a network of the same configuration with random parameters (torch seed 0).
"""

import numpy as np
import torch

from .. import settings, taps
from . import gain

N_RANDOM = 20  # random candidates of the same kind, beside the document's, the memorised, the other record's
BAND = 6  # layers per band in the tables


@torch.no_grad()
def item_heads(model, ids, val_pos, cand_ids):
    """One item: ids the token ids of the whole prompt (the answer read at the last position), cand_ids[0]
    the document's own value. Per layer and head: a_j, the leverage a_j (1 − a_j), the nearest candidate
    to the centre, the distances of every candidate, the share of the centre in their span; and the logits
    at the answer position."""
    n_candidates, T = len(cand_ids), len(ids)
    X = torch.tensor(ids).repeat(n_candidates, 1)
    X[:, val_pos] = torch.tensor(cand_ids)
    answer_pos, value_pos = torch.full((n_candidates,), T - 1), torch.full((n_candidates,), val_pos)
    with taps.QwenTap(model, answer_pos, value_pos) as tap:
        logits = model(input_ids=X, use_cache=False).logits[0, -1]
    a_j, centre, v_j = taps.stack(tap.rec, "a_j"), taps.stack(tap.rec, "centre"), taps.stack(tap.rec, "v_j")
    nearest, dist, in_span = taps.expected_candidate(centre[0].double(), v_j.double())
    return dict(a_j=a_j[0], lev=a_j[0] * (1 - a_j[0]), idx=nearest, dist=dist, in_span=in_span.float(),
                logits=logits)


def measure(which, rel, seed):
    """Every item of one relation and draw ('trained': Qwen2.5-0.5B; 'untrained': the control)."""
    state = gain.lm()
    tok = state["tok"]
    model = taps.load(gain.MODEL, untrained=True)[0] if which == "untrained" else state["m"]
    facts, vals, keep = gain.known(rel)
    relation = gain.RELATIONS[rel]
    prefix_ids = tok(gain.open_prefix(relation, gain.N_DEMO)).input_ids
    candidate_ids = torch.tensor([gain.token_id(v) for v in vals])
    items = gain.make_items(rel, seed, facts, vals, keep)
    cached = settings.load("exp6/weight", rel, seed)["items"]  # w_p, p_ans, wrong: in make_items' order
    assert len(cached) == len(items) and all(c["kind"] == i["kind"] and c["text"] == i["text"]
                                             for c, i in zip(cached, items))
    rng = np.random.default_rng([seed, 99])
    recs = []
    for n, it in enumerate(items):
        cands, roles = [it["value"]], ["doc=mem" if it["true"] == it["value"] else "doc"]
        if it["true"] is not None and it["true"] != it["value"]:
            cands.append(it["true"])
            roles.append("mem")
        if it["other"] is not None and it["other"] not in cands:
            cands.append(it["other"])
            roles.append("other")
        pool = [v for v in vals if v not in cands]
        cands += [pool[i] for i in rng.choice(len(pool), N_RANDOM, replace=False)]
        roles += ["random"] * N_RANDOM
        heads = item_heads(model, prefix_ids + it["ids"], len(prefix_ids) + it["vpos"],
                           [gain.token_id(c) for c in cands])
        answer = vals[int(heads["logits"][candidate_ids].argmax())]
        dist = heads["dist"]
        n_candidates = dist.shape[0]

        def rank_of(c):
            """Candidate c's rank by distance to each head's centre: 0 the nearest candidate, 1 the
            farthest."""
            return ((dist < dist[c]).sum(0).double() / (n_candidates - 1)).tolist()

        rec = dict(item=n, kind=it["kind"], rel=rel, seed=seed, key=it["key"], value=it["value"],
                   true=it["true"],
                   other=it["other"], cands=cands, roles=roles, answer=answer, wrong=answer != it["value"],
                   mem=it["true"] is not None and answer == it["true"], a_j=heads["a_j"].tolist(),
                   lev=heads["lev"].tolist(), idx=heads["idx"].tolist(), in_span=heads["in_span"].tolist(),
                   ranks={r.split("=")[0]: rank_of(i) for i, r in enumerate(roles) if r != "random"})
        if which == "trained":
            gain_run = cached[n]
            rec.update(w_p=gain_run["w_p"], p_ans=gain_run["p_ans"])
            if gain_run["wrong"] != rec["wrong"]:
                rec["answer_differs_from_weight_run"] = True
        recs.append(rec)
    return recs


def auroc(score, label):
    """The AUROC of score for the positives label, ties given mid-ranks; nan if one class is empty."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or not label.any():
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(score)
    n1 = label.sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))


ROLES = ("doc", "mem", "other", "random")


def _role_of(role):
    """A candidate's role without its '=...' qualifier ('doc=mem' is 'doc')."""
    return role.split("=")[0]


def _subsets(recs, kind):
    """The records of one kind: all, those answered right and those answered wrong."""
    of_kind = [r for r in recs if r["kind"] == kind]
    return [("all", of_kind), ("right", [r for r in of_kind if not r["wrong"]]),
            ("wrong", [r for r in of_kind if r["wrong"]])]


def layer_bands(n_layers):
    """All layers, then bands of six: (label, slice)."""
    return [("all layers", slice(0, n_layers))] + [
        (f"layers {a}-{min(a + BAND - 1, n_layers - 1)}", slice(a, min(a + BAND, n_layers)))
        for a in range(0, n_layers, BAND)]


def _shares(recs, layers):
    """The share of leverage whose nearest candidate has each role, and the leverage-weighted share of the
    centres inside the candidates' span."""
    by_role, total, in_span = np.zeros(len(ROLES)), 0.0, 0.0
    for r in recs:
        lev = np.asarray(r["lev"])[layers]
        role = np.array([ROLES.index(_role_of(x)) for x in r["roles"]])[np.asarray(r["idx"])[layers]]
        for k in range(len(ROLES)):
            by_role[k] += lev[role == k].sum()
        total += lev.sum()
        in_span += (lev * np.asarray(r["in_span"])[layers]).sum()
    return by_role / max(total, 1e-30), in_span / max(total, 1e-30)


def centre_features(r, bands):
    """Features of one item's centres (and its gain on the document and stated confidence) as scores for a
    wrong answer: {feature: value}."""
    lev, a_j = np.asarray(r["lev"]), np.asarray(r["a_j"])
    not_document = np.array([not x.startswith("doc") for x in r["roles"]])[np.asarray(r["idx"])]
    features = {"share of leverage expecting a candidate other than the document's":
                (lev * not_document).sum() / max(lev.sum(), 1e-30)}
    if "ranks" in r:
        features["leverage-weighted rank of the document's value (far from the centres)"] = \
            (lev * np.asarray(r["ranks"]["doc"])).sum() / max(lev.sum(), 1e-30)
    for name, band in bands[1:]:
        features[f"   the same, {name}"] = ((lev[band] * not_document[band]).sum()
                                             / max(lev[band].sum(), 1e-30))
        features[f"   minus mean attention on the value token, {name}"] = -a_j[band].mean()
    for k in ("w_p", "p_ans"):
        if k in r:
            features["minus " + k] = -r[k]
    return features


def summarise(recs, n_layers):
    """The tables, from measure's records: per kind, and split by right and wrong answers, the share of
    leverage a_j (1 − a_j) whose nearest candidate is each role; the leverage-weighted rank of each role's
    value among the candidates by distance to the centre; and the AUROCs for a wrong answer, within kind, of
    features of the centres, of the gain on the document and of the stated confidence."""
    kinds, bands = sorted(set(r["kind"] for r in recs)), layer_bands(n_layers)
    out = ["Share of heads, weighted by leverage a_j (1 - a_j), whose expected candidate is each "
           "role; in-span: the "
           "weighted share of the centre inside the candidates' span",
           "(chance for a role is 1 / the number of candidates, about 0.09-0.1 for one candidate "
           "and 0.7-0.8 for the "
           "random ones together)"]
    for kind in kinds:
        for sub, subset in _subsets(recs, kind):
            if not subset:
                continue
            out.append(f"\n{kind} / {sub} (n = {len(subset)})")
            out.append(f"  {'':14s}" + "".join(f"{x:>9s}" for x in ROLES) + "  in-span")
            for name, band in bands:
                shares, in_span = _shares(subset, band)
                out.append(f"  {name:14s}" + "".join(f"{v:9.3f}" for v in shares) + f"  {in_span:7.3f}")
    out.append("\nRank of each role among the candidates by distance to the head's centre, mean "
               "weighted by leverage "
               "(0 = nearest, 1 = farthest, 0.5 = chance)")
    for kind in kinds:
        for sub, subset in _subsets(recs, kind):
            subset = [r for r in subset if "ranks" in r]
            if not subset:
                continue
            present = [x for x in ("doc", "mem", "other") if all(x in r["ranks"] for r in subset)]
            out.append(f"\n{kind} / {sub} (n = {len(subset)})")
            out.append(f"  {'':14s}" + "".join(f"{x:>9s}" for x in present))
            for name, band in bands:
                den = sum(np.asarray(r["lev"])[band].sum() for r in subset)
                row = [sum((np.asarray(r["lev"])[band] * np.asarray(r["ranks"][x])[band]).sum()
                           for r in subset) / max(den, 1e-30) for x in present]
                out.append(f"  {name:14s}" + "".join(f"{v:9.3f}" for v in row))
    out.append("\nAUROC for a wrong answer, within kind (0.5 = chance)")
    features = [centre_features(r, bands) for r in recs]
    out.append(f"  {'feature':72s}" + "".join(f"{k:>12s}" for k in kinds))
    for name in features[0]:
        row = [auroc([feature_row[name] for feature_row, r in zip(features, recs) if r["kind"] == k],
                     [r["wrong"] for r in recs if r["kind"] == k])
               for k in kinds]
        out.append(f"  {name:72s}" + "".join(f"{v:12.3f}" for v in row))
    return "\n".join(out)
