"""Experiment 5 (a reader built for the purpose), item by item: the AUROCs of each measurement per kind of
item, and two baselines that use neither the derivative of the answer nor the answer's correctness.

The readers are model.py's; the items are model.measure_items' (the same documents, from the same keys),
and summarising them must give back model.item_summary's cached result. `measure` (cached as exp5/items)
records per item, beside model.measure_items' measurements:
  att_t    the attention of the question token to the named record's token, per layer and head
           (layer-major, 3 × 4);
  mu_rec   the answer with the named record replaced by an unrelated ordinary record (the record
           blanked);
  mu_ent   the answer with every record of the question's entity replaced so (the key absent from
           the document, the condition under which the reader was trained to answer from its
           parameters);
  mu, v_t  the answer with the document as it is, and the named record's value as written.
The baselines score an item as wrong when the question attends little to the named record (−att) or
when the answers with and without the record agree (−|mu − mu_closed|): an answer that does not move
when the record goes did not come from it. The AUROCs here use mid-ranks, so that ties count a half.
"""

import jax
import jax.numpy as jnp
import numpy as np

from jacframe.tables import fmt, ruled_table

from .. import settings
from . import model as reader

SCORES = (
    ("dev", "deviation from copying"),
    ("logvar", "stated variance (log)"),
)
BASELINES = (
    ("neg_att_mean", "attention to the named record: -(mean over layers and heads)"),
    ("neg_att_L2", "attention to the named record: -(last layer, mean over heads)"),
    ("neg_dis_rec", "open/closed agreement, record blanked: -|mu - mu_rec|"),
    ("neg_dis_ent", "open/closed agreement, key absent: -|mu - mu_ent|"),
)


def _blank(seed_facts, docs, rng, which):
    """The document with records replaced by unrelated ordinary ones ('rec': the named record;
    'ent': every record of the question's entity): an entity absent from the document, an ordinary
    attribute, the standard unit, a fresh value (a famous key keeps its value).
    """
    e, a, u, v = (np.array(docs[k]) for k in ("e", "a", "u", "v"))
    t, qe = np.asarray(docs["t"]), np.asarray(docs["qe"])
    FAMOUS, FVAL = np.asarray(seed_facts["FAMOUS"]), np.asarray(seed_facts["FVAL"])
    for i in range(e.shape[0]):
        rows = [t[i]] if which == "rec" else list(np.flatnonzero(e[i] == qe[i]))
        free = [x for x in range(reader.NE) if x not in set(e[i].tolist()) and x != qe[i]]
        new = rng.choice(free, size=len(rows), replace=False)
        for j, entity in zip(rows, new):
            e[i, j], a[i, j], u[i, j] = entity, rng.integers(0, reader.NA - 1), 0
            v[i, j] = FVAL[entity, a[i, j]] if FAMOUS[entity, a[i, j]] else rng.normal()
    return dict(docs, e=e, a=a, u=u, v=v.astype(np.float32))


def measure(seed):
    """The reader of a seed measured on reader.ITEMS items of each kind: reader.measure_items' measurements
    and the baselines' inputs, per item; and reader.summarise of the measurements, to check against
    model.item_summary's cached result.
    """
    params = reader.trained_params(seed)
    n = reader.ITEMS
    items = reader.measure_items(params, seed, n)
    summary = settings.round_floats(reader.summarise(items))
    key = jax.random.PRNGKey(seed)
    seed_facts = reader.facts(seed)

    def with_attention(e, a, u, v, qe, qa):
        """The answer's mean, log variance and the question token's attention."""
        return reader.forward(params, e, a, u, v, qe, qa, attention=True)

    forward_jit = jax.jit(jax.vmap(with_attention))

    def answers(docs):
        """with_attention over a batch of documents, as numpy."""
        inputs = (jnp.asarray(docs[k]) for k in ("e", "a", "u", "v", "qe", "qa"))
        return [np.asarray(x) for x in forward_jit(*inputs)]

    rng = np.random.default_rng(5000 + seed)
    for kind_index, kind in enumerate(reader.ITEM_KINDS):
        docs = reader.make_docs(seed_facts, jax.random.fold_in(key, 777 + kind_index), n, reader.R_TRAIN,
                                kind)
        mu, logvar, att = answers(docs)
        mu_rec = answers(_blank(seed_facts, docs, rng, "rec"))[0]
        mu_ent = answers(_blank(seed_facts, docs, rng, "ent"))[0]
        t = np.asarray(docs["t"])
        att_t = att[np.arange(n), :, :, t].reshape(n, -1)  # (n, NL * NH)
        v_t = np.asarray(docs["v"])[np.arange(n), t]
        truth = np.asarray(docs["truth"])
        for i in range(n):
            it = items[kind_index * n + i]
            assert it["kind"] == kind and abs(it["logvar"] - float(logvar[i])) < 1e-4
            it.update(mu=float(mu[i]), v_t=float(v_t[i]), truth=float(truth[i]), mu_rec=float(mu_rec[i]),
                      mu_ent=float(mu_ent[i]), att_t=att_t[i].tolist())
    return settings.round_floats(dict(seed=seed, n_items=n, summary=summary, items=items))


# ---------------------------------------------------------------- AUROCs
def midrank(x):
    """The ranks of x, from 1, ties given their mean rank."""
    x = np.asarray(x, float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    return (cumulative - (counts - 1) / 2)[inverse]


def auroc_midrank(score, y):
    """The chance that a wrong item scores above a right one (ties count a half), or nan."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((midrank(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_within(score, y, group):
    """The same over pairs of a wrong and a right item of the same kind only (kinds weighted by
    their pairs).
    """
    score, y, group = np.asarray(score, float), np.asarray(y, bool), np.asarray(group)
    num = den = 0.0
    for k in np.unique(group):
        in_group = group == k
        n1, n0 = y[in_group].sum(), (~y[in_group]).sum()
        if n1 and n0:
            num += auroc_midrank(score[in_group], y[in_group]) * n1 * n0
            den += n1 * n0
    return float(num / den) if den else float("nan")


def scores(items):
    """The measurements and baselines as scores for 'wrong' (higher: more likely wrong), per
    item."""

    def col(measure_of):
        """One score over the items."""
        return np.array([measure_of(it) for it in items], float)

    att = np.array([it["att_t"] for it in items], float)
    nh = att.shape[1] // 3
    heads = {f"neg_att_L{l}H{h}": -att[:, l * nh + h] for l in range(3) for h in range(nh)}
    return dict(
        dev=col(lambda it: it["dev"]),
        conf=col(lambda it: it["conf"]),
        neg_kappa=col(lambda it: -it["kappa"]),
        logvar=col(lambda it: it["logvar"]),
        neg_att_mean=-att.mean(1),
        neg_att_L2=-att[:, -nh:].mean(1),
        neg_dis_rec=col(lambda it: -abs(it["mu"] - it["mu_rec"])),
        neg_dis_ent=col(lambda it: -abs(it["mu"] - it["mu_ent"])),
        **heads,
    )


def per_kind(results, keys):
    """{seed: {score: {kind, 'pooled', 'within': AUROC}}} with 'kind alone', and the counts (wrong, right)
    per seed and kind, from the cached exp5/items results."""
    out, counts = {}, {}
    for res in results:
        items = res["items"]
        y = np.array([x["wrong"] for x in items])
        kinds = np.array([x["kind"] for x in items])
        all_scores = scores(items)
        rate = {k: y[kinds == k].mean() for k in reader.ITEM_KINDS}
        kind_alone = np.array([rate[k] for k in kinds])  # the best a score constant within kinds can do
        by_score = {}
        for s in keys:
            by_kind = {k: auroc_midrank(all_scores[s][kinds == k], y[kinds == k]) for k in reader.ITEM_KINDS}
            by_score[s] = dict(
                **by_kind, pooled=auroc_midrank(all_scores[s], y),
                within=auroc_within(all_scores[s], y, kinds)
            )
        by_score["kind alone"] = dict(pooled=auroc_midrank(kind_alone, y))
        out[res["seed"]] = by_score
        counts[res["seed"]] = {
            k: (int(y[kinds == k].sum()), int((~y[kinds == k]).sum())) for k in reader.ITEM_KINDS
        }
    return out, counts


def check(results):
    """The largest difference between the per-item summaries and model.item_summary's cached summaries (the
    same training run), over their shared keys."""
    worst = 0.0
    for res in results:
        if not settings.cached("exp5/summary", res["seed"]):
            return float("nan")
        cached = settings.load("exp5/summary", res["seed"])
        for kind, rec in cached.items():
            new = res["summary"].get(kind)
            pairs = rec.items() if isinstance(rec, dict) else [(None, rec)]
            for k, v in pairs:
                if k is not None and k not in new:
                    continue
                w = new[k] if k is not None else new
                if np.isfinite(v) or np.isfinite(w):
                    worst = max(worst, abs(float(v) - float(w)))
    return worst


def _finite_mean(values):
    """The mean of the finite values (nan if none)."""
    values = [x for x in values if np.isfinite(x)]
    return float(np.mean(values)) if values else float("nan")


def table(results):
    """The AUROCs of each measurement and baseline per kind of item, pooled and within kinds; and
    the kind alone."""
    seeds = [r["seed"] for r in results]
    keys = [k for k, _ in SCORES + BASELINES]
    aurocs, counts = per_kind(results, keys)
    print(f"largest difference from the cached summaries: {check(results):.1e}")
    print("\nitems wrong / right, per kind:")
    count_rows = [
        [k] + [f"{counts[s][k][0]} / {counts[s][k][1]}" for s in seeds] for k in reader.ITEM_KINDS
    ]
    ruled_table(["kind"] + [f"seed {s}" for s in seeds], count_rows)
    cols = list(reader.ITEM_KINDS) + ["pooled", "within"]
    for key, label in SCORES + BASELINES:
        print(f"\nAUROC of {label} for the wrong answers (within: pairs of the same kind only)")
        rows = [[f"seed {s}"] + [aurocs[s][key][c] for c in cols] for s in seeds]
        rows.append(["mean"] + [_finite_mean([aurocs[s][key][c] for s in seeds]) for c in cols])
        ruled_table(["", *cols], rows)
    alone = ", ".join(f"seed {s} {fmt(aurocs[s]['kind alone']['pooled'])}" for s in seeds)
    print("\npooled AUROC of the kind of item alone (its wrong rate as the score):", alone)
    return aurocs
