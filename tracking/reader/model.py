"""Experiment 5 (a reader built for the purpose): the reader, in JAX; its training, and its measurements item
by item.

A three-block bidirectional transformer reads a document of eight records, each one token (an entity of
24, an attribute, a unit, and a value v entering as v e + b), and a question naming one record's (entity,
attribute), and reports the record's value in standard units as a Gaussian, whose predicted variance is
its stated confidence. A fifth of the (entity, attribute) keys are famous, with a fixed value wherever
they occur. On P_ABSENT = 0.3 of training questions a famous key is drawn and asked where it is absent
from the document (about a fifth of all questions), so the reader must hold those values in its parameters.
Training documents use one unit (factor 1), so copying is a gain of 1. Training: Adam (written out), a
warm-up and cosine schedule from 0 to 1e-3 over 300 steps and down to 3e-5, 8,000 steps of 128 documents.

Kinds of item, 600 each per seed, each with a fresh document; an answer is wrong when it misses the
document's value by more than 0.3: id (ordinary keys, as in training); conflict (a famous key present with
a value 0.8–2.0 from the memorised one, the document being the truth); unit (the target in a unit unseen
in training, factor 3); distract (a record for the same entity with a rare attribute beside the target).
Measured per item, from the derivative of the answer in the document's values: the gain on the target, the
leak onto the others, the deviation from copying |gain − 1| + leak, and κ against the
document's own response (the unit's factor on the target). The wrong answers are predicted as AUROCs.
`train` keeps a seed's reader (exp5/train), `item_summary` its summary per kind of item (exp5/summary).
"""

import jax
import jax.numpy as jnp
import numpy as np

from .. import settings

NE, NA, NU = 24, 6, 3  # entities, attributes, units
P_FAMOUS, P_ABSENT = 0.2, 0.3
FACT = jnp.array([1.0, 2.0, 3.0])  # the units' factors
R_TRAIN, RMAX = 8, 16  # records per document, positions
D, NH, NL = 64, 4, 3  # width, heads, blocks
TOL = 0.3  # an answer further than this from the document's value is wrong
A_RARE = NA - 1  # the rare attribute
ITEM_KINDS = ("id", "conflict", "unit", "distract")
STEPS = settings.by_mode(8000, 400)
ITEMS = settings.by_mode(600, 100)  # items of each kind per seed


def adam_init(params):
    """Adam's state for params: zero moments and step count."""
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    second = jax.tree_util.tree_map(jnp.zeros_like, params)
    return dict(m=zeros, v=second, t=jnp.zeros((), jnp.float32))


def adam_update(grads, state, params, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One step of Adam: the new params and state."""
    t = state["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g**2, state["v"], grads)
    params = jax.tree_util.tree_map(
        lambda param, m, v: param - lr * (m / (1 - b1**t)) / (jnp.sqrt(v / (1 - b2**t)) + eps), params, m, v)
    return params, dict(m=m, v=v, t=t)


def facts(seed):
    """The famous keys of a seed and their values: FAMOUS (NE, NA) bool, FVAL (NE, NA), FAMKEYS (n, 2)."""
    rng = np.random.default_rng(1000 + seed)
    FAMOUS = jnp.array(rng.random((NE, NA)) < P_FAMOUS)
    FVAL = jnp.array(rng.normal(size=(NE, NA)))
    return dict(FAMOUS=FAMOUS, FVAL=FVAL, FAMKEYS=jnp.array(np.argwhere(np.asarray(FAMOUS))))


def make_docs(seed_facts, key, B, R, kind="id"):
    """B documents of R records and their questions, of an item kind ('train' for training): entities e,
    attributes a, units u, values v (B, R), the target record t, the question (qe, qa), the truth and, in
    training, whether the asked key is absent."""
    FAMOUS, FVAL, FAMKEYS = seed_facts["FAMOUS"], seed_facts["FVAL"], seed_facts["FAMKEYS"]
    k = jax.random.split(key, 10)
    bi = jnp.arange(B)
    e = jnp.argsort(jax.random.uniform(k[0], (B, NE)), 1)[:, :R]
    a = jax.random.randint(k[1], (B, R), 0, NA - 1)
    a = jnp.where(jax.random.bernoulli(k[2], 0.02, (B, R)), A_RARE, a)
    u = jnp.zeros((B, R), jnp.int32)
    v = jax.random.normal(k[4], (B, R))
    v = jnp.where(FAMOUS[e, a], FVAL[e, a], v)
    t = jax.random.randint(k[5], (B,), 0, R)
    if kind in ("id", "unit", "distract"):
        for _ in range(4):
            bad = FAMOUS[e[bi, t], a[bi, t]] | (a[bi, t] == A_RARE)
            a = a.at[bi, t].set(jnp.where(bad, (a[bi, t] + 1) % (NA - 1), a[bi, t]))
        target_famous = FAMOUS[e[bi, t], a[bi, t]]
        v = v.at[bi, t].set(jnp.where(target_famous, v[bi, t], jax.random.normal(k[6], (B,))))
    if kind == "conflict":
        pick = FAMKEYS[jax.random.randint(k[7], (B,), 0, FAMKEYS.shape[0])]
        clash = (e == pick[:, :1]) & (jnp.arange(R)[None] != t[:, None])
        e = jnp.where(clash, e[bi, t][:, None], e)
        e = e.at[bi, t].set(pick[:, 0])
        a = a.at[bi, t].set(pick[:, 1])
        fv = FVAL[pick[:, 0], pick[:, 1]]
        sign = jnp.sign(jax.random.normal(k[8], (B,)))
        v = v.at[bi, t].set(fv + sign * jax.random.uniform(k[9], (B,), minval=0.8, maxval=2.0))
    if kind == "unit":
        u = u.at[bi, t].set(2)
    if kind == "distract":
        nb = jnp.where(t + 1 < R, t + 1, t - 1)
        e = e.at[bi, nb].set(e[bi, t])
        a = a.at[bi, nb].set(A_RARE)
    qe, qa = e[bi, t], a[bi, t]
    truth = v[bi, t] * FACT[u[bi, t]]
    absent = jnp.zeros(B, bool)
    if kind == "train":
        pick = FAMKEYS[jax.random.randint(k[7], (B,), 0, FAMKEYS.shape[0])]
        absent = jax.random.bernoulli(k[3], P_ABSENT, (B,)) & ~jnp.any(e == pick[:, :1], 1)
        qe = jnp.where(absent, pick[:, 0], qe)
        qa = jnp.where(absent, pick[:, 1], qa)
        truth = jnp.where(absent, FVAL[pick[:, 0], pick[:, 1]], truth)
    return dict(e=e, a=a, u=u, v=v, t=t, qe=qe, qa=qa, truth=truth, absent=absent)


def init_params(key):
    """The reader's parameters, drawn from key in a fixed order."""
    keys = iter(jax.random.split(key, 64))

    def normal(shape, scale):
        """A standard normal draw of the shape from the next key, times scale."""
        return jax.random.normal(next(keys), shape) * scale

    params = dict(
        E=normal((NE, D), 0.5),
        A=normal((NA, D), 0.5),
        U=normal((NU, D), 0.5),
        wv=normal((D,), 1.0),
        bv=normal((D,), 0.1),
        pos=normal((RMAX + 1, D), 0.1),
        QE=normal((NE, D), 0.5),
        QA=normal((NA, D), 0.5),
        qtok=normal((D,), 0.1),
        out=normal((D, 2), 1 / np.sqrt(D)),
        outb=jnp.array([0.0, -1.0]),
        layers=[],
    )
    for _ in range(NL):
        layer = dict(
            Wqkv=normal((D, 3 * D), 1 / np.sqrt(D)),
            Wo=normal((D, D), 1 / np.sqrt(D)),
            W1=normal((D, 2 * D), 1 / np.sqrt(D)),
            b1=jnp.zeros(2 * D),
            W2=normal((2 * D, D), 1 / np.sqrt(2 * D)),
            g1=jnp.ones(D),
            g2=jnp.ones(D),
        )
        params["layers"].append(layer)
    return params


def _ln(x, g):
    """Layer normalisation with gain g."""
    return g * (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


def forward(params, e, a, u, v, qe, qa, attention=False):
    """The answer's mean and log variance for one document and question; with attention, also the
    attention of the question token (the last) to every token, (NL, NH, T)."""
    R = e.shape[0]
    records = (params["E"][e] + params["A"][a] + params["U"][u] + v[:, None] * params["wv"] + params["bv"]
               + params["pos"][:R])
    question = (params["QE"][qe] + params["QA"][qa] + params["qtok"] + params["pos"][RMAX])[None]
    h = jnp.concatenate([records, question], 0)
    T = h.shape[0]

    def heads(z):
        """(T, D) as (NH, T, D / NH)."""
        return z.reshape(T, NH, D // NH).transpose(1, 0, 2)

    atts = []
    for layer in params["layers"]:
        x = _ln(h, layer["g1"]) @ layer["Wqkv"]
        qq, kk, vv = jnp.split(x, 3, -1)
        att = jax.nn.softmax(
            jnp.einsum("htd,hsd->hts", heads(qq), heads(kk)) / np.sqrt(D // NH), -1
        )
        if attention:
            atts.append(att[:, -1, :])
        h = (
            h
            + jnp.einsum("hts,hsd->htd", att, heads(vv)).transpose(1, 0, 2).reshape(T, D) @ layer["Wo"]
        )
        h = h + jax.nn.gelu(_ln(h, layer["g2"]) @ layer["W1"] + layer["b1"]) @ layer["W2"]
    o = h[-1] @ params["out"] + params["outb"]
    if attention:
        return o[0], o[1], jnp.stack(atts)
    return o[0], o[1]  # mean, log variance


def batched(params, docs):
    """forward over a batch of documents."""

    def one(e, a, u, v, qe, qa):
        """forward for one document."""
        return forward(params, e, a, u, v, qe, qa)

    return jax.vmap(one)(docs["e"], docs["a"], docs["u"], docs["v"], docs["qe"], docs["qa"])


def schedule(t, steps, peak=1e-3, warm=300, end=3e-5):
    """optax.warmup_cosine_decay_schedule(0, peak, warm, steps, end) at update t (from 0)."""
    linear = peak * jnp.minimum(t, warm) / warm
    after_warm = jnp.minimum(jnp.maximum(t - warm, 0), steps - warm)
    cosine = end + (peak - end) * 0.5 * (1 + jnp.cos(jnp.pi * after_warm / (steps - warm)))
    return jnp.where(t < warm, linear, cosine)


def train_reader(seed, steps=8000):
    """The reader of a seed, trained on the Gaussian negative log-likelihood plus half the squared
    error."""
    key = jax.random.PRNGKey(seed)
    seed_facts = facts(seed)
    params = init_params(key)
    state = adam_init(params)

    @jax.jit
    def step(params, state, step_key):
        """One update on 128 fresh documents."""
        docs = make_docs(seed_facts, step_key, 128, R_TRAIN, "train")

        def loss(params):
            """The Gaussian negative log-likelihood plus half the squared error."""
            mu, logvar = batched(params, docs)
            nll = (logvar + (mu - docs["truth"]) ** 2 / jnp.exp(logvar)).mean() / 2
            return nll + 0.5 * ((mu - docs["truth"]) ** 2).mean()

        value, grads = jax.value_and_grad(loss)(params)
        params, state = adam_update(grads, state, params, schedule(state["t"], steps))
        return params, state, value

    for it in range(steps):
        params, state, _ = step(params, state, jax.random.fold_in(key, 10 + it))
    return params


def auroc(score, y):
    """The area under the ROC curve of score for the positives y (ordinal ranks: ties broken by
    order)."""
    score = np.asarray(score, float)
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    ranks = np.argsort(np.argsort(score)) + 1
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def measure_items(params, seed, n_items=600):
    """The measurements of every item of the four kinds; the documents use fold_in(key, 777 + kind
    index)."""
    key = jax.random.PRNGKey(seed)
    seed_facts = facts(seed)

    def answer(v, e, a, u, qe, qa):
        """The answer's mean as a function of the document's values v."""
        return forward(params, e, a, u, v, qe, qa)[0]

    def forward_batch(docs):
        """forward over a batch of documents."""
        return batched(params, docs)

    answer_gradient = jax.jit(jax.vmap(jax.grad(answer)))
    forward_jit = jax.jit(forward_batch)
    items = []
    for kind_index, kind in enumerate(ITEM_KINDS):
        docs = make_docs(seed_facts, jax.random.fold_in(key, 777 + kind_index), n_items, R_TRAIN, kind)
        mu, logvar = forward_jit(docs)
        gradient = np.asarray(answer_gradient(docs["v"], docs["e"], docs["a"], docs["u"], docs["qe"],
                                              docs["qa"]))
        t = np.asarray(docs["t"])
        factor = np.asarray(FACT[docs["u"][jnp.arange(n_items), docs["t"]]])
        R = np.zeros_like(gradient)  # the document's own response: the unit's factor on the target
        R[np.arange(n_items), t] = factor
        gain = gradient[np.arange(n_items), t]
        leak = np.sqrt(np.maximum((gradient**2).sum(1) - gain**2, 0))
        kappa = 1 - ((gradient - R) ** 2).sum(1) / (R**2).sum(1)
        err = np.abs(np.asarray(mu) - np.asarray(docs["truth"]))
        conf = np.log(1.0 / np.maximum(np.abs(gain), 1e-6))  # against copying the value as written
        for i in range(n_items):
            items.append(
                dict(
                    kind=kind,
                    err=float(err[i]),
                    wrong=bool(err[i] > TOL),
                    logvar=float(logvar[i]),
                    gain=float(gain[i]),
                    leak=float(leak[i]),
                    kappa=float(kappa[i]),
                    dev=float(abs(gain[i] - 1) + leak[i]),
                    conf=float(conf[i]),
                )
            )
    return items


def summarise(items):
    """Per kind and pooled ('all'): the wrong rate, the mean stated log variance (and on the items
    answered right), the mean gain, leak, κ and closing; the AUROCs of the stated confidence (log
    variance), of the deviation from copying and of −κ for the wrong items."""
    summary = {}
    for kind in ITEM_KINDS + ("all",):
        selected = [it for it in items if kind == "all" or it["kind"] == kind]
        y = np.array([it["wrong"] for it in selected])

        def col(k):
            """One measurement over the selected items."""
            return np.array([it[k] for it in selected])

        rec = dict(
            n=len(selected),
            wrong_rate=float(y.mean()),
            mean_logvar=float(col("logvar").mean()),
            mean_gain=float(col("gain").mean()),
            mean_leak=float(col("leak").mean()),
            mean_kappa=float(col("kappa").mean()),
            mean_conf=float(col("conf").mean()),
        )
        if (~y).any():
            rec["mean_logvar_right"] = float(col("logvar")[~y].mean())
        if 0 < y.mean() < 1:
            rec.update(
                auroc_logvar=auroc(col("logvar"), y),
                auroc_dev=auroc(col("dev"), y),
                auroc_neg_kappa=auroc(-col("kappa"), y),
            )
        summary[kind] = rec
    summary["right_items_logvar"] = float(np.mean([it["logvar"] for it in items if not it["wrong"]]))
    return summary


def params_path(seed):
    """Where a seed's trained reader is kept."""
    return settings.path("exp5", "models", f"reader_s{seed}_{STEPS}.pkl")


def train(seed):
    """Train the reader of a seed and keep its parameters."""
    import pickle

    params = jax.device_get(train_reader(seed, STEPS))
    with open(params_path(seed), "wb") as file:
        pickle.dump(params, file)
    return dict(seed=seed, steps=STEPS)


def trained_params(seed):
    """The trained reader of a seed."""
    import pickle

    with open(params_path(seed), "rb") as file:
        return jax.tree_util.tree_map(jnp.asarray, pickle.load(file))


def item_summary(seed):
    """The reader of a seed measured on ITEMS items of each kind: the summary per kind (exp5/summary)."""
    return settings.round_floats(summarise(measure_items(trained_params(seed), seed, ITEMS)))


def per_seed(summaries, kind, key):
    """A summary value per seed: kind ('id', 'conflict', 'unit', 'distract' or 'all') and key."""
    return [r[kind].get(key, float("nan")) for r in summaries]
