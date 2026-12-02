"""Experiment 1 (induction heads) over pretraining: induction heads in pythia-70m-deduped and
pythia-160m-deduped at public checkpoints from initialisation to the end of training (Biderman et al., 2023).

Per checkpoint (`measure`, cached as pretrained/pythia): every head's prefix-matching and previous-token
scores on repeated random words; then on the small networks' test sequences of the fixed, noisy and drifting
rules written in words (48 each): every head's induction score; the induction head (IH, the head of layer 1
or above with the highest score); its attention by age against the optimal linear coefficients; tracking
(Experiment 1's causes) of its decoded prediction ('out'), its held value in occurrence time ('centre'), the
network's distribution over the sequence's value words ('net') and the optimum ('opt', 'opt_centre').
`tapcheck` (cached as pretrained/pythia_tapcheck): the NeoXTap reproduces the model's logits, then the mixing
lemma at the IH: a bias μ on its logit from a trigger to the newest earlier continuation, its output against
H + a(μ)(v − H), and the logits with its output at the query set to H, which should not move with μ.
The IH's centre measured through its value map (κ_E, the primary measure of its tracking; the decoded
'centre' above is the secondary one) is valuespace.py's, cached as pretrained/pythia_valuespace.
`frame_rows` gives Figure 5's Pythia panels; `report` prints the tables.
"""

import numpy as np
import torch

from .. import frames, settings, taps
from ..induction import data as D
from ..induction import gen
from ..induction.measure import tracking_jobs
from . import words

SIZES = ("70m", "160m")
REVS = dict(
    **{"70m": ("step0", "step64", "step128", "step256", "step512", "step1000", "step2000", "step3000",
               "step4000", "step6000", "step10000", "step33000", "step143000")},
    **{"160m": ("step0", "step256", "step512", "step1000", "step2000", "step3000", "step4000", "step6000",
                "step10000", "step33000", "step143000")})
NV = D.N_VALS
VAL0 = int(D.VALS[0])
MU_ZERO = 2  # the index of μ = 0 in the tap check's mus (−4, −2, 0, 2, 4)


def gain_at_rest(check):
    """The IH's gain a_τ with no bias (μ = 0), from a cached tap check (its 'a_at_mu' list)."""
    return check["a_at_mu"][MU_ZERO]


def load_model(size, rev):
    """Pythia of one size at one checkpoint, and its tokenizer (taps.load)."""
    return taps.load(f"EleutherAI/pythia-{size}-deduped", revision=rev)


def _forward(model, X):
    """The logits and every layer's attention for token ids X."""
    with torch.no_grad():
        out = model(input_ids=torch.as_tensor(np.asarray(X), dtype=torch.long), use_cache=False,
                    output_attentions=True)
    return out.logits, out.attentions


def prefix_scores(model, pool, prefix, n=40, B=16):
    """Per layer and head: prefix matching and the previous-token score on 16 sequences of 40 random words
    repeated once; and the loss on each half."""
    rng = np.random.default_rng(11)
    random_words = np.stack([np.array(pool)[rng.choice(len(pool), n, replace=False)] for _ in range(B)])
    n_prefix = len(prefix)
    X = np.concatenate([np.tile(prefix, (B, 1)), random_words, random_words], 1)
    logits, att = _forward(model, X)
    second, after_first = (np.arange(n_prefix + n, n_prefix + 2 * n - 1),
                           np.arange(n_prefix + 1, n_prefix + 2 * n))
    prefix_matching = np.stack([a[:, :, second, second - n + 1].mean((0, 2)).numpy() for a in att])
    previous = np.stack([a[:, :, after_first, after_first - 1].mean((0, 2)).numpy() for a in att])
    logprobs = logits.log_softmax(-1)
    loss_first = -np.mean([float(logprobs[b, t, X[b, t + 1]]) for b in range(B)
                           for t in range(n_prefix, n_prefix + n - 1)])
    loss_second = -np.mean([float(logprobs[b, t, X[b, t + 1]]) for b in range(B)
                            for t in range(n_prefix + n, n_prefix + 2 * n - 1)])
    return prefix_matching, previous, loss_first, loss_second


def occurrence_run(model, pool, prefix, cond, N=48, B=16):
    """The induction head in occurrence time on one rule's sequences written in words."""
    n_prefix = len(prefix)
    rng = np.random.default_rng([4242, sum(map(ord, cond))])
    seqs = [gen.sequence(cond, rng) for _ in range(N)]
    wmaps = [words.word_map(pool, rng) for _ in range(N)]
    X_abstract = np.stack([np.concatenate([np.full(n_prefix, -1), s["toks"]]) for s in seqs])
    X_words = np.stack([words.to_words(s["toks"], wmap, prefix) for s, wmap in zip(seqs, wmaps)])
    Q = [[(q + n_prefix, k, [c + n_prefix for c in cps]) for q, k, cps in D.queries(s["toks"])] for s in seqs]
    value_ids = [torch.as_tensor(wmap[VAL0:VAL0 + NV]) for wmap in wmaps]
    logit_chunks, att_chunks = [], []
    for i in range(0, N, B):
        chunk_logits, chunk_att = _forward(model, X_words[i:i + B])
        logit_chunks.append(chunk_logits)
        att_chunks.append(chunk_att)
    logits = torch.cat(logit_chunks)
    att = [torch.cat([att_chunks[j][l] for j in range(len(att_chunks))]) for l in range(len(att_chunks[0]))]
    n_layers, n_heads = len(att), att[0].shape[1]
    induction = np.zeros((n_layers, n_heads))
    n_queries = 0
    nll_net, nll_opt = [], []
    for b in range(N):
        for q, k, cps in Q[b]:
            if q + 1 >= X_words.shape[1]:
                continue
            hist = [int(X_abstract[b, pos]) - VAL0 for pos in cps]
            nxt = int(X_abstract[b, q + 1]) - VAL0
            value_probs = logits[b, q, value_ids[b]].softmax(-1)
            nll_net.append(-float(torch.log(value_probs[nxt] + 1e-12)))
            nll_opt.append(-float(np.log(D.predictive(cond, hist)[nxt])))
            if cps:
                n_queries += 1
                for l in range(n_layers):
                    induction[l] += att[l][b, :, q, cps].sum(-1).numpy()
    induction /= max(n_queries, 1)
    ih_layer, ih_head = np.unravel_index(np.argmax(induction[1:]), induction[1:].shape)
    ih_layer += 1
    by_n = {}
    for b in range(N):
        for q, k, cps in Q[b]:
            if len(cps) >= 2:
                by_age = att[ih_layer][b, ih_head, q, cps].numpy()[::-1]
                by_n.setdefault(len(cps), []).append(by_age / max(by_age.sum(), 1e-12))
    profiles = []
    for n, v in sorted(by_n.items()):
        if len(v) >= 5 and n <= 8:
            optimal = words.optimal_coefficients(cond, n)
            profiles.append(dict(n=n, head=np.mean(v, 0).tolist(),
                                 opt=None if optimal is None else optimal.tolist(),
                                 count=len(v)))
    jobs = tracking_jobs(cond, seqs, np.random.default_rng([97531, sum(map(ord, cond))]), offset=n_prefix)
    for j in jobs:
        j["tw"] = words.to_words(j["toks"], wmaps[j["b"]], prefix)
        j["ta"] = np.concatenate([np.full(n_prefix, -1), j["toks"]])
    pairs = {}

    def add(name, lag, response, R):
        """Collect one (response, R) pair for κ, where R is defined."""
        if R is not None:
            entry = pairs.setdefault(name, {}).setdefault(str(lag), ([], []))
            entry[0].append(response)
            entry[1].append(R)

    logit_chunks_replayed, att_chunks_replayed = [], []
    X_replayed = np.stack([j["tw"] for j in jobs])
    for i in range(0, len(jobs), B):
        chunk_logits, chunk_att = _forward(model, X_replayed[i:i + B])
        logit_chunks_replayed.append(chunk_logits)
        att_chunks_replayed.append(chunk_att[ih_layer][:, ih_head])
    logits_replayed, att_replayed = torch.cat(logit_chunks_replayed), torch.cat(att_chunks_replayed)
    for ji, j in enumerate(jobs):
        b, q, cps = j["b"], j["q"], j["cps"]
        x_before, x_after = X_abstract[b], j["ta"]
        hist_before, hist_after = ([int(x_before[pos]) - VAL0 for pos in cps],
                                   [int(x_after[pos]) - VAL0 for pos in cps])
        lag_next = j["lag"]
        lag_held = lag_next if isinstance(lag_next, str) else lag_next - 1
        att_before, att_after = att[ih_layer][b, ih_head, q].numpy(), att_replayed[ji, q].numpy()
        if j["Rn"] is not None:
            add("net", lag_next, (logits_replayed[ji, q, value_ids[b]].softmax(-1)
                                  - logits[b, q, value_ids[b]].softmax(-1)).numpy(), j["Rn"])
            add("opt", lag_next, D.predictive(cond, hist_after) - D.predictive(cond, hist_before), j["Rn"])
            add("out", lag_next, (frames.decoded(att_after, x_after, cps, VAL0, NV)
                                  - frames.decoded(att_before, x_before, cps, VAL0, NV)), j["Rn"])
        if j["Rc"] is not None:
            held_after = frames.decoded(att_after, x_after, cps[:-1], VAL0,
                                        NV) / max(1 - att_after[cps[-1]], 1e-6)
            held_before = (frames.decoded(att_before, x_before, cps[:-1], VAL0, NV)
                           / max(1 - att_before[cps[-1]], 1e-6))
            add("centre", lag_held, held_after - held_before, j["Rc"])
            add("opt_centre", lag_held,
                D.predictive(cond, hist_after[:-1]) - D.predictive(cond, hist_before[:-1]), j["Rc"])
    kappa = {name: {lag: frames.kappa(np.array(v[0]), np.array(v[1]), scaled=True) for lag, v in lags.items()}
             for name, lags in pairs.items()}
    return dict(cond=cond, induction=induction.tolist(), ih=[int(ih_layer), int(ih_head)],
                ih_score=float(induction[ih_layer, ih_head]), nll_net=float(np.mean(nll_net)),
                nll_opt=float(np.mean(nll_opt)), profiles=profiles, kappa=kappa, n_jobs=len(jobs))


def measure(size, rev):
    """Every measurement of one checkpoint."""
    model, tok = load_model(size, rev)
    pool = words.word_pool(tok, "pythia", 3000)
    prefix = tok("Words:").input_ids
    prefix_matching, previous, loss_first, loss_second = prefix_scores(model, pool, prefix)
    out = dict(rev=rev, prefix=prefix_matching.tolist(), prev=previous.tolist(), loss_first=float(loss_first),
               loss_second=float(loss_second), conds={})
    for cond in ("stable", "noisy", "drift"):
        out["conds"][cond] = occurrence_run(model, pool, prefix, cond)
    return out


def tapcheck(size, rev):
    """The NeoXTap against the model's logits, and the mixing lemma at the noisy rule's IH."""
    model, tok = load_model(size, rev)
    pool = words.word_pool(tok, "pythia", 3000)
    prefix = tok("Words:").input_ids
    n_prefix = len(prefix)
    ih_layer, ih_head = settings.load("pretrained/pythia", size, rev)["conds"]["noisy"]["ih"]
    rng = np.random.default_rng(5)
    seqs = [gen.sequence("noisy", rng) for _ in range(12)]
    wmaps = [words.word_map(pool, rng) for _ in range(12)]
    X = np.stack([words.to_words(s["toks"], wmap, prefix) for s, wmap in zip(seqs, wmaps)])
    picks = []
    for s in seqs:
        candidates = [(q + n_prefix, [x + n_prefix for x in cps]) for q, k, cps in D.queries(s["toks"])
                      if len(cps) >= 2]
        q, cps = candidates[len(candidates) // 2]
        picks.append((q, cps[-1]))
    query, newest = torch.tensor([pick[0] for pick in picks]), torch.tensor([pick[1] for pick in picks])
    x = torch.as_tensor(X)
    with torch.no_grad():
        reference = model(input_ids=x, use_cache=False).logits
        with taps.NeoXTap(model):
            tapped = model(input_ids=x, use_cache=False).logits
    res = dict(rev=rev, ih=[ih_layer, ih_head], logits_max_abs_diff=float((reference - tapped).abs().max()),
               mus=[-4, -2, 0, 2, 4])

    def run(mu, output_at_centre=False):
        """The logits at the queries and the IH's records, under bias mu (its output set to the held
        value)."""
        with torch.no_grad():
            with taps.NeoXTap(model, query, newest, mu, ih_layer, ih_head, output_at_centre) as tap:
                logits = model(input_ids=x, use_cache=False).logits
        return logits[torch.arange(12), query], tap.rec

    logits0, rec0 = run(0.0)
    held0 = rec0["centre"]
    logits_fixed0, _ = run(0.0, True)
    deviations, fixed_moves = [], []
    for mu in res["mus"]:
        logits, rec = run(float(mu))
        deviations.append(float(frames.mixing_deviation(rec["out"], rec["a"], rec["v"], held0,
                                                        rec0["out"]).max()))
        logits_fixed, _ = run(float(mu), True)
        fixed_moves.append(float((logits_fixed - logits_fixed0).abs().max()))
    res.update(max_rel_dev_from_form=max(deviations), max_abs_logit_move_with_output_at_centre=fixed_moves,
               a_at_mu=[float(run(float(mu))[1]["a"].median()) for mu in res["mus"]])
    return res


def run():
    """Every checkpoint of both models (downloads them; about 1-2 hours on a laptop CPU)."""
    jobs = [(size, rev) for size in SIZES for rev in REVS[size]]
    settings.run_tasks(measure, jobs, "pretrained/pythia", procs=1)
    settings.run_tasks(tapcheck, jobs, "pretrained/pythia_tapcheck", procs=1)
    from . import valuespace

    settings.run_tasks(valuespace.pythia, jobs, "pretrained/pythia_valuespace", procs=1)


def available(size):
    """The checkpoints of one size whose measurement and tap check are both cached."""
    return [rev for rev in REVS[size] if settings.cached("pretrained/pythia", size, rev)
            and settings.cached("pretrained/pythia_tapcheck", size, rev)]


def centre_kappa(size, rev, cond, field="k", form="E2"):
    """κ of the IH's centre through its value map at one checkpoint and rule (valuespace.py's; form 'E2', the
    primary one, or 'T'; field 'cov': its coverage of the cause); None where it is not cached."""
    if not settings.cached("pretrained/pythia_valuespace", size, rev):
        return None
    entry = settings.load("pretrained/pythia_valuespace", size, rev)["conds"][cond]
    return next(iter(entry["heads"].values()))[form][field]


def frame_rows(size):
    """Figure 5's Pythia panel: per checkpoint, the lemma's deviation, the gain, the induction score and κ
    of the IH's centre through its value map and of its decoded held value, against the optimal held
    value's (noisy rule, the trigger's value changed)."""
    rows = []
    for rev in available(size):
        check = settings.load("pretrained/pythia_tapcheck", size, rev)
        noisy = settings.load("pretrained/pythia", size, rev)["conds"]["noisy"]
        kappa_held, kappa_optimal = ((noisy["kappa"].get("centre") or {}).get("map0"),
                                     (noisy["kappa"].get("opt_centre") or {}).get("map0"))
        rows.append(dict(step=max(int(rev[4:]), 1), dev=check["max_rel_dev_from_form"], a=gain_at_rest(check),
                         ind=noisy["ih_score"], kc=centre_kappa(size, rev, "noisy"),
                         kd=None if kappa_held is None else kappa_held["k"],
                         ko=None if kappa_optimal is None else kappa_optimal["k"]))
    return sorted(rows, key=lambda r: r["step"])


def report():
    """The tables behind §6.1's Pythia paragraph."""
    lag = dict(stable="map0", noisy="map0", drift="1")
    for size in SIZES:
        revs = available(size)
        if not revs:
            print(f"pythia-{size}: no cached results (set TRACKING_PRETRAINED=1 to compute them)")
            continue
        print(f"pythia-{size}-deduped: the IH (layer, head), its induction score and gain; "
              "κ of its centre through its value")
        print("map (κ_E2, coverage; κ with the input's response from its word swapped in the unchanged "
              "sequence) / of its held")
        print("value decoded from attention [the optimal held value] per rule; the largest")
        print("relative deviation from the mixing form; the logits' largest move with μ when the head's "
              "output is set to its")
        print("held value; the tap's logit error.")
        for rev in revs:
            d = settings.load("pretrained/pythia", size, rev)
            check = settings.load("pretrained/pythia_tapcheck", size, rev)
            cells = []
            for cond in ("stable", "noisy", "drift"):
                rule = d["conds"][cond]
                kappa_held = (rule["kappa"].get("centre") or {}).get(lag[cond])
                kappa_optimal = (rule["kappa"].get("opt_centre") or {}).get(lag[cond])
                kappa_centre, coverage = centre_kappa(size, rev, cond), centre_kappa(size, rev, cond, "cov")
                kappa_t = centre_kappa(size, rev, cond, form="T")
                cells.append(f"{cond} {rule['ih']} {rule['ih_score']:.2f} "
                             f"κ_E2 {float('nan') if kappa_centre is None else kappa_centre:.2f} "
                             f"({float('nan') if coverage is None else coverage:.2f}; "
                             f"{float('nan') if kappa_t is None else kappa_t:.2f}) / "
                             f"{kappa_held['k'] if kappa_held else float('nan'):.2f} "
                             f"[{kappa_optimal['k'] if kappa_optimal else float('nan'):.2f}]")
            print(f"  {rev:>10s}  gain {gain_at_rest(check):.3f}  dev {check['max_rel_dev_from_form']:.1e}  "
                  f"at H {max(check['max_abs_logit_move_with_output_at_centre']):.1e}  "
                  f"tap {check['logits_max_abs_diff']:.1e}  "
                  + " | ".join(cells))
