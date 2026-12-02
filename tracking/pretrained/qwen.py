"""Experiment 1 (induction heads) in Qwen2.5-0.5B: its induction heads in occurrence time.

`heads` (cached as pretrained/qwen_heads): on 32 sequences of 40 random one-token words repeated once, after
"Words:", every head's prefix-matching score (attention from the second occurrence of a word to the word
after its first), previous-token score, and copying (what the head writes, as direct logits on the
sequence's words: how often the correct next word is the top one, and its standardised logit). Induction
heads: prefix matching of at least 0.5; copying induction heads: also the correct word on top at least 0.4
of the time.

`induction(cond)` (cached as pretrained/qwen_induction): on the small networks' test sequences of a rule
written in words (48), per induction head: its induction score, its attention by age against the optimal
linear coefficients, its gain a_new = a_τ and saturation, the clock (log attention regressed on age and on
token distance within queries), and tracking of its decoded prediction ('out_<head>'), its held value
('centre_<head>') and what a copying head writes ('dla_<head>', κ_s); the network ('net') and the optimum
('opt', 'opt_centre'); and the mixing lemma at each copying head (16 queries): its output against
v<τ + a_τ(μ)(v_τ − v<τ), and the logits with its output at the query set to H. 'space2', 'space6',
'space12' are the spacing test: drifting sequences with 2, 6 and 12 active triggers (attention by age
only). The induction heads' centres measured through their value maps (κ_E, the primary measure of their
tracking; the decoded 'centre_<head>' is the secondary one) are valuespace.py's, cached as
pretrained/qwen_valuespace. `report` prints the tables.
"""

import numpy as np
import torch

from .. import frames, settings, taps
from ..induction import data as D
from ..induction import gen
from ..induction.measure import tracking_jobs
from . import words

MODEL = "Qwen/Qwen2.5-0.5B"
RULES = ("stable", "noisy", "drift", "antirep3", "alternate")
SPACINGS = ("space2", "space6", "space12")
NV = D.N_VALS
VAL0 = int(D.VALS[0])
PREFIX_MATCHING_MIN = 0.5  # an induction head: prefix matching at least this (Appendix C)
COPYING_TOP1_MIN = 0.4  # a copying induction head: the correct word on top at least this often


def lm():
    """The model, its tokenizer, its pool of one-token words and the token ids of the prefix "Words:"."""
    model, tok = taps.load(MODEL)
    return model, tok, words.word_pool(tok, "qwen", 4000), tok("Words:").input_ids


def heads(n=40, B=16, reps=2):
    """Every head's prefix-matching, previous-token and copying scores."""
    model, tok, pool, prefix = lm()
    n_prefix = len(prefix)
    n_layers, n_heads = len(model.model.layers), model.config.num_attention_heads
    rng = np.random.default_rng(11)
    prefix_matching, previous, top, z = (np.zeros((n_layers, n_heads)) for _ in range(4))
    count = 0
    loss_first, loss_second = [], []
    for _ in range(reps):
        random_words = np.stack([np.array(pool)[rng.choice(len(pool), n, replace=False)] for _ in range(B)])
        X = np.concatenate([np.tile(prefix, (B, 1)), random_words, random_words], 1)
        logits, att, cap = taps.run_captured(model, X)
        second = np.arange(n_prefix + n, n_prefix + 2 * n - 1)
        logprobs = logits.log_softmax(-1)
        for b in range(B):
            for t in range(n_prefix, n_prefix + 2 * n - 1):
                (loss_first if t < n_prefix + n - 1 else loss_second).append(
                    -float(logprobs[b, t, X[b, t + 1]]))
        for l in range(n_layers):
            after_first = np.arange(n_prefix + 1, n_prefix + 2 * n)
            prefix_matching[l] += att[l][:, :, second, second - n + 1].mean((0, 2)).numpy()
            previous[l] += att[l][:, :, after_first, after_first - 1].mean((0, 2)).numpy()
        for b in range(B):
            ids = torch.as_tensor(random_words[b])
            for t in second[::4]:
                correct = int(np.where(random_words[b] == X[b, t + 1])[0][0])
                for l in range(n_layers):
                    for h in range(n_heads):
                        writes = taps.head_dla(model, cap, l, h, b, int(t), ids)
                        top[l, h] += float(int(torch.argmax(writes)) == correct)
                        z[l, h] += float((writes[correct] - writes.mean()) / (writes.std() + 1e-9))
                count += 1
    prefix_matching, previous, top, z = prefix_matching / reps, previous / reps, top / count, z / count
    return dict(model=MODEL, n=n, prefix=prefix_matching.tolist(), prev=previous.tolist(),
                copy_top1=top.tolist(),
                copy_z=z.tolist(), loss_first=float(np.mean(loss_first)),
                loss_second=float(np.mean(loss_second)))


def induction_heads():
    """The induction heads (prefix matching ≥ 0.5) and the copying ones among them (top-1 copying ≥ 0.4),
    as (layer, head) lists."""
    scores = settings.load("pretrained/qwen_heads", "result")
    prefix_matching, top = np.array(scores["prefix"]), np.array(scores["copy_top1"])
    ih_heads = [(l, k) for l in range(prefix_matching.shape[0]) for k in range(prefix_matching.shape[1])
                if prefix_matching[l, k] >= PREFIX_MATCHING_MIN]
    return ih_heads, [(l, k) for (l, k) in ih_heads if top[l, k] >= COPYING_TOP1_MIN]


def induction(cond, n_test=48):
    """The induction heads in occurrence time on one rule (or one spacing) written in words."""
    model, tok, pool, prefix = lm()
    n_prefix = len(prefix)
    ih_heads, copying_heads = induction_heads()
    rule = "drift" if cond.startswith("space") else cond
    old = D.N_ACTIVE
    if cond.startswith("space"):
        D.N_ACTIVE = int(cond[5:])
    try:
        rng = np.random.default_rng([4242, len(cond), sum(map(ord, cond))])
        seqs = [gen.sequence(rule, rng) for _ in range(n_test)]
        wmaps = [words.word_map(pool, rng) for _ in range(n_test)]
    finally:
        D.N_ACTIVE = old
    X_abstract = np.stack([np.concatenate([np.full(n_prefix, -1), s["toks"]]) for s in seqs])
    X_words = np.stack([words.to_words(s["toks"], wmap, prefix) for s, wmap in zip(seqs, wmaps)])
    Q = [[(q + n_prefix, k, [c + n_prefix for c in cps]) for q, k, cps in D.queries(s["toks"])] for s in seqs]
    value_ids = [torch.as_tensor(wmap[VAL0:VAL0 + NV]) for wmap in wmaps]
    batch = 8
    names = [f"L{l}H{h}" for l, h in ih_heads]
    nll_net, nll_opt, nll_full = [], [], []
    score = {name: 0.0 for name in names}
    by_n = {name: {} for name in names}
    gains = {name: [] for name in names}
    clock = {name: [] for name in names}
    n_queries = 0
    for i in range(0, n_test, batch):
        logits, att, _ = taps.run_captured(model, X_words[i:i + batch])
        for row in range(logits.shape[0]):
            b = i + row
            for q, k, cps in Q[b]:
                if q + 1 >= X_words.shape[1]:
                    continue
                hist = [int(X_abstract[b, pos]) - VAL0 for pos in cps]
                nxt = int(X_abstract[b, q + 1]) - VAL0
                value_probs = logits[row, q, value_ids[b]].softmax(-1)
                nll_net.append(-float(torch.log(value_probs[nxt] + 1e-12)))
                nll_full.append(-float(logits[row, q].log_softmax(-1)[X_words[b, q + 1]]))
                nll_opt.append(-float(np.log(D.predictive(rule, hist)[nxt])))
                if cps:
                    n_queries += 1
                for (l, h), name in zip(ih_heads, names):
                    att_row = att[l][row, h, q].numpy()
                    if cps:
                        score[name] += float(att_row[cps].sum())
                    if len(cps) >= 2:
                        by_age = att_row[cps][::-1]
                        by_n[name].setdefault(len(cps), []).append(by_age / max(by_age.sum(), 1e-12))
                        gains[name].append(float(att_row[cps[-1]]))
                        ages = np.arange(1, len(cps) + 1)
                        distances = np.array([q - pos for pos in cps[::-1]], float)
                        log_att = np.log(np.maximum(by_age, 1e-12))
                        clock[name].append((log_att - log_att.mean(), ages - ages.mean(),
                                            distances - distances.mean()))
    out = dict(cond=cond, gcond=rule, n_test=n_test, IH=names,
               copying=[f"L{l}H{h}" for l, h in copying_heads],
               nll_net=float(np.mean(nll_net)), nll_opt=float(np.mean(nll_opt)),
               nll_full_vocab=float(np.mean(nll_full)), nll_uniform=float(np.log(NV)))
    out["heads"] = {}
    for name in names:
        rows = []
        for n, v in sorted(by_n[name].items()):
            if len(v) >= 5 and n <= 8:
                optimal = words.optimal_coefficients(rule, n)
                rows.append(dict(n=n, head=np.mean(v, 0).tolist(),
                                 opt=None if optimal is None else optimal.tolist(),
                                 count=len(v)))
        head_gains = np.array(gains[name]) if gains[name] else np.zeros(1)
        out["heads"][name] = dict(induction=score[name] / max(n_queries, 1),
                                  a_new_mean=float(head_gains.mean()),
                                  sat_closed=float(np.mean(head_gains < 0.02)),
                                  sat_open=float(np.mean(head_gains > 0.98)),
                                  lev_mean=float(np.mean(head_gains * (1 - head_gains))), profiles=rows,
                                  clock=_clock(clock[name]))
    if cond.startswith("space"):
        return out
    jobs = tracking_jobs(rule, seqs, np.random.default_rng([97531, sum(map(ord, cond))]), offset=n_prefix)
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

    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        logits_after, att_after_all, cap_after = taps.run_captured(model, np.stack([j["tw"] for j in chunk]))
        logits_before, att_before_all, cap_before = taps.run_captured(
            model, np.stack([X_words[j["b"]] for j in chunk]))
        for row, j in enumerate(chunk):
            b, q, cps = j["b"], j["q"], j["cps"]
            x_before, x_after = X_abstract[b], j["ta"]
            hist_before, hist_after = ([int(x_before[pos]) - VAL0 for pos in cps],
                                       [int(x_after[pos]) - VAL0 for pos in cps])
            lag_next = j["lag"]
            lag_held = lag_next if isinstance(lag_next, str) else lag_next - 1
            ids = value_ids[b]
            if j["Rn"] is not None:
                add("net", lag_next, logits_after[row, q, ids].softmax(-1).numpy()
                    - logits_before[row, q, ids].softmax(-1).numpy(), j["Rn"])
                add("opt", lag_next, D.predictive(rule, hist_after) - D.predictive(rule, hist_before),
                    j["Rn"])
                for (l, h) in copying_heads:
                    writes_after = taps.head_dla(model, cap_after, l, h, row, q, ids).numpy()
                    writes_before = taps.head_dla(model, cap_before, l, h, row, q, ids).numpy()
                    add(f"dla_L{l}H{h}", lag_next,
                        (writes_after - writes_before) - (writes_after - writes_before).mean(), j["Rn"])
            if j["Rc"] is not None:
                add("opt_centre", lag_held,
                    D.predictive(rule, hist_after[:-1]) - D.predictive(rule, hist_before[:-1]), j["Rc"])
            for (l, h) in ih_heads:
                att_before, att_after = (att_before_all[l][row, h, q].numpy(),
                                         att_after_all[l][row, h, q].numpy())
                if j["Rn"] is not None:
                    response = (frames.decoded(att_after, x_after, cps, VAL0, NV)
                                - frames.decoded(att_before, x_before, cps, VAL0, NV))
                    add(f"out_L{l}H{h}", lag_next, response, j["Rn"])
                if j["Rc"] is not None:
                    held_before = (frames.decoded(att_before, x_before, cps[:-1], VAL0, NV)
                                   / max(1 - att_before[cps[-1]], 1e-6))
                    held_after = (frames.decoded(att_after, x_after, cps[:-1], VAL0, NV)
                                  / max(1 - att_after[cps[-1]], 1e-6))
                    add(f"centre_L{l}H{h}", lag_held, held_after - held_before, j["Rc"])
    out["kappa"] = {name: {lag: frames.kappa(np.array(v[0]), np.array(v[1]), scaled=True)
                           for lag, v in lags.items()} for name, lags in pairs.items()}
    out["n_jobs"] = len(jobs)
    out["lemma"] = _lemma(model, X_words, Q, copying_heads)
    return out


def _clock(rows):
    """Within queries, log attention on each earlier continuation regressed on age, on token distance and on
    both (pooled, centred within each query)."""
    if not rows:
        return None
    y = np.concatenate([row[0] for row in rows])
    x_age = np.concatenate([row[1] for row in rows])
    x_distance = np.concatenate([row[2] for row in rows])

    def r2(cols):
        """R² of the least-squares fit of y on the columns, and its coefficients."""
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        residual = y - X @ beta
        return float(1 - (residual @ residual) / max(y @ y, 1e-12)), beta.tolist()

    r2_age, _ = r2([x_age])
    r2_distance, _ = r2([x_distance])
    r2_both, beta_both = r2([x_age, x_distance])
    return dict(r2_age=r2_age, r2_dist=r2_distance, r2_both=r2_both, coef_age=beta_both[0],
                coef_dist=beta_both[1],
                corr_age_dist=float(np.corrcoef(x_age, x_distance)[0, 1]))


def _lemma(model, X_words, Q, copying_heads, n=16):
    """The mixing lemma in occurrence time at each copying head, on n queries."""
    picks = []
    for b in range(len(X_words)):
        candidates = [(q, cps) for q, k, cps in Q[b] if len(cps) >= 2]
        if candidates:
            q, cps = candidates[len(candidates) // 2]
            picks.append((b, q, cps[-1]))
    picks = picks[:n]
    x = torch.as_tensor(X_words[[pick[0] for pick in picks]])
    query, newest = torch.tensor([pick[1] for pick in picks]), torch.tensor([pick[2] for pick in picks])
    mus = (-4.0, -2.0, 0.0, 2.0, 4.0)
    out = {}
    for (l, h) in copying_heads:
        def run(mu, centre_at_j=None):
            """The logits at the queries and the head's output, gain, value and held value under bias mu
            (its output set to the held value where centre_at_j)."""
            with taps.QwenTap(model, query, newest, mu=mu, layers=[l], rows="answer", bias_heads=[h],
                              centre_at_j=centre_at_j) as tap:
                with torch.no_grad():
                    logits = model(input_ids=x, use_cache=False).logits
            rec = tap.rec[l]
            return (logits[torch.arange(len(picks)), query], rec["out"][:, h], rec["a_j"][:, h],
                    rec["v_j"][:, h],
                    rec["centre"][:, h])

        logits0, o0, a0, v0, held0 = run(0.0)
        logits_fixed0 = run(0.0, centre_at_j={l: [h]})[0]
        deviations, moves, fixed_moves, gains = [], [], [], []
        for mu in mus:
            logits, o, a, v, _ = run(mu)
            deviations.append(float(frames.mixing_deviation(o, a, v, held0, o0).max()))
            moves.append(float(((o - o0).norm(dim=1) / o0.norm(dim=1).clamp_min(1e-9)).median()))
            gains.append(float(a.median()))
            fixed_moves.append(float((run(mu, centre_at_j={l: [h]})[0] - logits_fixed0).abs().max()))
        out[f"L{l}H{h}"] = dict(mus=mus, max_rel_dev_from_form=max(deviations), median_rel_move=moves,
                                max_abs_logit_move_with_output_at_centre=fixed_moves, a_median=gains,
                                n=len(picks))
    return out


def run():
    """Every Qwen measurement of Experiment 1 (downloads the model; about an hour on a laptop CPU)."""
    settings.run_tasks(heads, [()], "pretrained/qwen_heads", procs=1)
    settings.run_tasks(induction, [(c,) for c in RULES + SPACINGS], "pretrained/qwen_induction", procs=1)
    from . import valuespace

    settings.run_tasks(valuespace.qwen, [(c,) for c in RULES], "pretrained/qwen_valuespace", procs=1)


def report():
    """The tables behind §6.1's Qwen paragraph."""
    if not all(settings.cached("pretrained/qwen_induction", c) for c in RULES + SPACINGS):
        print("Qwen2.5-0.5B: no cached results (set TRACKING_PRETRAINED=1 to compute them)")
        return
    lag = dict(stable="map0", noisy="map0", drift="1", antirep3="1", alternate="map0")
    stable = settings.load("pretrained/qwen_induction", "stable")
    print(f"Qwen2.5-0.5B: induction heads {stable['IH']}; copying {stable['copying']}")
    print("Per head: κ_E2 of its centre through its value map (valuespace.py; its coverage of the cause, off "
          "below 0.1;")
    print("T: κ with the input's response from its word swapped in the unchanged sequence), and κ of its held "
          "value decoded")
    print("from attention.")
    for rule in RULES:
        d = settings.load("pretrained/qwen_induction", rule)
        kappa = d["kappa"]
        print(f"-- {rule}: loss over the value words {d['nll_net']:.2f} [optimal {d['nll_opt']:.2f}, uniform "
              f"{d['nll_uniform']:.2f}]; κ net {kappa['net'][next(iter(kappa['net']))]['k']:.2f} "
              f"[opt {kappa['opt'][next(iter(kappa['opt']))]['k']:.2f}]; optimal held value κ "
              f"{(kappa.get('opt_centre') or {}).get(lag[rule], {}).get('k', float('nan')):.2f}")
        value_space = (settings.load("pretrained/qwen_valuespace", rule)["heads"]
                       if settings.cached("pretrained/qwen_valuespace", rule) else {})
        for name in d["IH"]:
            head = d["heads"][name]
            centre = value_space.get(name, {})
            kappa_held = (kappa.get(f"centre_{name}") or {}).get(lag[rule])
            kappa_writes = (kappa.get(f"dla_{name}") or {})
            writes = [v["ks"] for v in kappa_writes.values() if v]
            by_age4 = next((r for r in head["profiles"] if r["n"] == 4), None)
            lemma = d["lemma"].get(name)
            print(f"   {name:7s} score {head['induction']:.2f}  a_new {head['a_new_mean']:.2f}  by age (4) "
                  f"{None if by_age4 is None else np.round(by_age4['head'], 2).tolist()}  κ_E2 "
                  f"{centre.get('E2', {}).get('k', float('nan')):5.2f} (cover "
                  f"{centre.get('E2', {}).get('cov', float('nan')):.2f}; T "
                  f"{centre.get('T', {}).get('k', float('nan')):.2f})  "
                  f"κ dec held {kappa_held['k'] if kappa_held else float('nan'):5.2f}"
                  + (f"  κ_s writes {max(writes):.2f}" if writes else "")
                  + (f"  lemma dev {lemma['max_rel_dev_from_form']:.1e}, logits at H "
                     f"{max(lemma['max_abs_logit_move_with_output_at_centre']):.1e}" if lemma else ""))
    print("Spacing test (drifting rule; 2, 6 and 12 active triggers): attention by age, four earlier "
          "continuations")
    for spacing in SPACINGS:
        d = settings.load("pretrained/qwen_induction", spacing)
        for name in d["copying"]:
            by_age4 = next((r for r in d["heads"][name]["profiles"] if r["n"] == 4), None)
            print(f"   {spacing:8s} {name:7s} "
                  f"{None if by_age4 is None else np.round(by_age4['head'], 2).tolist()}")
