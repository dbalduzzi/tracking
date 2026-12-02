"""Experiment 8 (explaining a chain of statements): the measurements of one checkpoint (`measure`, cached as
exp8/measure) and the split by statement order (`order_split`, exp8/order_split).

Items: two-hop queries [Q2, A] after a fresh context (one query per sequence; answer predicted at A's
position q). Positions: B_obj = the object of A's one-hop statement (B); C_obj = the object of B's statement
(C); SC_obj = the object of A's shortcut statement (shortcut condition).
Per head: attention from q to B_obj (hop-1 score), to C_obj (hop-2 score), to SC_obj (shortcut score);
attention from B_obj to C_obj (pre-computation at the bridge). Network: accuracy over the episode's
entities.
Interventions on the context (positions unchanged):
  (a) cause: A's statement A->B becomes A->B' (and A's shortcut ->f(B') where present): chain answer
      C' = f(B')
  [all three by swapping two statements' objects, so that every entity keeps its count in the context]
  (b) intermediate alone: B's statement B->C becomes B->C'' (A's statement and shortcut untouched): chain
      answer C''
  (c) shortcut alone: A's shortcut ->C* (chain untouched): chain answer C, shortcut answer C*
Tracking (Definition 3, as in Experiment 1): E (∂_u p_t; for a head, ∂_u x̂_t) = change of the entity
probabilities (network) or of a head's held value, decoded from its attention as sum_j a_j onehot(x_j) over
entity tokens; R (∂_u x_t) = the change of the answer it should follow (network: the chain's answer; hop-1
heads: B; hop-2 heads: C). kappa = 1 - sum||E-R||^2 / sum||R||^2. At the final checkpoint also:
Q-composition by patching, the mixing lemma on the hop heads, recombination tests, one- and three-hop
accuracy."""

import numpy as np
import torch

from .. import frames
from . import data as D
from .train import load

NI = 200  # items per measurement
ENT = slice(0, D.N_ENT)  # the entity tokens
SATURATED = 0.999  # a hop head's gain above this leaves it no held value (left out of the lemma's check)


def items(shortcut, n=NI, kind="cycle", seed=1234, k=2):
    """n items of k-hop questions: dicts with the sequence, A, B, C, the answer, the query position q, the
    positions above and, for the cycles, the swaps that make the interventions (a), (b) and (c).
    Interventions are swaps of two statements' objects, so every entity keeps its count in the context."""
    rng = np.random.default_rng([seed, int(shortcut), 0 if kind == "cycle" else 1, k])
    out = []
    for _ in range(n):
        ents, f = D.mapping(rng, kind)
        toks, where = D.context(f, ents, rng, shortcut=shortcut)
        A = int(rng.choice(ents))
        B = f[A]
        C = f[B]
        ans = D.hop(f, A, k)
        seq = toks + [D.QTOK[k], A]
        it = dict(seq=seq, A=A, B=B, C=C, ans=ans, q=len(seq) - 1, f=f, ents=ents, where=where,
                  B_obj=where[("one", A)] + 1, C_obj=where[("one", B)] + 1)
        if shortcut:
            it["SC_obj"] = where[("sc", A)] + 2
        if kind == "cycle":
            inv = {v: u for u, v in f.items()}
            others = [e for e in ents if e not in (A, B, C)]
            # (a) A->B' by swapping with E->B' (E = f^-1(B')); chain answer f(B')
            Bp = int(rng.choice([e for e in others if f[e] != C and inv[e] not in (A, B)]))
            it["Bp"] = Bp
            it["Cp"] = f[Bp]
            it["Cp_obj"] = where[("one", Bp)] + 1
            it["swap_a"] = (where[("one", A)] + 1, where[("one", inv[Bp])] + 1)
            # (b) B->C'' by swapping with D->C'' (D = f^-1(C''), D not A, B); chain answer C''
            Cpp = int(rng.choice([e for e in others if inv[e] not in (A, B)]))
            it["Cpp"] = Cpp
            it["swap_b"] = (where[("one", B)] + 1, where[("one", inv[Cpp])] + 1)
            if shortcut:
                # (a) keeps the shortcut consistent: A's shortcut object becomes f(B'), swapped with the
                # shortcut that held it
                inv2 = {D.hop(f, u, 2): u for u in ents}
                it["swap_a_sc"] = (where[("sc", A)] + 2, where[("sc", inv2[f[Bp]])] + 2)
                # (c) A's shortcut -> C* by swapping with the shortcut G -> C*
                Cs = int(rng.choice([e for e in others if inv2[e] != A and e != Cpp]))
                it["Cs"] = Cs
                it["swap_c"] = (where[("sc", A)] + 2, where[("sc", inv2[Cs])] + 2)
        out.append(it)
    return out


def variant(it, which):
    """The item's sequence with intervention `which` ('a', 'b' or 'c') made."""
    seq = list(it["seq"])
    pairs = [it["swap_" + which]] + ([it["swap_a_sc"]] if which == "a" and "swap_a_sc" in it else [])
    for i, j in pairs:
        seq[i], seq[j] = seq[j], seq[i]
    return seq


def run(model, seqs, **kw):
    """The logits, the per-layer records and the tokens of the sequences, with the hooks kw."""
    X = torch.as_tensor(np.array(seqs))
    rec = {}
    with torch.no_grad():
        logits = model(X, rec=rec, **kw)
    return logits, rec, X


def probs_at(logits, its):
    """The probabilities of the entities at each item's query."""
    q = torch.tensor([it["q"] for it in its])
    return logits[torch.arange(len(its)), q].softmax(-1)[:, ENT].numpy()


def held(rec, X, its, l, h):
    """Head (l,h)'s held value at q, decoded: sum_j a_j onehot(x_j) over entity tokens."""
    B = len(its)
    q = torch.tensor([it["q"] for it in its])
    att_q = rec[l]["a"][torch.arange(B), h, q]          # (B,T)
    entity = torch.nn.functional.one_hot(X.clamp(max=D.N_ENT), D.N_ENT + 1)[..., :D.N_ENT].float()
    # entity (B, T, N_ENT): each token's entity, one-hot
    return (att_q[..., None] * entity).sum(1).numpy()


def onehot(idx):
    """One-hot rows (len(idx), N_ENT)."""
    out = np.zeros((len(idx), D.N_ENT))
    out[np.arange(len(idx)), idx] = 1
    return out


def att(rec, its, l, h, src, dst):
    """Head (l, h)'s mean attention from each item's position src to its position dst (keys of the items)."""
    B = len(its)
    source = torch.tensor([it[src] if isinstance(src, str) else src for it in its])
    target = torch.tensor([it[dst] for it in its])
    return float(rec[l]["a"][torch.arange(B), h, source, target].mean())


def core(model, its, shortcut):
    """The accuracy, every head's scores, the hop heads, and the interventions (a), (b) and, with shortcuts,
    (c): how often the answer follows them and κ of the network and of every head's held value."""
    n_layers, n_heads = len(model.blocks), model.n_heads
    logits, rec, X = run(model, [it["seq"] for it in its])
    probs_before = probs_at(logits, its)
    out = dict(acc=float((probs_before.argmax(1) == np.array([it["ans"] for it in its])).mean()))
    scores = {}
    for l in range(n_layers):
        for h in range(n_heads):
            head = dict(hop1=att(rec, its, l, h, "q", "B_obj"), hop2=att(rec, its, l, h, "q", "C_obj"),
                        pre=att(rec, its, l, h, "B_obj", "C_obj"))
            if shortcut:
                head["sc"] = att(rec, its, l, h, "q", "SC_obj")
            scores[f"{l}.{h}"] = head
    out["heads"] = scores
    hop1_head = max(scores, key=lambda k: scores[k]["hop1"])
    hop2_head = max(scores, key=lambda k: scores[k]["hop2"])
    out["hop1_head"], out["hop2_head"] = hop1_head, hop2_head
    if shortcut:
        out["sc_head"] = max(scores, key=lambda k: scores[k]["sc"])
    held_before = {k: held(rec, X, its, *map(int, k.split("."))) for k in scores}
    interventions = {}
    for which in (("a", "b", "c") if shortcut else ("a", "b")):
        out_which = _intervention(model, its, which, shortcut, scores, probs_before, held_before)
        interventions[which] = out_which
    out["interventions"] = interventions
    return out


def _intervention(model, its, which, shortcut, scores, probs_before, held_before):
    """One intervention: how often the answer follows the chain and the shortcut, κ of the network against
    the chain's answer, and per head κ of its held value as a first hop (against B) and a second (against
    C)."""
    its_which = [dict(it, seq=variant(it, which)) for it in its]
    logits, rec, X = run(model, [it["seq"] for it in its_which])
    probs_after = probs_at(logits, its)
    old = np.array([it["C"] for it in its])
    new_chain = np.array([it["Cp"] if which == "a" else it["Cpp"] if which == "b" else it["C"] for it in its])
    out = dict(follow_chain=float((probs_after.argmax(1) == new_chain).mean()),
               stay_old=float((probs_after.argmax(1) == old).mean()))
    rows = np.arange(len(its))
    if which == "c":
        shortcut_answer = np.array([it["Cs"] for it in its])
        out["follow_shortcut"] = float((probs_after.argmax(1) == shortcut_answer).mean())
        out["shift_to_shortcut"] = float((probs_after[rows, shortcut_answer]
                                          - probs_before[rows, shortcut_answer]).mean())
    if which == "b" and shortcut:
        out["shift_to_chain"] = float((probs_after[rows, new_chain] - probs_before[rows, new_chain]).mean())
    Rn = onehot(new_chain) - onehot(old)
    out["kappa_net_chain"] = frames.kappa(probs_after - probs_before, Rn)
    per_head = {}
    for k in scores:
        held_change = held(rec, X, its, *map(int, k.split("."))) - held_before[k]
        if which == "a":
            R1 = onehot(np.array([it["Bp"] for it in its])) - onehot(np.array([it["B"] for it in its]))
            R2 = onehot(np.array([it["Cp"] for it in its])) - onehot(old)
        elif which == "b":
            R1 = np.zeros_like(Rn)
            R2 = onehot(new_chain) - onehot(old)
        else:
            R1 = np.zeros_like(Rn)
            R2 = np.zeros_like(Rn)
        per_head[k] = dict(k_as_hop1=frames.kappa(held_change, R1), k_as_hop2=frames.kappa(held_change, R2),
                           move=float((held_change ** 2).sum(1).mean()))
    out["heads"] = per_head
    return out


def patching(model, its, hop1_head, hop2_head):
    """Q-composition: the hop-1 head's output at q, taken from the run with A->B', patched into the clean run.
    Does the hop-2 head's attention move from C_obj to C'_obj, and the prediction from C to C'?"""
    l1, head1 = map(int, hop1_head.split("."))
    l2, head2 = map(int, hop2_head.split("."))
    q = torch.tensor([it["q"] for it in its])
    rows = torch.arange(len(its))
    _, rec_a, _ = run(model, [variant(it, "a") for it in its])
    donor = rec_a[l1]["o"][rows, head1, q].clone()

    def patch(o):
        """The hop-1 head's output at q replaced by the donor's."""
        o = o.clone()
        o[rows, head1, q] = donor
        return o

    def zero(o):
        """The hop-1 head's output at q set to zero."""
        o = o.clone()
        o[rows, head1, q] = 0.0
        return o
    res = {}
    for name, opatch in (("clean", None), ("patched", patch), ("ablated", zero)):
        logits, rec, X = run(model, [it["seq"] for it in its], opatch={l1: opatch} if opatch else None)
        probs = probs_at(logits, its)
        att_hop2 = rec[l2]["a"][rows, head2, q]
        res[name] = dict(att_hop2_to_C=float(att_hop2[rows,
                                                      torch.tensor([it["C_obj"] for it in its])].mean()),
                         att_hop2_to_Cp=float(att_hop2[rows,
                                                       torch.tensor([it["Cp_obj"] for it in its])].mean()),
                         pred_C=float((probs.argmax(1) == np.array([it["C"] for it in its])).mean()),
                         pred_Cp=float((probs.argmax(1) == np.array([it["Cp"] for it in its])).mean()))
    # direct write of the hop-1 head: does it promote B or C?
    logits, rec, X = run(model, [it["seq"] for it in its])
    o = rec[l1]["o"][rows, head1, q]
    writes = model.head_out_to_logits(l1, head1, o)[:, ENT]

    def mean_rank(tokens):
        """The mean rank of the tokens among the hop-1 head's direct logits (0 the highest)."""
        return float((writes.argsort(1, descending=True) == torch.tensor(tokens)[:, None]).float().argmax(1)
                     .float().mean())

    res["hop1_direct_rank_B"] = mean_rank([it["B"] for it in its])
    res["hop1_direct_rank_C"] = mean_rank([it["C"] for it in its])
    return res


def lemma(model, its, head, target):
    """Mixing lemma on a head ('l.h') at q for a bias on its logit to the target position (C_obj or B_obj)."""
    l, h = map(int, head.split("."))
    X = torch.as_tensor(np.array([it["seq"] for it in its]))
    B, T = X.shape
    q = [it["q"] for it in its]
    c = [it[target] for it in its]
    rows = torch.arange(B)

    def run_biased(mu, vfix=None):
        """The head's output, gain and value at q under bias mu (the value at the target set to vfix)."""
        bias = torch.zeros(B, T, T)
        bias[rows, q, c] = mu
        vpatch = None
        if vfix is not None:
            def patch(v):
                v = v.clone()
                v[rows, h, c] = vfix
                return v
            vpatch = {l: patch}
        rec = {}
        with torch.no_grad():
            model(X, rec=rec, bias={(l, h): bias}, vpatch=vpatch)
        layer = rec[l]
        return layer["o"][rows, h, q], layer["a"][rows, h, q, c], layer["v"][rows, h, c]
    o0, a0, v0 = run_biased(0.0)
    ok = a0 < SATURATED
    held = (o0 - a0[:, None] * v0) / (1 - a0[:, None]).clamp_min(1e-6)
    o_fixed0, _, _ = run_biased(0.0, held)
    deviations, fixed_moves, moves = [], [], []
    for mu in (-4.0, -2.0, 2.0, 4.0):
        o, a, v = run_biased(mu)
        deviations.append(float(((o - (held + a[:, None] * (v - held))).norm(dim=1)
                                 / o0.norm(dim=1).clamp_min(1e-9))[ok].max()))
        moves.append(float(((o - o0).norm(dim=1) / o0.norm(dim=1).clamp_min(1e-9))[ok].median()))
        o_fixed, _, _ = run_biased(mu, held)
        fixed_moves.append(float(((o_fixed - o_fixed0).norm(dim=1)
                                  / o_fixed0.norm(dim=1).clamp_min(1e-9))[ok].max()))
    return dict(max_dev=max(deviations), max_zero_move=max(fixed_moves), median_move=moves,
                a_median=float(a0.median()), leverage_median=float((a0 * (1 - a0)).median()),
                n_saturated=int((~ok).sum()))


def acc_k(model, shortcut, k, kind="cycle", n=NI):
    """The accuracy on n fresh k-hop items ('func': on unseen structures, the recombination test)."""
    its = items(shortcut, n=n, kind=kind, seed=77, k=k)
    logits, rec, X = run(model, [it["seq"] for it in its])
    probs = probs_at(logits, its)
    return float((probs.argmax(1) == np.array([it["ans"] for it in its])).mean())


def onehop_heads(model, shortcut):
    """On one-hop items [Q1, A]: per head, attention from q to the object of A's statement (B_obj)."""
    its = items(shortcut, n=NI, seed=4321, k=1)
    logits, rec, X = run(model, [it["seq"] for it in its])
    probs = probs_at(logits, its)
    scores = {f"{l}.{h}": att(rec, its, l, h, "q", "B_obj") for l in range(len(model.blocks))
              for h in range(model.n_heads)}
    best = max(scores, key=scores.get)
    return dict(acc1=float((probs.argmax(1) == np.array([it["ans"] for it in its])).mean()), head=best,
                score=scores[best], all=scores)


def measure(cond, arch, L, seed, steps, step):
    """Every measurement of checkpoint `step` of a run of `steps` updates (at the last: also the accuracy by
    number of hops, recombination, and the patching of the first hop head)."""
    final = step == steps
    model = load(cond, arch, L, seed, step)
    shortcut = cond == "shortcut"
    its = items(shortcut)
    out = dict(cond=cond, arch=arch, L=L, seed=seed, step=step)
    out.update(core(model, its, shortcut))
    out["onehop"] = onehop_heads(model, shortcut)
    if final:
        out["acc_by_k"] = {k: acc_k(model, shortcut, k) for k in (1, 2, 3)}
        out["recomb_func"] = {k: acc_k(model, shortcut, k, kind="func") for k in (1, 2)}
        if shortcut:  # recombination: the shortcut-trained network on episodes without shortcuts
            out["recomb_no_shortcut"] = {k: acc_k(model, False, k) for k in (1, 2)}
            no_shortcut = core(model, items(False), False)
            out["no_shortcut_core"] = dict(acc=no_shortcut["acc"], hop1_head=no_shortcut["hop1_head"],
                                           hop2_head=no_shortcut["hop2_head"],
                                           b=no_shortcut["interventions"]["b"]["follow_chain"])
        out["patching"] = patching(model, its, out["hop1_head"], out["hop2_head"])
    out["lemma_hop2"] = lemma(model, its, out["hop2_head"], "C_obj")
    out["lemma_hop1"] = lemma(model, its, out["hop1_head"], "B_obj")
    return out


def order_split(cond, arch, L, seed, step):
    """Two-hop accuracy, and how often the answer follows a moved intermediate, split by whether B's
    statement comes before A's or after it (600 items). A head at B in A's statement can carry C back
    only when B's statement comes first, under causal attention; a chain at the question has no such
    constraint."""
    model = load(cond, arch, L, seed, step)
    its = items(cond == "shortcut", n=600, seed=555)
    logits, rec, X = run(model, [it["seq"] for it in its])
    right = probs_at(logits, its).argmax(1) == np.array([it["ans"] for it in its])
    first = np.array([it["C_obj"] < it["B_obj"] for it in its])
    logits_b, _, _ = run(model, [variant(it, "b") for it in its])
    follows_b = probs_at(logits_b, its).argmax(1) == np.array([it["Cpp"] for it in its])
    return dict(acc_B_first=float(right[first].mean()), acc_B_after=float(right[~first].mean()),
                follow_b_B_first=float(follows_b[first].mean()),
                follow_b_B_after=float(follows_b[~first].mean()),
                n_first=int(first.sum()))
