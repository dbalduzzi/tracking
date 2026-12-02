"""Experiment 8 (explaining a chain of statements): the data, two-hop lookup in context.

Vocabulary (40): entities 0-31, a separator SEP (32), a shortcut marker SC (33) and three question markers
Q1-Q3 (34-36). An episode draws N = 8 entities and a mapping f over them: a single random cycle
('cycle'), so that f(f(A)) differs from A and from f(A); or, for the recombination test, a random function
without fixed points ('func', in which two entities can lead to the same one). The context lists the
statements [x, f(x), SEP] for every entity in random order; in the shortcut condition also
[x, SC, f(f(x)), SEP] for every entity, shuffled in with them. Then four questions [Q_k, A, f^k(A)] about
distinct entities; the answer is predicted at A's position. Conditions: chain (one and two hops), shortcut
(the same, with the shortcut statements) and deep (one to three hops). As in the paper, f is the mapping
(a dict entity -> entity).
"""

import numpy as np

N_ENT = 32
SEP, SC, Q1, Q2, Q3 = 32, 33, 34, 35, 36
QTOK = {1: Q1, 2: Q2, 3: Q3}
VOCAB = 40
T = 72
N = 8
NQ = 4
CONDS = ("chain", "shortcut", "deep")


def mapping(rng, kind="cycle", n=N):
    """An episode's n entities and its mapping f: a single cycle, or ('func') a function without fixed
    points."""
    ents = rng.choice(N_ENT, n, replace=False)
    if kind == "cycle":
        order = rng.permutation(n)
        f = {int(ents[order[i]]): int(ents[order[(i + 1) % n]]) for i in range(n)}
    else:  # random function without fixed points
        f = {}
        for i, e in enumerate(ents):
            j = rng.integers(n - 1)
            j = j if j < i else j + 1
            f[int(e)] = int(ents[j])
    return [int(e) for e in ents], f


def hop(f, a, k):
    """f applied k times to a."""
    for _ in range(k):
        a = f[a]
    return a


def context(f, ents, rng, shortcut=False, order=None):
    """The context's tokens (the statements in random order, or in `order`), and where each statement
    starts: {('one', x) or ('sc', x): position of its subject}."""
    blocks = [("one", x) for x in ents] + ([("sc", x) for x in ents] if shortcut else [])
    if order is None:
        order = rng.permutation(len(blocks))
    toks, where = [], {}
    for block_index in order:
        kind, x = blocks[block_index]
        if kind == "one":
            where[("one", x)] = len(toks)          # position of the subject x; object at +1
            toks += [x, f[x], SEP]
        else:
            where[("sc", x)] = len(toks)           # subject at +0, SC at +1, object at +2
            toks += [x, SC, hop(f, x, 2), SEP]
    return toks, where


def episode(cond, rng, nq=NQ, kind="cycle", qk=None):
    """One episode of a condition: its tokens, mapping, entities, statements' positions and nq questions
    (position of A, hops, A, answer); qk fixes the number of hops."""
    ents, f = mapping(rng, kind)
    toks, where = context(f, ents, rng, shortcut=(cond == "shortcut"))
    hop_counts = (1, 2, 3) if cond == "deep" else (1, 2)
    asked = rng.choice(ents, nq, replace=False)
    qs = []
    for a in asked:
        k = int(rng.choice(hop_counts)) if qk is None else qk
        qs.append((len(toks) + 1, k, int(a), hop(f, int(a), k)))   # (position of A, hops, A, answer)
        toks += [QTOK[k], int(a), hop(f, int(a), k)]
    return dict(toks=toks, f=f, ents=ents, where=where, qs=qs)


def batch(cond, rng, B):
    """B training episodes: tokens (B, T), and the positions whose next token is an answer (B, T)."""
    X = np.full((B, T), SEP, dtype=np.int64)
    before_answer = np.zeros((B, T), dtype=bool)          # positions whose NEXT token is an answer
    for b in range(B):
        e = episode(cond, rng)
        X[b, :len(e["toks"])] = e["toks"]
        for pos, k, a, ans in e["qs"]:
            before_answer[b, pos] = True
    return X, before_answer
