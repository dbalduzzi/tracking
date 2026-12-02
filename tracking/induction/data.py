"""Experiment 1 (induction heads): the sequences, random tokens in which triggers recur, each trigger's
continuation following a rule in occurrence time; and the optimal predictors the measurements compare with.

Vocabulary (64): triggers 0-15 (called keys in the code), continuation values 16-47 (32), fillers 48-63.
A sequence of T = 128 tokens uses N_ACTIVE = 6 triggers and is a stream of events: with probability
P_PAIR = 3/4 a trigger, uniform among the active ones, and its continuation; otherwise one filler. A
trigger recurs about nine times. The continuation of trigger A at its n-th occurrence follows the rule
of the condition (the paper's names in brackets):
  stable     [fixed]        the sequence's value m(A)
  noisy      [noisy]        m(A) with probability P_TRUE = 0.7, otherwise a uniform value
  drift      [drifting]     m(A) resampled uniformly with probability H_DRIFT = 0.2 before each occurrence
                            after the first; the continuation is then noisy as above
  alternate  [alternating]  two values, alternating on successive occurrences (random start)
  antirep3   [no repeat]    three values; uniform over the two that differ from the previous continuation
  driftvar                  drift, with the number of active triggers drawn from 2 to 12 per sequence, so
                            that a trigger's spacing in tokens varies while its occurrence time does not
Two controls: shuffled (uniform, no value to track) and antirep (uniform over the 31 values other than
the previous continuation; worth too little to learn).

`predictive` is the optimal prediction of the next continuation from the trigger's earlier ones, in
closed form (for drift, the hidden-Markov filter); `optimal_linear_coefficients` the best linear
coefficients over the earlier continuations by age, fitted on simulated histories.
"""

import numpy as np

N_KEYS, N_VALS, N_FILL = 16, 32, 16
KEYS = np.arange(0, 16)
VALS = np.arange(16, 48)
FILLS = np.arange(48, 64)
VOCAB = 64
T = 128
N_ACTIVE = 6
P_PAIR = 0.75
P_TRUE = 0.7
H_DRIFT = 0.2
CONDS = ("stable", "noisy", "drift", "alternate", "antirep", "shuffled", "driftvar",
         "antirep3")  # order fixes seeds


def _continuation(cond, rng, state):
    """The next continuation (a value index) for one trigger, updating its state dict: n, its occurrences
    so far; m, its value; pair and start (alternate); triple (antirep3); prev, its last continuation."""
    n = state["n"]
    if cond == "stable":
        value = state["m"]
    elif cond == "noisy":
        value = state["m"] if rng.random() < P_TRUE else int(rng.integers(N_VALS))
    elif cond in ("drift", "driftvar"):
        if n > 0 and rng.random() < H_DRIFT:
            state["m"] = int(rng.integers(N_VALS))
        value = state["m"] if rng.random() < P_TRUE else int(rng.integers(N_VALS))
    elif cond == "alternate":
        value = state["pair"][(n + state["start"]) % 2]
    elif cond == "antirep3":
        prev = state.get("prev")
        choices = [v for v in state["triple"] if v != prev]
        value = int(choices[int(rng.integers(len(choices)))])
    elif cond == "antirep":
        prev = state.get("prev")
        choices = [v for v in range(N_VALS) if v != prev]
        value = choices[int(rng.integers(len(choices)))]
    elif cond == "shuffled":
        value = int(rng.integers(N_VALS))
    else:
        raise ValueError(cond)
    state["n"] = n + 1
    state["prev"] = value
    return value


def sequence(cond, rng, T=T):
    """One training sequence of the condition: a token array (T,)."""
    na = int(rng.integers(2, 13)) if cond == "driftvar" else N_ACTIVE
    keys = rng.choice(N_KEYS, na, replace=False)
    state = {}
    for key in keys:
        a, b = rng.choice(N_VALS, 2, replace=False)
        state[int(key)] = dict(n=0, m=int(rng.integers(N_VALS)), pair=(int(a), int(b)),
                               start=int(rng.integers(2)))
        if cond == "antirep3":
            state[int(key)]["triple"] = [int(v) for v in rng.choice(N_VALS, 3, replace=False)]
    toks = []
    while len(toks) < T:
        if rng.random() < P_PAIR:
            key = int(keys[rng.integers(na)])
            value = _continuation(cond, rng, state[key])
            toks += [int(KEYS[key]), int(VALS[value])]
        else:
            toks.append(int(FILLS[rng.integers(N_FILL)]))
    return np.array(toks[:T])


def batch(cond, rng, B, T=T):
    """B training sequences of the condition: a token array (B, T)."""
    return np.stack([sequence(cond, rng, T) for _ in range(B)])


def queries(x):
    """For one sequence x (T,): (q, trigger, positions) for every trigger position q with q + 1 < len(x),
    positions being the continuations of the trigger's earlier occurrences, oldest first."""
    out = []
    seen = {}
    n_tokens = len(x)
    for q in range(n_tokens - 1):
        token = int(x[q])
        if token < N_KEYS:
            prev = seen.get(token, [])
            out.append((q, token, [pos + 1 for pos in prev if pos + 1 < q]))
            seen[token] = prev + [q]
    return out


def _emission(p_true):
    """The emission matrix L[c, u] = P(continuation c | value u) when the value is shown with probability
    p_true and a uniform draw otherwise."""
    return p_true * np.eye(N_VALS) + (1 - p_true) / N_VALS


def predictive(cond, conts, eps=1e-3):
    """The optimal predictive distribution (N_VALS,) of a trigger's next continuation given its earlier ones
    (value indices 0-31, oldest first), under the condition's generative model. 'stable' uses the noisy
    model with P_TRUE = 0.98, so that histories made inconsistent by an intervention stay defined. A floor
    eps mixes in the uniform distribution."""
    n = len(conts)
    uniform = np.full(N_VALS, 1.0 / N_VALS)
    if cond == "driftvar":
        cond = "drift"
    if cond in ("stable", "noisy", "drift"):
        p_true = 0.98 if cond == "stable" else P_TRUE
        emission = _emission(p_true)
        post = uniform.copy()
        for i, c in enumerate(conts):
            if cond == "drift" and i > 0:
                post = (1 - H_DRIFT) * post + H_DRIFT * uniform
            post = post * emission[c]
            post /= post.sum()
        if cond == "drift" and n > 0:
            post = (1 - H_DRIFT) * post + H_DRIFT * uniform
        pred = emission @ post
    elif cond == "alternate":
        if n >= 2:
            pred = np.zeros(N_VALS)
            pred[conts[-2]] = 1.0
        elif n == 1:
            pred = np.full(N_VALS, 1.0 / (N_VALS - 1))
            pred[conts[-1]] = 0.0
        else:
            pred = uniform.copy()
    elif cond == "antirep":
        pred = np.full(N_VALS, 1.0 / (N_VALS - 1))
        if n >= 1:
            pred[conts[-1]] = 0.0
        else:
            pred = uniform.copy()
    elif cond == "shuffled":
        pred = uniform.copy()
    elif cond == "antirep3":
        seen = sorted(set(conts))
        if n == 0:
            pred = uniform.copy()
        else:
            last = conts[-1]
            unseen = [v for v in range(N_VALS) if v not in seen]
            pred = np.zeros(N_VALS)
            known_other = [v for v in seen if v != last]  # the three values seen, other than the last
            for v in known_other:
                pred[v] = 0.5
            rest = 1.0 - pred.sum()  # the unseen ones among the three, uniform over the unseen values
            pred[unseen] = rest / len(unseen)
    else:
        raise ValueError(cond)
    return (1 - eps) * pred + eps * uniform


def optimal_linear_coefficients(cond, n, rng, n_sim=20000):
    """The best linear predictor of the next continuation's one-hot from the n previous continuations'
    one-hots (centred, pooled over values): coefficients by age 1..n (1 = newest), fitted by least squares
    on simulated histories of one trigger."""
    X, Y = [], []
    for _ in range(n_sim):
        state = dict(n=0, m=int(rng.integers(N_VALS)), pair=tuple(rng.choice(N_VALS, 2, replace=False)),
                     start=int(rng.integers(2)))
        if cond == "antirep3":
            state["triple"] = [int(v) for v in rng.choice(N_VALS, 3, replace=False)]
        hist = [_continuation(cond, rng, state) for _ in range(n + 1)]
        past, nxt = hist[:n], hist[n]
        v = int(rng.integers(N_VALS))  # one value per history: the next continuation's or a random one
        if rng.random() < 0.5:
            v = nxt
        X.append([float(past[n - a] == v) - 1.0 / N_VALS for a in range(1, n + 1)])
        Y.append(float(nxt == v) - 1.0 / N_VALS)
    X, Y = np.array(X), np.array(Y)
    coefficients, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coefficients
