"""Experiment 4 (not every centre tracks) and Experiment 7 (when heads' frames compose): the task,
interleaved observations of independent latent sources (streams).

Three sources, each a linear-Gaussian state space in its own time m (it advances only when the
source emits):
  A  a random walk, AR(1) with persistence 0.95 and unit stationary variance; x = z + sig n;
  B  a damped oscillator, z_m = 0.95 R(pi/4) z_{m-1} + sqrt(1 - 0.95^2) xi_m (2-d), x = z_1 + sig n;
     its one-step prediction weighs the last two observations with opposite signs, so no convex
     average of past values can make it;
  N  pure noise, x = xi (nothing to track).
sig = 0.5 in the base task ('base'), 0.05 in 'lownoise' (the optimal prediction is then nearly the
last value: copying, attention saturated on one token). 'walks': B replaced by a second random
walk, persistence 0.8, sig 0.5 (both sources' optimal predictions then weigh past values
positively).

A sequence has NOBS observations, each from a source drawn uniformly, as two tokens: a query token
Q(s) announcing the source of the next value, then the value token V(s, x). The network predicts
x at each query token. Positions: query 2m, value 2m + 1.

Causes. Source s's innovation at its own time m, along a direction e of its innovation space, moves
every later value of s by C A^(m' - m) B e (m' >= m), and nothing else. `impulse` gives that move
on the sequence's values; `kalman` is the optimal (Kalman) filter's prediction of each value, and
`kalman_coefficients` its coefficients on the earlier values.
"""

import numpy as np

NOBS = 48
T = 2 * NOBS
NAMES = ("A", "B", "N")
NSRC = 3
TH = np.pi / 4
RA, RB = 0.95, 0.95


def sources(task="base"):
    """The three sources' state-space parameters (A, B, C, sig): x = C z + sig n, z_m = A z_{m-1} + B xi."""
    sig = {"base": 0.5, "lownoise": 0.05, "walks": 0.5}[task]
    rot = np.array([[np.cos(TH), -np.sin(TH)], [np.sin(TH), np.cos(TH)]])
    if task == "walks":  # B a second random walk, faster (persistence 0.8): both predictions convex
        return [
            dict(A=np.array([[RA]]), B=np.array([[np.sqrt(1 - RA**2)]]), C=np.array([1.0]), sig=sig),
            dict(A=np.array([[0.8]]), B=np.array([[0.6]]), C=np.array([1.0]), sig=sig),
            dict(A=np.zeros((1, 1)), B=np.ones((1, 1)), C=np.array([1.0]), sig=0.0),
        ]
    return [
        dict(A=np.array([[RA]]), B=np.array([[np.sqrt(1 - RA**2)]]), C=np.array([1.0]), sig=sig),
        dict(A=RB * rot, B=np.sqrt(1 - RB**2) * np.eye(2), C=np.array([1.0, 0.0]), sig=sig),
        dict(A=np.zeros((1, 1)), B=np.ones((1, 1)), C=np.array([1.0]), sig=0.0),
    ]


def sample(rng, n, task="base"):
    """n sequences: dict(src (n, NOBS) int, x (n, NOBS), own (n, NOBS) own-time index)."""
    specs = sources(task)
    src = rng.integers(0, NSRC, size=(n, NOBS))
    x = np.zeros((n, NOBS))
    own = np.zeros((n, NOBS), dtype=int)
    z = [rng.normal(size=(n, spec["A"].shape[0])) for spec in specs]  # stationary start (unit variance)
    count = np.zeros((n, NSRC), dtype=int)
    all_rows = np.arange(n)
    for m in range(NOBS):
        source_now = src[:, m]
        for s, spec in enumerate(specs):
            rows = all_rows[source_now == s]
            if len(rows) == 0:
                continue
            advance = rows[(count[rows, s] > 0) | (s == 2)]
            if len(advance):
                xi = rng.normal(size=(len(advance), spec["B"].shape[1]))
                z[s][advance] = z[s][advance] @ spec["A"].T + xi @ spec["B"].T
            x[rows, m] = z[s][rows] @ spec["C"] + spec["sig"] * rng.normal(size=len(rows))
            own[rows, m] = count[rows, s]
            count[rows, s] += 1
    return dict(src=src, x=x, own=own)


def kalman(src_b, x_b, task="base"):
    """Per observation, the optimal prediction of its value from the earlier values of its own
    source and the variance of its error (prediction variance + noise): (mean (NOBS,), var (NOBS,))."""
    specs = sources(task)
    mean = np.zeros(NOBS)
    var = np.zeros(NOBS)
    states = [(np.zeros(spec["A"].shape[0]), np.eye(spec["A"].shape[0])) for spec in specs]
    seen = [False] * 3
    for m in range(NOBS):
        s = src_b[m]
        spec = specs[s]
        z_mean, z_cov = states[s]
        if seen[s] or s == 2:
            z_mean = spec["A"] @ z_mean
            z_cov = spec["A"] @ z_cov @ spec["A"].T + spec["B"] @ spec["B"].T
        C = spec["C"]
        mean[m] = C @ z_mean
        var[m] = C @ z_cov @ C + spec["sig"] ** 2
        # update
        innovation_var = var[m]
        kalman_gain = z_cov @ C / innovation_var
        z_mean = z_mean + kalman_gain * (x_b[m] - mean[m])
        z_cov = z_cov - np.outer(kalman_gain, C @ z_cov)
        states[s] = (z_mean, z_cov)
        seen[s] = True
    return mean, var


def impulse(src_b, own_b, s, m, e, task="base"):
    """The move of every value (NOBS,) for a unit innovation of source s at its own time m along e."""
    specs = sources(task)
    spec = specs[s]
    move = np.zeros(NOBS)
    for o in range(NOBS):
        if src_b[o] == s and own_b[o] >= m:
            k = own_b[o] - m
            move[o] = spec["C"] @ np.linalg.matrix_power(spec["A"], k) @ spec["B"] @ e
    return move


def innovation_dim(s, task="base"):
    """The dimension of source s's innovations (2 for the oscillator)."""
    return sources(task)[s]["B"].shape[1]


def kalman_coefficients(src_b, upto, task="base"):
    """The optimal prediction of observation `upto` as a linear function of the earlier values of
    its source: returns w (NOBS,) with mean[upto] = w @ x (computed by linearity, unit impulses)."""
    w = np.zeros(NOBS)
    for o in range(upto):
        if src_b[o] == src_b[upto]:
            unit = np.zeros(NOBS)
            unit[o] = 1.0
            w[o] = kalman(src_b, unit, task)[0][upto]
    return w
