"""Definition 2, the frame, measured by the wander, for a weight of one variable ("Weighing the
World", Appendix A.4, "Frames of a network", its paragraph "Probes across heads").

`frame` returns the frame at a state: its centre x̂, the intrinsic prediction; the directions on which
the weight has leverage, as a basis B and a projection PD; the directions along which the frame
applies, as a projection PE (all of PD where there is a frame, none otherwise); and the wander ω,
with the measurement's diagnostics. `centre_on` finds the centre on directions given; `common`,
`spread_distance` and `rank_of` compare frames.

A system is a map F(x, z) from its input x to its responses; state_at(mu) is its state z with the
weight at mu (in a head, a bias on a logit). At the state with
the weight at μ₀, from the arriving input x:
  * Leverage (weight_response, leverage): g = ∂F/∂μ and A = ∂J/∂μ, by central differences of
    half-width H in the weight; J = ∂F/∂x. The directions with leverage are the singular
    directions v of A with ‖Av‖/‖Jv‖ ≥ L_MIN and singular value at least S_REL of the largest, at
    the arriving input (at the centre found on every direction, if none has leverage there); B is a
    basis of them.
  * Levels (levels_over, token_levels): the values μ_k the weight takes, LEVELS of them spread
    evenly over its range (the middles of LEVELS equal parts), or for a weight trained at a few
    values (a token) those values; a level within NEAR of μ₀ is left out.
  * The centre (measure, least_squares_on): with the secants G_k(x) = (F(x, μ_k) − F(x, μ₀)) /
    (μ_k − μ₀), x̂ minimises Σ_k ‖G_k(x)‖² on the span of B, by Gauss–Newton steps from the
    arriving input, each moving it at most STEP_MAX input spreads and halved until the sum falls (at
    most CENTRE_STEPS), so that the steps find the minimum nearest the arriving input rather than
    jump to a distant one. Off the span of B, x̂ is the arriving input.
  * The wander (level_zeros, wander): each level's own zero x̂_k minimises ‖G_k‖² on the span of B,
    by the same steps from x̂ (ZERO_STEPS). With Σ the covariance of the inputs met at the state,
    S = BᵀΣB and C = (1/K) Σ_k Bᵀ(x̂_k − x̂)(x̂_k − x̂)ᵀB, ω² is the mean eigenvalue of
    S^-½ C S^-½: how far the centre moves over the weights the system meets, in units of the input's
    spread, per direction with leverage. ω is 0 for a system of the frame's form and grows in
    proportion to an offset that the weight sets.
  * Leverage at the centre (keeps_leverage): g, A and J again at x̂, by the same differences. The
    weight must keep its hold on the gain along the directions with leverage there. Where the input
    also sets its own gain (a token's key, a gate reading the same input as its candidate) the
    secants vanish wherever that gain stops moving with the weight, without the input matching
    anything: open, the leverage ‖Ab‖/‖Jb‖ falls to nothing (for a sigmoid gain γ it is 1 − γ);
    closed, the ratio stays near one while A and J vanish together. So x̂ is no centre where, on
    every direction with leverage, the leverage is below L_MIN and under LEV_DROP of its value at
    the input those directions were found at, or where ‖AB‖ falls under LEV_HOLD of its value there.
  * A frame (assemble) where the centre has settled (its last step under SETTLE spreads), keeps its
    leverage, and ω < OMEGA_MAX: over the weights it meets, the centre moves less than the input
    spreads. The frame then applies along the directions with leverage.
The same steps measure a weight of several variables (joint.py), with the levels on a grid. The step
counts and tolerances are looked up when the steps run, so a caller may change them for a block
(the tracking release's jacframe_steps extends CENTRE_STEPS and ZERO_STEPS).
"""

import math

import torch
from torch.func import jacfwd

H = 0.01  # half-width of the central differences in the weight
L_MIN = 0.05  # ℓ_min: least leverage ‖Av‖/‖Jv‖
S_REL = 0.03  # least singular value of A, as a share of the largest
JV_FLOOR = 1e-12  # ‖Jv‖ is floored here, so that a direction J does not see has large leverage
LEVELS = 8  # the levels of a weight of one variable, spread evenly over its range
NEAR = 0.03  # a level this close to the present weight is left out
CENTRE_STEPS = 8  # at most this many Gauss–Newton steps towards the centre
ZERO_STEPS = 12  # at most this many Gauss–Newton steps towards each level's own zero, from x̂
STEP_MAX = 1.0  # a step moves x at most this far, in input spreads
OMEGA_MAX = 1.0  # a frame: the centre wanders less than the input spreads
SETTLE = 0.01  # the centre has settled if its last step is under this, in input spreads
TOL = 1e-8  # steps stop once they are this small (in input spreads, or input units where none given)
HALVINGS = 30  # a step is halved at most this many times
LEV_DROP = 0.1  # at the centre, leverage under L_MIN and under this share of its value at the input
LEV_HOLD = 1e-8  # at the centre, ‖AB‖ under this share of its value at the input
COMMON_SHARE = 0.98  # a direction is common to two projections P1, P0 if P1 P0 P1 keeps this much


def jacobian(F, x, z):
    """The input Jacobian J = ∂F/∂x at (x, z)."""

    def at_z(r):
        return F(r, z)

    return jacfwd(at_z)(x)


def weight_response(F, state_at, x, mu, h=H, jac_mean=False):
    """The weight's effect at x: g = ∂F/∂μ and A = ∂J/∂μ, by central differences of ±h about mu,
    and J for the leverage.

    J is the Jacobian at mu, or with jac_mean the mean of the Jacobians at mu ± h (a token).
    Returns (g, A, J).
    """
    z_up, z_down = state_at(mu + h), state_at(mu - h)
    g = (F(x, z_up) - F(x, z_down)) / (2 * h)
    J_up, J_down = jacobian(F, x, z_up), jacobian(F, x, z_down)
    A = (J_up - J_down) / (2 * h)
    J = 0.5 * (J_up + J_down) if jac_mean else jacobian(F, x, state_at(mu))
    return g, A, J


def leverage(A, J):
    """Which singular directions of A have leverage: ‖Av‖/‖Jv‖ ≥ L_MIN and s ≥ S_REL · s_max.

    Returns (U, s, Vt, keep), with A = U diag(s) Vt and keep a boolean mask over the singular
    directions.
    """
    U, s, Vt = torch.linalg.svd(A, full_matrices=False)
    lev = s / torch.linalg.norm(J @ Vt.T, dim=0).clamp_min(JV_FLOOR)
    keep = (lev >= L_MIN) & (s >= S_REL * s[0])
    return U, s, Vt, keep


def leverage_on(A, J, B):
    """The leverage ‖Ab‖/‖Jb‖ along each column b of B, with ‖Jb‖ floored as in `leverage`."""
    return torch.linalg.norm(A @ B, dim=0) / torch.linalg.norm(J @ B, dim=0).clamp_min(JV_FLOOR)


def keeps_leverage(F, state_at, x_hat, mu, B, A, J, h=H, jac_mean=False):
    """Whether the weight keeps its hold on the gain at the centre x̂, along the directions with
    leverage (basis B), against A and J at the input those directions were found at.

    It has lost it where, on every direction with leverage, the leverage at x̂ is under L_MIN and
    under LEV_DROP of its value at that input (a gain saturated open), or where ‖AB‖ at x̂ is under
    LEV_HOLD of its value there (a gain closed: its leverage ratio stays near one). Returns a dict:
    lev_centre, the largest leverage at x̂; hold, ‖AB‖ at x̂ over at the input; and held, True where
    the weight keeps its leverage (the key's name is kept for the stored results).
    """
    _, A_c, J_c = weight_response(F, state_at, x_hat, mu, h, jac_mean)
    lev, lev_c = leverage_on(A, J, B), leverage_on(A_c, J_c, B)
    size = torch.linalg.matrix_norm(A @ B, ord=2).clamp_min(1e-300)
    hold = float(torch.linalg.matrix_norm(A_c @ B, ord=2) / size)
    saturated = bool(((lev_c < L_MIN) & (lev_c < LEV_DROP * lev)).all())
    return dict(lev_centre=float(lev_c.max()), hold=hold, held=not saturated and hold >= LEV_HOLD)


def levels_over(mu, trained_range, n=LEVELS):
    """n levels spread evenly over the range (the middles of n equal parts), less those within NEAR
    of mu."""
    lo, hi = trained_range
    values = [lo + (hi - lo) * (i + 0.5) / n for i in range(n)]
    return [v for v in values if abs(v - mu) > NEAR]


def window_levels(mu, width, trained_range, n=LEVELS):
    """A narrow window: n levels spread evenly over the weights within ±width of mu, inside the
    trained range, as levels_over spreads them over the whole range. A check's lenient comparison:
    over a narrow window a family smooth in the weight passes for a frame."""
    lo, hi = trained_range
    return levels_over(mu, (max(lo, mu - width), min(hi, mu + width)), n)


def token_levels(mu, values):
    """The values a token weight was trained at, less the present one (within NEAR)."""
    return [float(v) for v in values if abs(float(v) - mu) > NEAR]


class Secants:
    """The secants G_k(x) = (F(x, z_k) − F(x, z₀)) / ℓ_k of a weight at its levels, and their input
    Jacobians M_k = (J(x, z_k) − J(x, z₀)) / ℓ_k; z_k the state at level k, ℓ_k the length of its
    offset from the present weight."""

    def __init__(self, F, z0, zs, lengths):
        self.F, self.z0, self.zs, self.lengths = F, z0, list(zs), list(lengths)

    def values(self, x, only=None):
        """The secants at x (all, or the level `only`)."""
        f0 = self.F(x, self.z0)
        ks = range(len(self.zs)) if only is None else [only]
        return [(self.F(x, self.zs[k]) - f0) / self.lengths[k] for k in ks]

    def with_jacobians(self, x, only=None):
        """The secants at x and their input Jacobians, as two lists (G, M)."""
        f0, J0 = self.F(x, self.z0), jacobian(self.F, x, self.z0)
        ks = range(len(self.zs)) if only is None else [only]
        G, M = [], []
        for k in ks:
            z, ell = self.zs[k], self.lengths[k]
            G.append((self.F(x, z) - f0) / ell)
            M.append((jacobian(self.F, x, z) - J0) / ell)
        return G, M


def sum_of_squares(G):
    """Σ_k ‖G_k‖², as a float."""
    return sum(float(g @ g) for g in G)


def spread_metric(B, Sigma):
    """The size of a move w on the span of B (w in B's coordinates), in units of the input's
    spread: the root mean square per direction of S^-½ w, S = BᵀΣB. Returns (size, L) with S =
    L Lᵀ."""
    S = B.T @ Sigma @ B
    L = torch.linalg.cholesky(0.5 * (S + S.T))
    d = B.shape[1]

    def size(w):
        u = torch.linalg.solve_triangular(L, w[:, None], upper=False)[:, 0]
        return math.sqrt(float(u @ u) / d)

    return size, L


def euclidean(w):
    """The length of a move, for steps where no spread is given."""
    return float(torch.linalg.norm(w))


def least_squares_on(secants, x, B, steps, size, only=None, cap=None):
    """Gauss–Newton steps on the span of B from x, minimising Σ‖G_k‖² (or ‖G_only‖²): each step is
    shortened to at most `cap` (in the units of `size`) and halved until the sum falls, at most
    HALVINGS times. Returns (x, the sum there, the size of the last step taken; 0 if no step lowered
    the sum)."""
    G, M = secants.with_jacobians(x, only)
    now = sum_of_squares(G)
    last = 0.0
    for i in range(steps):
        w = torch.linalg.lstsq(torch.cat([m @ B for m in M]), torch.cat(G)).solution
        length = size(w)
        if cap is not None and length > cap:
            w = w * (cap / length)
        t, moved = 1.0, False
        for _ in range(HALVINGS):
            x_new = x - t * (B @ w)
            new = sum_of_squares(secants.values(x_new, only))
            if new < now:
                moved = True
                break
            t /= 2
        if not moved:
            last = 0.0
            break
        last = size(t * w)
        x, now = x_new, new
        if last < TOL or i == steps - 1:
            break
        G, M = secants.with_jacobians(x, only)
    return x, now, last


def level_zeros(secants, x_hat, B, size):
    """Each level's own zero on the span of B, by ZERO_STEPS steps from the centre x̂, as its offset
    from x̂ in B's coordinates: a tensor with one row per level."""
    offsets = []
    for k in range(len(secants.zs)):
        x_k = least_squares_on(secants, x_hat, B, ZERO_STEPS, size, only=k, cap=STEP_MAX)[0]
        offsets.append(B.T @ (x_k - x_hat))
    return torch.stack(offsets)


def wander(offsets, L, B):
    """The wander of the levels' zeros (offsets, one row per level, in B's coordinates), in units of
    the input's spread (S = L Lᵀ, as from spread_metric).

    Returns (omega, omega_top, drift): the root mean and the root of the largest eigenvalue of
    S^-½ C S^-½, C the zeros' second moment about the centre; and drift, the unit input direction
    along which the zeros spread most.
    """
    C = offsets.T @ offsets / offsets.shape[0]
    Li = torch.linalg.inv(L)
    lam, V = torch.linalg.eigh(Li @ C @ Li.T)
    lam = lam.clamp_min(0)
    top = B @ (L @ V[:, -1])
    drift = top / torch.linalg.norm(top).clamp_min(1e-300)
    return math.sqrt(float(lam.mean())), math.sqrt(float(lam[-1])), drift


def measure(F, x, z0, zs, lengths, Sigma, B):
    """The centre and its wander on the span of B (Gauss–Newton from the arriving input x), for the
    secants of the levels at the states zs, their offsets' lengths given.

    Returns a dict: x_hat, the centre; omega and omega_top (the root mean and the largest of the
    wander's eigenvalues, in spreads); drift, the input direction along which the centre wanders
    most; reach, the centre's distance from x on the span of B, in spreads; left, the share of
    Σ‖G_k‖² left at x̂; and settle, the size of the centre's last step.
    """
    secants = Secants(F, z0, zs, lengths)
    size, L = spread_metric(B, Sigma)
    at_x = sum_of_squares(secants.values(x))
    x_hat, at_centre, settle = least_squares_on(secants, x, B, CENTRE_STEPS, size, cap=STEP_MAX)
    omega, omega_top, drift = wander(level_zeros(secants, x_hat, B, size), L, B)
    return dict(
        x_hat=x_hat,
        omega=omega,
        omega_top=omega_top,
        drift=drift,
        reach=size(B.T @ (x_hat - x)),
        left=at_centre / max(at_x, 1e-300),
        settle=settle,
    )


def no_frame(x, kind, d=0, B=None):
    """The measurement with no frame to report: the frame applies along no direction, and x̂ is the
    arriving input."""
    zeros = torch.zeros(x.shape[0], x.shape[0], dtype=x.dtype)
    B = x.new_zeros(x.shape[0], 0) if B is None else B
    nan = float("nan")
    return dict(
        x_hat=x.clone(),
        B=B,
        PD=B @ B.T,
        PE=zeros,
        d=d,
        n=0,
        kind=kind,
        omega=nan,
        omega_top=nan,
        drift=None,
        reach=nan,
        left=nan,
        settle=nan,
    )


def assemble(x, B, m):
    """The measurement's dict from the basis B of the directions with leverage and `measure`'s
    result m.

    With a frame (settled, leverage kept at the centre, ω < OMEGA_MAX) PE = PD and n = d; otherwise
    PE = 0 and n = 0. kind is 'frame', 'wanders' (ω ≥ OMEGA_MAX), 'unsettled', or 'none' where the
    weight has lost its leverage at the centre (m['held'] False, from `keeps_leverage`; a result
    without it, as joint.py's, is taken to keep it).
    """
    PD = B @ B.T
    d = B.shape[1]
    if not m["settle"] < SETTLE:
        kind = "unsettled"
    elif not m.get("held", True):
        kind = "none"
    elif m["omega"] < OMEGA_MAX:
        kind = "frame"
    else:
        kind = "wanders"
    applies = kind == "frame"
    PE = PD if applies else torch.zeros_like(PD)
    return dict(m, B=B, PD=PD, PE=PE, d=d, n=d if applies else 0, kind=kind)


def directions_with_leverage(F, state_at, x, mu, secants, h=H, jac_mean=False):
    """The directions with leverage, found at the arriving input x or, if none has leverage there,
    at the centre found from x on every direction (by CENTRE_STEPS plain steps).

    Returns (B, A, J): a basis of the directions as columns, and A and J at the input where they
    were found; or None if no direction has leverage at either.
    """
    _, A, J = weight_response(F, state_at, x, mu, h, jac_mean)
    _, _, Vt, keep = leverage(A, J)
    if not keep.any():
        every = torch.eye(len(x), dtype=x.dtype)
        x_all = least_squares_on(secants, x, every, CENTRE_STEPS, euclidean)[0]
        _, A, J = weight_response(F, state_at, x_all, mu, h, jac_mean)
        _, _, Vt, keep = leverage(A, J)
        if not keep.any():
            return None
    return Vt[keep].T, A, J


def frame(
    F, state_at, x, mu, Sigma, *, trained_range=None, levels=None, h=H, jac_mean=False
):
    """Definition 2 at the state with the weight at mu, measured from the arriving input x.

    Sigma: the covariance of the inputs met at the state, the unit of the wander. levels: the values
    a token weight was trained at (else LEVELS levels over trained_range). h and jac_mean: the
    differences for the leverage (jac_mean for a token).

    Returns a dict: x_hat, the intrinsic prediction (the centre); B, a basis of the directions with
    leverage; PD and PE, the projections on them and on those along which the frame applies (all of
    them where there is a frame, else none); d and n, their numbers; kind ('frame', 'wanders',
    'unsettled', or 'none' without leverage, at the arriving input or at the centre found); omega,
    omega_top, drift, reach, left and settle (see `measure`); lev_centre, hold and held (see
    `keeps_leverage`); and Sigma, as given.
    """
    if levels is None and trained_range is None:
        raise ValueError("give the weight's levels or its trained_range")
    values = levels_over(mu, trained_range) if levels is None else token_levels(mu, levels)
    assert len(values) >= 2, "the wander needs at least two levels besides the present one"
    z0, zs = state_at(mu), [state_at(v) for v in values]
    lengths = [v - mu for v in values]
    found = directions_with_leverage(
        F, state_at, x, mu, Secants(F, z0, zs, lengths), h, jac_mean
    )
    if found is None:
        return no_frame(x, "none")
    B, A, J = found
    m = measure(F, x, z0, zs, lengths, Sigma, B)
    m.update(keeps_leverage(F, state_at, m["x_hat"], mu, B, A, J, h, jac_mean))
    return dict(assemble(x, B, m), Sigma=Sigma)


def centre_on(
    F, state_at, x, mu, B, *, start=None, Sigma=None, trained_range=None, levels=None
):
    """The centre on the span of B at the state state_at(mu), off B the input x: x̂ of `frame` with
    the directions given (a moved state measured on the unmoved state's directions).

    The steps start on B from `start` (default x): from the unmoved state's centre, they follow
    that centre as the state moves, where steps from the moved input could reach another of the
    secants' minima. With Sigma (the unmoved frame's) each step moves at most STEP_MAX spreads.
    Returns x̂.
    """
    if levels is None and trained_range is None:
        raise ValueError("give the weight's levels or its trained_range")
    values = levels_over(mu, trained_range) if levels is None else token_levels(mu, levels)
    secants = Secants(F, state_at(mu), [state_at(v) for v in values], [v - mu for v in values])
    if start is not None:
        x = x + B @ (B.T @ (start - x))
    if Sigma is None:
        return least_squares_on(secants, x, B, CENTRE_STEPS, euclidean)[0]
    size = spread_metric(B, Sigma)[0]
    return least_squares_on(secants, x, B, CENTRE_STEPS, size, cap=STEP_MAX)[0]


def spread_distance(B, Sigma, v):
    """The size of an input difference v on the span of B, in units of the input's spread."""
    if B.shape[1] == 0:
        return float("nan")
    return spread_metric(B, Sigma)[0](B.T @ v)


def common(P1, P0, tol=COMMON_SHARE):
    """The projection on the directions common to two projections P1 and P0 (as move.py uses it,
    those along which the frame applies at both of two states): the eigenvectors of P1 P0 P1 with
    eigenvalue above tol."""
    w, E = torch.linalg.eigh(P1 @ P0 @ P1)
    B = E[:, w > tol]
    return B @ B.T


def rank_of(P):
    """The number of directions a projection P spans, round(trace P)."""
    return int(round(float(torch.trace(P))))
