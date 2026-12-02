"""Experiment 2 (attention as the optimal gain): the sequences and their closed-form optima.

Each sequence has N measurement tokens y_i = theta_i + sigma_i eps_i and one readout token at the end
(index N). sigma_i is log-uniform over [SIG_LO, SIG_HI] (a factor of 10). The latent:
  static  theta_i = theta ~ N(0, S0^2) for every i;
  drift   a random walk, theta_0 ~ N(0, S0^2), theta_{i+1} = theta_i + Q xi_i, xi ~ N(0, 1);
  nocue   as static, but the token does not carry log sigma_i (the control: no noise level in the
          input).
The target, reported at the readout token, is theta_{N-1}, the latent at the last measurement (theta for
the static tasks).

Token features: [y_i, log sigma_i (0 for nocue), 0] for a measurement, [0, 0, 1] for the readout.

All latents are jointly Gaussian with covariance C (C_ij = S0^2 + Q^2 min(i, j); Q = 0 for the static
tasks), so every optimum is linear and closed form:
  w*            the coefficients of E[theta_target | y] = w*^T y, w* = (C + D)^-1 C[:, target]; the prior
                mean (0) takes the rest, 1 - sum w*;
  loo_j         E[y_j | y_-j] = E[theta_j | y_-j], the optimal prediction of token j from the others:
                the intrinsic prediction of the optimal estimator through token j's reliability;
  loo_target_j  E[theta_target | y_-j], the optimal estimate of the target from the others;
  sm_j          sum_{i != j} w*_i y_i / (1 - w*_j), the centre an optimal softmax head would have (the
                renormalised average of the others under w*, the prior counted as a token with value 0);
                equal to loo_j for the static tasks;
  var_loo_j     Var(y_j | y_-j) = P_j + sigma_j^2, the spread of token j's input given the others (the
                unit of distances between centres);
  P_j           Var(theta_j | y_-j), the error variance of loo_j.
"""

import math

import torch

N = 12
S0 = 1.0
Q = 0.4
SIG_LO, SIG_HI = 0.25, 2.5
TASKS = ("static", "drift", "nocue")


def q_of(task):
    """The walk's step size: Q for the drifting latent, 0 for the static tasks."""
    return Q if task == "drift" else 0.0


def draw(task, B, gen, n=N, dtype=torch.float64):
    """A batch: dict with feats (B, n+1, 3), y, sigma, theta (B, n), target (B,)."""
    u = torch.rand(B, n, generator=gen, dtype=dtype)
    logsig = math.log(SIG_LO) + u * (math.log(SIG_HI) - math.log(SIG_LO))
    sigma = logsig.exp()
    theta0 = S0 * torch.randn(B, 1, generator=gen, dtype=dtype)
    q = q_of(task)
    if q > 0:
        steps = q * torch.randn(B, n - 1, generator=gen, dtype=dtype)
        theta = torch.cat([theta0, theta0 + steps.cumsum(1)], 1)
    else:
        theta = theta0.expand(B, n).clone()
    y = theta + sigma * torch.randn(B, n, generator=gen, dtype=dtype)
    return dict(y=y, sigma=sigma, theta=theta, target=theta[:, -1].clone(), feats=features(task, y, logsig))


def features(task, y, logsig):
    """The token features (B, n+1, 3): [y_i, log sigma_i (0 for nocue), 0], then [0, 0, 1] for the readout."""
    B, n = y.shape
    cue = torch.zeros_like(logsig) if task == "nocue" else logsig
    meas = torch.stack([y, cue, torch.zeros_like(y)], -1)
    ro = torch.zeros(B, 1, 3, dtype=y.dtype)
    ro[..., 2] = 1.0
    return torch.cat([meas, ro], 1)


def cov(task, n=N, dtype=torch.float64):
    """The latents' covariance C (n, n): C_ij = S0^2 + q^2 min(i, j)."""
    i = torch.arange(n, dtype=dtype)
    return S0**2 + q_of(task) ** 2 * torch.minimum(i[:, None], i[None, :])


def optimal(task, y, sigma):
    """The closed-form references for a batch (see the module docstring). All (B, n) except mse
    (B,), the optimal estimator's error variance for the target."""
    B, n = y.shape
    C = cov(task, n, y.dtype).expand(B, n, n)
    noise = torch.diag_embed(sigma**2)
    cov_y = C + noise
    target = n - 1
    w = torch.linalg.solve(cov_y, C[:, :, target : target + 1])[..., 0]
    est = (w * y).sum(1)
    mse = C[:, target, target] - (w * C[:, :, target]).sum(1)
    loo = torch.empty_like(y)
    loo_target = torch.empty_like(y)
    err_var = torch.empty_like(y)
    for j in range(n):
        keep = [k for k in range(n) if k != j]
        cov_others = cov_y[:, keep][:, :, keep]
        c_j = C[:, keep, j]
        c_target = C[:, keep, target]
        coef_j = torch.linalg.solve(cov_others, c_j[..., None])[..., 0]
        coef_target = torch.linalg.solve(cov_others, c_target[..., None])[..., 0]
        y_others = y[:, keep]
        loo[:, j] = (coef_j * y_others).sum(1)
        loo_target[:, j] = (coef_target * y_others).sum(1)
        err_var[:, j] = C[:, j, j] - (coef_j * c_j).sum(1)
    sm = ((w * y).sum(1, keepdim=True) - w * y) / (1 - w)
    return dict(w=w, est=est, mse=mse, loo=loo, loo_target=loo_target, sm=sm, P=err_var,
                var_loo=err_var + sigma**2)


def uniform_mse(task, n=N):
    """The error variance of the best estimator with one coefficient c on every token (no cue), for
    the static target, by Monte Carlo-free algebra: E sigma^2 under the log-uniform law."""
    log_lo, log_hi = math.log(SIG_LO), math.log(SIG_HI)
    mean_var = (math.exp(2 * log_hi) - math.exp(2 * log_lo)) / (2 * (log_hi - log_lo))
    c = S0**2 / (n * S0**2 + mean_var)
    return (1 - n * c) ** 2 * S0**2 + n * c**2 * mean_var
